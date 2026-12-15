"""Conv-net frontend: torch.export of a small integer-friendly CNN -> ConvNet -> per-channel int8 QConvNet.

Anvil's main frontend (``capture``/``quantize``) handles transformer blocks. This module covers the other
workload shape the hardware projects need: ESPCN-class sub-pixel CNNs (Mirage S, the 2x upscaler for the CX-1
NanoXL array). It shares the torch.export entry point and the ``UnsupportedOpError`` whitelist discipline.

Accepted graph (``capture_convnet``), batch-first NCHW, read from the outputs back to the input:

    x --pad(p, zeros or replicate)?--> [conv2d --clip(0, hi)]* --> conv2d --pixel_shuffle(r)? --> round? --> clamp(0)?
      --> minimum(const per channel)?

* conv2d: stride 1, no padding, dilation 1, groups 1, with bias. The frame is padded once up front (zeros or
  edge replicate), so every conv is a *valid* conv and a tile with a halo computes exactly what the whole frame computes.
* clip(0, hi): ``relu`` (no upper bound) is rejected: an int8 activation needs a range. ``hardtanh(0, hi)``,
  ``clamp(0, hi)`` or ``relu6`` scaled by the module (hi = 6) are accepted. The clip range fixes the
  activation step: step = hi / 255, int8 code q = a / step - 128 (zero point -128, so the requant clamp at
  -128 is the ReLU and the clamp at 127 is the upper clip).
* the last conv has no activation; with ``round`` its output unit is 1 (integer codes), and
  ``clamp``/``minimum`` give a per-channel output range [0, out_hi[c]].

Quantization (``quantize_convnet``) is the rule the NanoXL C1/C2 contracts can run exactly:

* weights: per-output-channel symmetric int8 (max |w| -> 127);
* acc = sum(code * wq) in int32; bias folds the next layer's zero point (128 * sum wq) and the -128 output
  zero point; requant = C2 (gemmlowp SaturatingRoundingDoublingHighMul + RoundingDivideByPOT) with
  (mult in [2^30, 2^31), shift in [0, 31]) from ``quantize_multiplier``;
* the input step is per input channel (``in_step``, default 1: the input already holds integer codes).

``run_int`` is the numpy integer reference of a QConvNet. A backend (for example Mirage S's NanoXL lowering)
takes the QConvNet's integer arrays as they are; nothing here depends on that backend.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .capture import UnsupportedOpError, op_name

INT32_MIN, INT32_MAX = -(1 << 31), (1 << 31) - 1


# ------------------------------------------------------------------------------------------------ IR

@dataclass
class ConvLayer:
    weight: np.ndarray            # float64 [co, ci, k, k] (torch layout)
    bias: np.ndarray              # float64 [co]
    clip_hi: float | None         # hidden layers: activation range [0, clip_hi]; None for the last layer

    @property
    def k(self) -> int:
        return int(self.weight.shape[-1])


@dataclass
class ConvNet:
    layers: list
    pad: int = 0                  # pad on every side of the input, before the first conv
    pad_mode: str = "constant"    # "constant" (zeros) or "replicate" (edge pixels)
    shuffle: int = 1              # pixel_shuffle factor after the last conv (1 = none)
    rounded: bool = False         # output rounded to integers (unit 1)
    out_hi: tuple | None = None   # per-output-channel upper clamp (after shuffle); None = no clamp
    out_lo: float | None = None

    def text(self) -> str:
        s = [f"convnet pad={self.pad} ({self.pad_mode}) shuffle={self.shuffle} rounded={self.rounded} "
             f"out=[{self.out_lo}, {self.out_hi}]"]
        for i, l in enumerate(self.layers):
            co, ci, k, _ = l.weight.shape
            act = f"clip(0, {l.clip_hi:.6g})" if l.clip_hi is not None else "none"
            s.append(f"  conv{i} {ci}->{co} k{k} act={act}")
        return "\n".join(s)


@dataclass
class QLayer:
    w: np.ndarray                 # int8 [co, ci, k, k]
    bias: np.ndarray              # int32 [co] (zero points folded)
    mult: np.ndarray              # int32 [co]
    shift: np.ndarray             # int32 [co]
    out_step: float               # real units per output code step
    zero_point: int               # output code zero point (-128 hidden, 0 last)


@dataclass
class QConvNet:
    layers: list
    pad: int
    pad_mode: str
    shuffle: int
    out_lo: int | None
    out_hi: tuple | None
    in_step: np.ndarray
    meta: dict = field(default_factory=dict)

    def macs_per_input_pixel(self) -> int:
        return int(sum(l.w.size for l in self.layers))


# ------------------------------------------------------------------------------------------- capture

def _conv_ops():
    import torch

    a = torch.ops.aten
    return {
        "pad": {a.pad.default, a.constant_pad_nd.default, a.replication_pad2d.default},
        "conv": {a.conv2d.default, a.convolution.default},
        "clip": {a.hardtanh.default, a.clamp.default, a.relu.default},
        "shuffle": {a.pixel_shuffle.default},
        "round": {a.round.default},
        "minimum": {a.minimum.default},
    }


def _kind(node, ops):
    for k, s in ops.items():
        if node.target in s:
            return k
    return None


def capture_convnet(module, example_inputs) -> ConvNet:
    """torch.export `module` (one NCHW input) -> ConvNet. Raises UnsupportedOpError on anything else."""
    import torch

    module = module.eval()
    ep = torch.export.export(module, tuple(example_inputs)).run_decompositions({})
    g = ep.graph
    sig = ep.graph_signature
    consts = {**sig.inputs_to_parameters, **sig.inputs_to_buffers}
    state = {**dict(module.named_parameters()), **dict(module.named_buffers())}
    ops = _conv_ops()

    def const(n):
        if n.op == "placeholder" and n.name in consts:
            return state[consts[n.name]].detach().double().cpu().numpy()
        raise UnsupportedOpError(f"expected a parameter/buffer, got {n}")

    bad = sorted({op_name(n.target) for n in g.nodes if n.op == "call_function" and _kind(n, ops) is None
                  and op_name(n.target) != "aten._assert_tensor_metadata.default"})
    if bad:
        raise UnsupportedOpError("ops outside the conv-net whitelist: " + ", ".join(bad))
    outs = [n for n in g.nodes if n.op == "output"][0].args[0]
    if len(outs) != 1:
        raise UnsupportedOpError("conv nets have exactly one output")
    n = outs[0]
    net = ConvNet([])

    # tail: minimum(const) <- clamp(0) <- round <- pixel_shuffle
    if _kind(n, ops) == "minimum":
        a, b = n.args
        hi = const(b).reshape(-1)
        net.out_hi = tuple(float(v) for v in hi)
        n = a
    if n.target == torch.ops.aten.clamp.default and len(n.args) == 2 and n.args[1] is not None \
            and float(n.args[1]) == 0.0:
        net.out_lo = 0.0
        n = n.args[0]
    if _kind(n, ops) == "round":
        net.rounded = True
        n = n.args[0]
    if _kind(n, ops) == "shuffle":
        net.shuffle = int(n.args[1])
        n = n.args[0]
    # body: conv (clip conv)* back to the input
    layers = []
    clip = None
    while True:
        k = _kind(n, ops)
        if k == "conv":
            x, w, b = n.args[:3]
            if n.target == torch.ops.aten.conv2d.default:
                stride, padding, dilation, groups = (list(n.args[3:4]) or [[1, 1]])[0], \
                    (list(n.args[4:5]) or [[0, 0]])[0], (list(n.args[5:6]) or [[1, 1]])[0], \
                    (list(n.args[6:7]) or [1])[0]
            else:
                raise UnsupportedOpError("aten.convolution (use nn.Conv2d / F.conv2d)")
            if list(stride) != [1, 1] or list(padding) not in ([0, 0], [0]) or list(dilation) != [1, 1] \
                    or groups != 1 or b is None:
                raise UnsupportedOpError(f"conv2d must be stride 1, padding 0, dilation 1, groups 1, with bias "
                                         f"({n.name}: stride {stride} padding {padding} groups {groups})")
            W = const(w)
            if W.shape[-1] != W.shape[-2] or W.shape[-1] % 2 != 1:
                raise UnsupportedOpError(f"{n.name}: square odd kernels only, got {W.shape}")
            layers.append(ConvLayer(W, const(b), clip))
            clip = None
            n = x
        elif k == "clip":
            if clip is not None:
                raise UnsupportedOpError(f"{n.name}: two activations in a row")
            if n.target == torch.ops.aten.relu.default:
                raise UnsupportedOpError(f"{n.name}: unbounded relu; use hardtanh(0, hi) so int8 has a range")
            lo = n.args[1] if len(n.args) > 1 else n.kwargs.get("min_val", -1.0)
            hi = n.args[2] if len(n.args) > 2 else n.kwargs.get("max_val", 1.0)
            if lo is None or hi is None or float(lo) != 0.0 or not float(hi) > 0:
                raise UnsupportedOpError(f"{n.name}: activation must be clip(0, hi>0), got ({lo}, {hi})")
            clip = float(hi)
            n = n.args[0]
        elif k == "pad":
            if layers == [] or net.pad:
                raise UnsupportedOpError("pad is only allowed once, on the input")
            p = list(n.args[1])
            if n.target == torch.ops.aten.constant_pad_nd.default:
                mode, val = "constant", (n.args[2] if len(n.args) > 2 else 0.0)
            elif n.target == torch.ops.aten.replication_pad2d.default:
                mode, val = "replicate", None
            else:
                mode = n.args[2] if len(n.args) > 2 else "constant"
                val = n.args[3] if len(n.args) > 3 else (n.kwargs.get("value") or 0.0)
            if len(set(p)) != 1 or len(p) != 4 or mode not in ("constant", "replicate") \
                    or (mode == "constant" and float(val or 0.0) != 0.0):
                raise UnsupportedOpError(f"pad must be a symmetric zero or replicate pad on H and W, "
                                         f"got {p} {mode} {val}")
            net.pad, net.pad_mode = int(p[0]), mode
            n = n.args[0]
        elif n.op == "placeholder" and n.name not in consts:
            break
        else:
            raise UnsupportedOpError(f"unexpected {op_name(n.target) if n.op == 'call_function' else n.op} "
                                     f"({n.name}) in the conv chain")
    if clip is not None:
        raise UnsupportedOpError("an activation directly on the input")
    if not layers:
        raise UnsupportedOpError("no conv layers")
    layers.reverse()
    if layers[-1].clip_hi is not None:
        raise UnsupportedOpError("the last conv must not have an activation")
    for i, l in enumerate(layers[:-1]):
        if l.clip_hi is None:
            raise UnsupportedOpError(f"conv{i}: hidden conv without a clip(0, hi) activation")
    net.layers = layers
    return net


# ------------------------------------------------------------------------------------------ quantize

def quantize_multiplier(real: float):
    """Float scale in (0, 1) -> (mult in [2^30, 2^31), shift in [0, 31]): the C2 requant encoding."""
    if not 0.0 < real < 1.0:
        raise ValueError(f"requant multiplier {real} outside (0, 1); activation ranges are off")
    shift = 0
    while real < 0.5:
        real *= 2.0
        shift += 1
    m = int(round(real * (1 << 31)))
    if m == (1 << 31):
        m //= 2
        shift -= 1
    if not 0 <= shift <= 31:
        raise ValueError(f"requant shift {shift} outside [0, 31]")
    return m, shift


def quantize_convnet(net: ConvNet, in_step=1.0) -> QConvNet:
    """Per-channel int8 weights + C2 requant (module docstring). in_step: real units per input code, scalar or
    per input channel; it is folded into the first layer's weights."""
    if not net.rounded and net.out_hi is not None:
        raise UnsupportedOpError("a clamped output must also be rounded (unit 1 codes)")
    in_step = np.broadcast_to(np.asarray(in_step, np.float64), (net.layers[0].weight.shape[1],)).copy()
    q = []
    prev_step = None
    for i, l in enumerate(net.layers):
        last = i == len(net.layers) - 1
        w = l.weight.astype(np.float64)
        if i == 0:
            w = w * in_step.reshape(1, -1, 1, 1)
        step_in = 1.0 if i == 0 else prev_step
        out_step = 1.0 if last else l.clip_hi / 255.0
        # the floor keeps M >= 2^-30 (shift <= 30) for near-zero channels
        sw = np.maximum(np.abs(w).max(axis=(1, 2, 3)) / 127.0, out_step / step_in * 2.0 ** -30)
        wq = np.clip(np.round(w / sw[:, None, None, None]), -127, 127)
        scale_acc = sw * step_in
        zsum = 0.0 if i == 0 else 128.0 * wq.sum(axis=(1, 2, 3))
        M = scale_acc / out_step
        zp = 0 if last else -128
        bias = zsum + np.round(l.bias / scale_acc) + (np.round(zp / M) if zp else 0.0)
        if np.any(np.abs(bias) > INT32_MAX):
            raise ValueError(f"conv{i}: bias overflows int32")
        mult, shift = zip(*(quantize_multiplier(float(r)) for r in M))
        q.append(QLayer(wq.astype(np.int8), bias.astype(np.int64).astype(np.int32), np.array(mult, np.int32),
                        np.array(shift, np.int32), out_step, zp))
        prev_step = out_step
    lo = None if net.out_lo is None else int(net.out_lo)
    hi = None if net.out_hi is None else tuple(int(v) for v in net.out_hi)
    return QConvNet(q, net.pad, net.pad_mode, net.shuffle, lo, hi, in_step)


# ------------------------------------------------------------------------------------- integer reference

def _srdhm(a, b):
    a, b = np.asarray(a, np.int64), np.asarray(b, np.int64)
    ab = a * b
    s = ab + np.where(ab >= 0, 1 << 30, 1 - (1 << 30))
    q = np.where(s >= 0, s >> 31, -((-s) >> 31))
    return np.where((a == INT32_MIN) & (b == INT32_MIN), INT32_MAX, q)


def _rdivpot(x, e):
    x, e = np.asarray(x, np.int64), np.asarray(e, np.int64)
    mask = (np.int64(1) << e) - 1
    return (x >> e) + ((x & mask) > ((mask >> 1) + (x < 0)))


def requant(acc, mult, shift, bias):
    """C2: clamp_int8(rdivpot(srdhm(wrap32(acc + bias), mult), shift)), per-channel on the last axis."""
    x = np.asarray(acc, np.int64) + np.asarray(bias, np.int64)
    x = ((x + (1 << 31)) % (1 << 32)) - (1 << 31)
    return np.clip(_rdivpot(_srdhm(x, mult), shift), -128, 127)


def _conv_valid(x, w):
    """x int64 [H, W, ci], w int [co, ci, k, k] -> int64 [H-k+1, W-k+1, co]."""
    k = w.shape[-1]
    H, W = x.shape[0] - k + 1, x.shape[1] - k + 1
    acc = np.zeros((H, W, w.shape[0]), np.int64)
    for dy in range(k):
        for dx in range(k):
            acc += x[dy:dy + H, dx:dx + W] @ w[:, :, dy, dx].T.astype(np.int64)
    return acc


def run_int(q: QConvNet, codes):
    """Integer reference: codes int [H, W, ci] -> output codes int64 [r*H', r*W', co / r^2]."""
    x = np.pad(np.asarray(codes, np.int64), ((q.pad, q.pad), (q.pad, q.pad), (0, 0)),
               mode="edge" if q.pad_mode == "replicate" else "constant")
    for l in q.layers:
        x = requant(_conv_valid(x, l.w), l.mult, l.shift, l.bias)   # raw codes; the next bias holds the +128
    r = q.shuffle
    H, W, C = x.shape
    c = C // (r * r)
    out = x.reshape(H, W, c, r, r).transpose(0, 3, 1, 4, 2).reshape(H * r, W * r, c)  # torch pixel_shuffle
    if q.out_lo is not None:
        out = np.maximum(out, q.out_lo)
    if q.out_hi is not None:
        out = np.minimum(out, np.asarray(q.out_hi, np.int64))
    return out
