"""Conv-net frontend: capture rules, quantization against the float module, and the integer reference.
Needs torch only (not NANOGPT_DIR)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
nn = torch.nn
F = torch.nn.functional

from anvil.frontend.convnet import (UnsupportedOpError, capture_convnet, quantize_convnet,  # noqa: E402
                                    quantize_multiplier, requant, run_int)

pytestmark = pytest.mark.torch
LEVELS = (31.0, 63.0, 31.0)


class Espcn(nn.Module):
    """ESPCN-class 2x upscaler on integer colour codes, the Mirage S shape (pad, 2 clipped convs, conv, shuffle,
    round, clamp to per-channel levels)."""

    def __init__(self, c1=8, c2=16, k3=1, hi=(3.0, 2.0), seed=0, pad_mode="constant"):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.c = nn.ModuleList([nn.Conv2d(3, c1, 3), nn.Conv2d(c1, c2, 3), nn.Conv2d(c2, 12, k3)])
        with torch.no_grad():
            for conv, s in zip(self.c, (0.05, 0.15, 0.4)):
                conv.weight.copy_(torch.randn(conv.weight.shape, generator=g) * s)
                conv.bias.copy_(torch.randn(conv.bias.shape, generator=g) * 0.2)
            self.c[2].bias.add_(torch.tensor(LEVELS).repeat_interleave(4) / 2)
        self.hi = hi
        self.pad = 2 + k3 // 2
        self.pad_mode = pad_mode
        self.register_buffer("lv", torch.tensor(LEVELS).view(1, 3, 1, 1))

    def forward(self, x):
        x = F.pad(x, (self.pad,) * 4, mode=self.pad_mode)
        x = F.hardtanh(self.c[0](x), 0.0, self.hi[0])
        x = torch.clamp(self.c[1](x), 0.0, self.hi[1])
        y = torch.round(F.pixel_shuffle(self.c[2](x), 2))
        return torch.minimum(torch.clamp(y, 0), self.lv)


def codes(H, W, seed=1):
    rng = np.random.default_rng(seed)
    return np.stack([rng.integers(0, int(v) + 1, (H, W)) for v in LEVELS], -1)


def test_capture_structure():
    net = capture_convnet(Espcn(k3=3), (torch.zeros(1, 3, 8, 8),))
    assert net.pad == 3 and net.shuffle == 2 and net.rounded and net.out_lo == 0.0
    assert net.out_hi == LEVELS
    assert [l.weight.shape for l in net.layers] == [(8, 3, 3, 3), (16, 8, 3, 3), (12, 16, 3, 3)]
    assert [l.clip_hi for l in net.layers] == [3.0, 2.0, None]
    assert "conv2 16->12 k3 act=none" in net.text()


@pytest.mark.parametrize("k3, pad_mode", [(1, "constant"), (3, "constant"), (3, "replicate")])
def test_int_reference_tracks_float(k3, pad_mode):
    """Integer reference vs the float module on integer inputs: quantization error only (int8 weights,
    255-step activations), so nearly every output code is within one level."""
    m = Espcn(k3=k3, pad_mode=pad_mode).double()
    x = codes(20, 24)
    want = m(torch.from_numpy(x).permute(2, 0, 1)[None].double())[0].permute(1, 2, 0).detach().numpy()
    q = quantize_convnet(capture_convnet(m, (torch.zeros(1, 3, 8, 8, dtype=torch.float64),)))
    assert q.pad_mode == pad_mode
    got = run_int(q, x)
    assert got.shape == want.shape == (40, 48, 3)
    d = np.abs(got - want)
    assert d.max() <= 2 and (d <= 1).mean() > 0.99, (d.max(), (d <= 1).mean())
    assert q.macs_per_input_pixel() == 3 * 8 * 9 + 8 * 16 * 9 + 16 * 12 * k3 * k3


def test_requant_matches_gemmlowp_examples():
    """C2 spot values (gemmlowp SRDHM + RoundingDivideByPOT): 0.5 * 2^31 multiplier halves with rounding."""
    m, s = quantize_multiplier(0.25)
    assert (m, s) == (1 << 30, 1)
    assert requant(np.array([7, -7, 100, -100, 1000]), m, s, 0).tolist() == [2, -2, 25, -25, 127]
    assert requant(np.array([-1000]), m, s, 0).tolist() == [-128]


def test_quantize_rules():
    q = quantize_convnet(capture_convnet(Espcn(), (torch.zeros(1, 3, 8, 8),)))
    for i, l in enumerate(q.layers):
        assert l.w.dtype == np.int8 and np.abs(l.w).max(axis=(1, 2, 3)).min() == 127   # per-channel max -> 127
        assert np.all((l.mult >= 1 << 30)) and np.all((l.shift >= 0) & (l.shift <= 31))
        assert l.zero_point == (0 if i == 2 else -128)
    assert q.layers[0].out_step == pytest.approx(3.0 / 255)


class _Relu(nn.Module):
    def __init__(self):
        super().__init__()
        self.c = nn.Conv2d(3, 4, 3)
        self.d = nn.Conv2d(4, 4, 1)

    def forward(self, x):
        return self.d(F.relu(self.c(x)))


class _Strided(nn.Module):
    def __init__(self):
        super().__init__()
        self.c = nn.Conv2d(3, 4, 3, stride=2)

    def forward(self, x):
        return self.c(x)


class _Sigmoid(nn.Module):
    def __init__(self):
        super().__init__()
        self.c = nn.Conv2d(3, 4, 3)

    def forward(self, x):
        return torch.sigmoid(self.c(x))


@pytest.mark.parametrize("mod, msg", [(_Relu, "unbounded relu"), (_Strided, "stride 1"),
                                      (_Sigmoid, "aten.sigmoid")])
def test_rejects(mod, msg):
    with pytest.raises(UnsupportedOpError, match=msg):
        capture_convnet(mod(), (torch.zeros(1, 3, 8, 8),))
