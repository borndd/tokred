"""Unit tests: run with  python run.py test  (CPU only, no data, no download)."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tokred import reducers as R            # noqa: E402
from tokred.flops import model_gmacs       # noqa: E402

G = 14


@pytest.fixture
def x():
    torch.manual_seed(0)
    return torch.randn(2, G * G, 384)


@pytest.mark.parametrize("name", ["tome", "prune", "avgpool", "haar", "db2"])
@pytest.mark.parametrize("keep", [98, 49])
def test_output_has_exactly_keep_tokens(x, name, keep):
    metric = torch.randn(2, G * G, 64)
    cls_attn = torch.rand(2, G * G)
    out = R.reduce_tokens(name, x, keep, G, metric, cls_attn)
    assert out.shape == (2, keep, 384)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("keep", [98, 49])
def test_haar_equals_average_pooling(x, keep):
    assert torch.allclose(R.reduce_tokens("haar", x, keep, G), R.reduce_tokens("avgpool", x, keep, G), atol=1e-5)


def test_db2_is_a_different_lowpass(x):
    assert not torch.allclose(R.reduce_tokens("db2", x, 49, G), R.reduce_tokens("avgpool", x, 49, G), atol=1e-3)


def test_lowpass_keeps_constant_signal():
    const = torch.ones(1, G * G, 8) * 3.0
    for name in ["haar", "db2", "avgpool"]:
        assert torch.allclose(R.reduce_tokens(name, const, 49, G), torch.full((1, 49, 8), 3.0), atol=1e-5)


def test_db2_matches_pywavelets_if_available():
    """Our LL band x 2 equals PyWavelets' periodised db2 LL band (up to a circular shift)."""
    pywt = pytest.importorskip("pywt")
    import numpy as np
    img = np.random.default_rng(0).standard_normal((G, G)).astype(np.float32)
    ll = pywt.dwt2(img, "db2", mode="periodization")[0]
    t = torch.from_numpy(img).reshape(1, G * G, 1)
    ours = R.reduce_tokens("db2", t, 49, G).reshape(7, 7).numpy() * 2.0
    assert any(np.allclose(np.roll(ours, (i, j), (0, 1)), ll, atol=1e-4) for i in range(7) for j in range(7))


def test_tome_preserves_weighted_mean(x):
    out = R.tome(x, 49, torch.randn(2, G * G, 64))
    # merging is a size-weighted average, so the total "mass" is unchanged only with sizes;
    # here we check the output is a convex combination: values stay within input range
    assert out.min() >= x.min() - 1e-5 and out.max() <= x.max() + 1e-5


def test_prune_keeps_highest_attention(x):
    attn = torch.zeros(2, G * G)
    attn[:, :49] = 1.0
    out = R.prune(x, 49, attn)
    assert torch.allclose(out, x[:, :49])


def test_high_freq_ratio_noise_vs_smooth():
    smooth = torch.linspace(0, 1, G).repeat(G, 1).reshape(1, G * G, 1).repeat(1, 1, 4)
    noise = torch.randn(1, G * G, 4)
    assert R.high_freq_ratio(noise, G) > R.high_freq_ratio(smooth, G)


def test_flops_match_and_reduce():
    full = model_gmacs()
    assert 4.4 < full < 4.8                        # DeiT-S is about 4.6 GFLOPs
    for keep in (98, 49):
        costs = {r: model_gmacs(r, keep, 4) for r in ["avgpool", "haar", "db2"]}
        assert len(set(round(c, 6) for c in costs.values())) == 1
        assert costs["db2"] < full
    assert model_gmacs("db2", 49, 4) < model_gmacs("db2", 98, 4)
