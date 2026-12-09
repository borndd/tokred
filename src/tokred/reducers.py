"""Token reducers. Each takes the patch tokens of one ViT layer (the [CLS] token is
kept aside by the caller) and returns exactly `keep` tokens, so every reducer has the
same cost in the remaining blocks.

    x       : (B, N, C) patch tokens, N = 196 (14 x 14 grid, row-major)
    keep    : 98 (50 %) or 49 (75 % reduction)
    metric  : (B, N, Cm) similarity features (ToMe uses the attention keys)
    cls_attn: (B, N) attention of [CLS] to each patch (pruning)
"""
import math
import torch
import torch.nn.functional as F

# Daubechies-2 low-pass filter (orthonormal, sums to sqrt(2)); normalised to sum 1
# so that the LL band has the same scale as average pooling.
DB2 = torch.tensor([0.48296291314469025, 0.836516303737469,
                    0.22414386804185735, -0.12940952255092145])
DB2 = DB2 / DB2.sum()
HAAR = torch.tensor([0.5, 0.5])


def _to_grid(x, grid):
    b, n, c = x.shape
    assert n == grid * grid, f"expected {grid*grid} tokens, got {n}"
    return x.transpose(1, 2).reshape(b, c, grid, grid)


def _from_grid(g):
    b, c, h, w = g.shape
    return g.reshape(b, c, h * w).transpose(1, 2)


def _lowpass_1d(g, filt, dim):
    """Periodised low-pass filtering + downsampling by 2 along `dim` (2 = rows, 3 = cols).
    Same as the approximation branch of a single-level DWT with mode='periodization'."""
    k = filt.numel()
    c = g.shape[1]
    w = filt.to(g)                         # conv1d is correlation
    if dim == 3:
        h_, w_ = g.shape[2], g.shape[3]
        t = g.permute(0, 2, 1, 3).reshape(-1, c, w_)
    else:
        h_, w_ = g.shape[2], g.shape[3]
        t = g.permute(0, 3, 1, 2).reshape(-1, c, h_)
    s0 = k // 2 - 1; t = F.pad(t, (0, k - 2 + s0), mode="circular")[..., s0:]     # periodic extension
    t = F.conv1d(t, w.view(1, 1, k).repeat(c, 1, 1), stride=2, groups=c)
    if dim == 3:
        return t.reshape(g.shape[0], h_, c, -1).permute(0, 2, 1, 3)
    return t.reshape(g.shape[0], w_, c, -1).permute(0, 2, 3, 1)


def wavelet_ll(x, keep, grid, filt):
    """Keep the low-frequency (LL) band. 49 tokens: both axes (7x7); 98: columns only (14x7)."""
    g = _to_grid(x, grid)
    g = _lowpass_1d(g, filt, dim=3)
    if keep == grid * grid // 4:
        g = _lowpass_1d(g, filt, dim=2)
    elif keep != grid * grid // 2:
        raise ValueError("wavelet reducers support keep = N/2 or N/4")
    return _from_grid(g)


def avgpool(x, keep, grid):
    g = _to_grid(x, grid)
    kernel = (2, 2) if keep == grid * grid // 4 else (1, 2)
    if keep not in (grid * grid // 4, grid * grid // 2):
        raise ValueError("avgpool supports keep = N/2 or N/4")
    return _from_grid(F.avg_pool2d(g, kernel))


def prune(x, keep, cls_attn):
    """Keep the `keep` tokens that [CLS] attends to most (EViT-style, no fusion)."""
    idx = cls_attn.topk(keep, dim=1).indices.sort(dim=1).values
    return x.gather(1, idx[..., None].expand(-1, -1, x.shape[-1]))


def _bipartite_step(x, metric, size, r):
    """One step of ToMe bipartite soft matching (Bolya et al., 2023): merge r tokens of
    set A into their most similar token in set B, size-weighted average."""
    a, b = metric[:, ::2], metric[:, 1::2]
    a = a / a.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    b = b / b.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    scores = a @ b.transpose(-1, -2)
    node_max, node_idx = scores.max(dim=-1)
    edge_idx = node_max.argsort(dim=-1, descending=True)[..., None]
    unm_idx, src_idx = edge_idx[:, r:], edge_idx[:, :r]
    dst_idx = node_idx[..., None].gather(1, src_idx)

    def merge(t):
        src, dst = t[:, ::2], t[:, 1::2]
        n, t1, c = src.shape
        unm = src.gather(1, unm_idx.expand(n, t1 - r, c))
        src = src.gather(1, src_idx.expand(n, r, c))
        dst = dst.scatter_reduce(1, dst_idx.expand(n, r, c), src, reduce="sum")
        return torch.cat([unm, dst], dim=1)

    x = merge(x * size)
    m = merge(metric * size)
    size = merge(size)
    return x / size, m / size, size


def tome(x, keep, metric):
    """Merge down to `keep` tokens at this layer (one or more bipartite steps; each step
    can remove at most half of the tokens)."""
    size = torch.ones_like(x[..., :1])
    while x.shape[1] > keep:
        r = min(x.shape[1] - keep, x.shape[1] // 2)
        x, metric, size = _bipartite_step(x, metric, size, r)
    return x


def reduce_tokens(name, x, keep, grid, metric=None, cls_attn=None):
    if name == "tome":
        return tome(x, keep, metric)
    if name == "prune":
        return prune(x, keep, cls_attn)
    if name == "avgpool":
        return avgpool(x, keep, grid)
    if name == "haar":
        return wavelet_ll(x, keep, grid, HAAR)
    if name == "db2":
        return wavelet_ll(x, keep, grid, DB2)
    raise ValueError(f"unknown reducer {name}")


def high_freq_ratio(x, grid):
    """Share of spectral energy outside the low-frequency quarter of the 2-D spectrum of
    the token grid (per channel, averaged). Used for the mechanism diagnostic."""
    g = _to_grid(x, grid).float()
    g = g - g.mean(dim=(2, 3), keepdim=True)
    spec = torch.fft.fftshift(torch.fft.fft2(g), dim=(2, 3)).abs() ** 2
    c0, half = grid // 2, grid // 4
    low = spec[..., c0 - half:c0 + half + 1, c0 - half:c0 + half + 1].sum(dim=(2, 3))
    total = spec.sum(dim=(2, 3)).clamp_min(1e-12)
    return (1 - low / total).mean(dim=1)          # (B,)
