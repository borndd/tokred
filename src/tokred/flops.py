"""Analytic cost of DeiT-S with one reduction step (multiply-accumulates, the usual
'GFLOPs' convention of the ViT / ToMe papers)."""

D, BLOCKS, MLP_RATIO, PATCH_TOKENS = 384, 12, 4, 196


def block_macs(n, d=D):
    # qkv (3) + projection (1) + MLP (2 * ratio) linear layers, plus QK^T and AV
    return (4 + 2 * MLP_RATIO) * n * d * d + 2 * n * n * d


def model_gmacs(reducer="none", keep=196, depth=4):
    patch_embed = PATCH_TOKENS * (16 * 16 * 3) * D
    n_full, n_red = PATCH_TOKENS + 1, keep + 1
    total = patch_embed
    for i in range(BLOCKS):
        total += block_macs(n_full if (reducer == "none" or i < depth) else n_red)
    if reducer in ("tome", "prune"):            # extra q/k projection to get the metric
        total += 2 * n_full * D * D
    return total / 1e9
