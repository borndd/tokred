"""DeiT-S forward pass with one token-reduction step inserted before block `depth`.
All reducers share the same pretrained weights; nothing is trained."""
import torch
import timm

from . import config
from .reducers import reduce_tokens, high_freq_ratio


def load_model(device):
    model = timm.create_model(config.MODEL_NAME, pretrained=True)
    return model.eval().to(device)


def _attn_parts(block, x):
    """q, k of `block`'s attention for tokens x (B, N, C). Works with timm's Attention."""
    attn = block.attn
    b, n, c = x.shape
    h = block.norm1(x)
    qkv = attn.qkv(h).reshape(b, n, 3, attn.num_heads, c // attn.num_heads).permute(2, 0, 3, 1, 4)
    q, k = qkv[0], qkv[1]
    if hasattr(attn, "q_norm"):
        q, k = attn.q_norm(q), attn.k_norm(k)
    return q, k, attn.scale


@torch.no_grad()
def forward_reduced(model, images, reducer="none", keep=196, depth=4, want_hf=False):
    """Returns (logits over 1000 classes, final [CLS] feature, optional HF ratios)."""
    x = model.patch_embed(images)
    x = model._pos_embed(x)
    x = model.patch_drop(x)
    x = model.norm_pre(x)
    hf = None
    for i, block in enumerate(model.blocks):
        if i == depth:
            if want_hf:
                hf = high_freq_ratio(x[:, 1:], config.GRID)
            if reducer != "none":
                cls, patches = x[:, :1], x[:, 1:]
                metric = cls_attn = None
                if reducer in ("tome", "prune"):
                    q, k, scale = _attn_parts(block, x)
                    if reducer == "tome":
                        metric = k[:, :, 1:].mean(dim=1)                   # keys, mean over heads
                    else:
                        a = (q[:, :, :1] @ k.transpose(-2, -1)) * scale  # [CLS] query
                        cls_attn = a.softmax(dim=-1)[:, :, 0, 1:].mean(dim=1)
                patches = reduce_tokens(reducer, patches, keep, config.GRID, metric, cls_attn)
                x = torch.cat([cls, patches], dim=1)
        x = block(x)
    x = model.norm(x)
    feat = x[:, 0]
    logits = model.forward_head(x)
    return logits, feat, hf
