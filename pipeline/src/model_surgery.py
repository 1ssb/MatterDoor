"""State-dict surgery: decompose → fuse → recompose models for faster inference.

Algebraic weight transformations that produce numerically identical outputs with
fewer operations (fewer kernel launches, fewer intermediate buffers).

DepthPro (DINOv2-L/16 backbone via timm)
=========================================
1. **LayerScale folding** – Every transformer block applies a learned per-channel
   scale (``LayerScale.gamma``) after attention (``ls1``) and after MLP (``ls2``).
   Since the immediately preceding layer is a Linear (``attn.proj`` / ``mlp.fc2``),
   the element-wise multiplication can be folded into the Linear's weight and
   bias.  Eliminates 2 × 24 = 48 element-wise ops.

All transformations operate on a loaded ``model.eval()`` state and must be called
**before** ``torch.compile``.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from src.utils.ioutils import get_logger

# ---------------------------------------------------------------------------
# DepthPro: LayerScale folding
# ---------------------------------------------------------------------------


def _fold_layerscale(block: nn.Module, ls_attr: str, linear_attr: str) -> bool:
    """Fold LayerScale gamma into the preceding Linear layer.

    ``block.ls_attr.gamma`` is absorbed into ``linear.weight`` and ``linear.bias``,
    then ``block.ls_attr`` is replaced with ``nn.Identity()``.

    Returns True on success.
    """
    ls = getattr(block, ls_attr, None)
    if ls is None or not hasattr(ls, "gamma"):
        return False

    gamma = ls.gamma.data  # (embed_dim,)

    # Resolve the linear layer (may be nested, e.g. "attn.proj")
    parts = linear_attr.split(".")
    obj = block
    for p in parts:
        obj = getattr(obj, p, None)
        if obj is None:
            return False
    linear: nn.Linear = obj

    with torch.no_grad():
        # W_new[i, :] = gamma[i] * W_old[i, :]
        linear.weight.mul_(gamma.unsqueeze(1))
        if linear.bias is not None:
            linear.bias.mul_(gamma)

    setattr(block, ls_attr, nn.Identity())
    return True


def _fold_depthpro_layerscales(model: nn.Module) -> int:
    """Fold all LayerScale modules in DepthPro's DINOv2-L encoder blocks.

    Returns the number of LayerScale modules folded.
    """
    folded = 0

    # DepthPro has encoder.patch_encoder.model.blocks (24 transformer blocks)
    # and optionally encoder.image_encoder.model.blocks
    encoder_paths = []
    for _name, mod in model.named_modules():
        if hasattr(mod, "blocks") and hasattr(mod, "patch_embed"):
            encoder_paths.append(mod)

    for encoder in encoder_paths:
        for blk in encoder.blocks:
            # ls1 → attn.proj
            if _fold_layerscale(blk, "ls1", "attn.proj"):
                folded += 1
            # ls2 → mlp.fc2
            if _fold_layerscale(blk, "ls2", "mlp.fc2"):
                folded += 1

    return folded


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def optimize_depthpro(model: nn.Module) -> nn.Module:
    """Apply all safe algebraic fusions to a DepthPro model (in eval mode).

    Must be called after ``model.eval()`` and before ``torch.compile()``.
    """
    log = get_logger()

    n_ls = _fold_depthpro_layerscales(model)
    if n_ls:
        log.info("DepthPro surgery: folded %d LayerScale modules into Linear weights", n_ls)

    return model
