# type: ignore
# Copyright (C) 2024 Apple Inc. All Rights Reserved.

try:
    from timm.layers import resample_abs_pos_embed
except ImportError:
    # Keep import error quiet to avoid noisy startup; consumers will see failure when used
    pass
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from typing import Any, List, Tuple


# Custom type for dynamically modified modules
class DynamicViTModule(nn.Module):
    """Type stub for dynamically modified ViT modules."""
    hooks: List[int]
    model: nn.Module
    features: List[int]
    vit_features: int
    start_index: int
    patch_size: Tuple[int, int]
    is_vit: bool
    forward: Any
    patch_embed: Any
    pos_embed: torch.nn.Parameter
    num_prefix_tokens: int
    no_embed_class: bool


def make_vit_b16_backbone(
    model: nn.Module,
    encoder_feature_dims: List[int],
    encoder_feature_layer_ids: List[int],
    vit_features: int,
    start_index: int = 1,
    use_grad_checkpointing: bool = False,
) -> DynamicViTModule:
    """Make a ViTb16 backbone for the DPT model."""
    if use_grad_checkpointing:
        model.set_grad_checkpointing()

    vit_model = DynamicViTModule()
    vit_model.hooks = encoder_feature_layer_ids
    vit_model.model = model
    vit_model.features = encoder_feature_dims
    vit_model.vit_features = vit_features
    # Type ignore for dynamic attribute assignment
    vit_model.model.start_index = start_index  # type: ignore
    vit_model.model.patch_size = vit_model.model.patch_embed.patch_size  # type: ignore
    vit_model.model.is_vit = True  # type: ignore
    vit_model.model.forward = vit_model.model.forward_features  # type: ignore

    return vit_model


def forward_features_eva_fixed(self: Any, x: torch.Tensor) -> torch.Tensor:
    """Encode features."""
    x = self.patch_embed(x)  # type: ignore
    x, rot_pos_embed = self._pos_embed(x)  # type: ignore
    for blk in self.blocks:  # type: ignore
        if self.grad_checkpointing:  # type: ignore
            x = checkpoint(blk, x, rot_pos_embed)  # type: ignore
        else:
            x = blk(x, rot_pos_embed)
    x = self.norm(x)  # type: ignore
    return x


def resize_vit(model: nn.Module, img_size: Tuple[int, int]) -> nn.Module:
    """Resample the ViT module to the given size."""
    patch_size = model.patch_embed.patch_size  # type: ignore
    model.patch_embed.img_size = img_size  # type: ignore
    grid_size = tuple([s // p for s, p in zip(img_size, patch_size)])  # type: ignore
    model.patch_embed.grid_size = grid_size  # type: ignore

    pos_embed = resample_abs_pos_embed(
        model.pos_embed,
        grid_size,  # img_size
        num_prefix_tokens=(
            0 if getattr(model, "no_embed_class", False) else model.num_prefix_tokens
        ),
    )
    model.pos_embed = torch.nn.Parameter(pos_embed)

    return model


def resize_patch_embed(model: nn.Module, new_patch_size: Tuple[int, int] = (16, 16)) -> nn.Module:
    """Resample the ViT patch size to the given one."""
    # interpolate patch embedding
    if hasattr(model, "patch_embed"):
        old_patch_size = model.patch_embed.patch_size  # type: ignore

        if (
            new_patch_size[0] != old_patch_size[0]  # type: ignore
            or new_patch_size[1] != old_patch_size[1]  # type: ignore
        ):
            patch_embed_proj = model.patch_embed.proj.weight  # type: ignore
            patch_embed_proj_bias = model.patch_embed.proj.bias  # type: ignore
            use_bias = True if patch_embed_proj_bias is not None else False
            _, _, h, w = patch_embed_proj.shape

            new_patch_embed_proj = torch.nn.functional.interpolate(
                patch_embed_proj,
                size=[new_patch_size[0], new_patch_size[1]],
                mode="bicubic",
                align_corners=False,
            )
            new_patch_embed_proj = (
                new_patch_embed_proj * (h / new_patch_size[0]) * (w / new_patch_size[1])
            )

            model.patch_embed.proj = nn.Conv2d(  # type: ignore
                in_channels=int(model.patch_embed.proj.in_channels),  # type: ignore
                out_channels=int(model.patch_embed.proj.out_channels),  # type: ignore
                kernel_size=new_patch_size,
                stride=new_patch_size,
                bias=use_bias,
            )

            if use_bias:
                model.patch_embed.proj.bias = patch_embed_proj_bias  # type: ignore

            model.patch_embed.proj.weight = torch.nn.Parameter(new_patch_embed_proj)  # type: ignore

            model.patch_size = new_patch_size  # type: ignore
            model.patch_embed.patch_size = new_patch_size  # type: ignore
            model.patch_embed.img_size = (  # type: ignore
                int(
                    int(model.patch_embed.img_size[0])  # type: ignore
                    * new_patch_size[0]  # type: ignore
                    / old_patch_size[0]  # type: ignore
                ),
                int(
                    int(model.patch_embed.img_size[1])  # type: ignore
                    * new_patch_size[1]  # type: ignore
                    / old_patch_size[1]  # type: ignore
                ),
            )

    return model
