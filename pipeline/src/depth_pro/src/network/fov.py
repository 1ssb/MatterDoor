# type: ignore
# Copyright (C) 2024 Apple Inc. All Rights Reserved.
# Field of View network architecture.

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class FOVNetwork(nn.Module):
    """Field of View estimation network."""

    def __init__(
        self,
        num_features: int,
        fov_encoder: Optional[nn.Module] = None,
    ):
        """Initialize FOVNetwork."""
        super().__init__()

        fov_head0 = [
            nn.Conv2d(
                num_features, num_features // 2, kernel_size=3, stride=2, padding=1
            ),  # 128 x 24 x 24
            nn.ReLU(True),
        ]
        fov_head = [
            nn.Conv2d(
                num_features // 2, num_features // 4, kernel_size=3, stride=2, padding=1
            ),  # 64 x 12 x 12
            nn.ReLU(True),
            nn.Conv2d(
                num_features // 4, num_features // 8, kernel_size=3, stride=2, padding=1
            ),  # 32 x 6 x 6
            nn.ReLU(True),
            nn.Conv2d(num_features // 8, 1, kernel_size=6, stride=1, padding=0),
        ]
        if fov_encoder is not None:
            embed_dim = getattr(fov_encoder, 'embed_dim', num_features // 2)
            self.encoder = nn.Sequential(
                fov_encoder, nn.Linear(embed_dim, num_features // 2)  # type: ignore
            )
            self.downsample = nn.Sequential(*fov_head0)
        else:
            fov_head = fov_head0 + fov_head
        self.head = nn.Sequential(*fov_head)
        
        # Default FOV values for common scenarios (in degrees)
        # These can be used as fallbacks or for validation
        self.default_fov = {
            'standard': 55.0,  # A common default for standard lenses
            'wide': 75.0,      # Wide angle lens
            'ultra_wide': 95.0, # Ultra wide lens
            'telephoto': 28.0  # Telephoto lens
        }
        
        # FOV range for validity checking
        self.min_valid_fov = 10.0  # Very narrow telephoto
        self.max_valid_fov = 120.0  # Ultra wide

    def forward(self, x: torch.Tensor, lowres_feature: torch.Tensor) -> torch.Tensor:
        """Forward the fov network.

        Args:
        ----
            x (torch.Tensor): Input image.
            lowres_feature (torch.Tensor): Low resolution feature.

        Returns:
        -------
            The field of view tensor.

        """
        if hasattr(self, "encoder"):
            x = F.interpolate(
                x,
                size=None,
                scale_factor=0.25,
                mode="bilinear",
                align_corners=False,
            )
            x = self.encoder(x)[:, 1:].permute(0, 2, 1)
            lowres_feature = self.downsample(lowres_feature)
            x = x.reshape_as(lowres_feature) + lowres_feature
        else:
            x = lowres_feature
            
        # Get estimated FOV
        fov = self.head(x)
        
        # Apply validity constraints to the estimated FOV
        # This prevents extreme values that could lead to poor depth estimation
        fov = torch.clamp(fov, min=self.min_valid_fov, max=self.max_valid_fov)
        
        return fov
        
    def validate_fov(self, fov_value: torch.Tensor) -> torch.Tensor:
        """Validate the estimated FOV and provide fallback if needed.
        
        Args:
        ----
            fov_value: The estimated FOV in degrees
            
        Returns:
        -------
            Validated FOV value
        """
        batch_size = fov_value.shape[0]
        device = fov_value.device
        
        # Create fallback tensor of default values
        fallback = torch.full((batch_size, 1, 1, 1), 
                             self.default_fov['standard'], 
                             device=device)
        
        # Check if the estimated FOV is within valid range
        valid_mask = (fov_value >= self.min_valid_fov) & (fov_value <= self.max_valid_fov)
        
        # Replace invalid values with the standard default
        validated_fov = torch.where(valid_mask, fov_value, fallback)
        
        return validated_fov
