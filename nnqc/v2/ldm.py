"""3D mask latent diffusion network (stage 2 of nnQC v2).

nnQC uses **hybrid conditioning** in one UNet call:

- concat: the candidate mask, resized to the latent grid, is extra input channels;
- cross-attention: the expert tokens (scan, organ name, ...) are the ``context``.

MONAI's ``DiffusionInferer`` accepts only one of the two modes, thus this module
calls ``DiffusionModelUNet`` directly. The scheduler, the training target and the
sampling loop are not part of this module.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from monai.networks.nets import DiffusionModelUNet
from torch import nn


def resize_candidate_to_latent(
    candidate_mask: torch.Tensor, latent_spatial_shape: Sequence[int]
) -> torch.Tensor:
    """Resize a candidate mask to the latent grid.

    A one-hot mask (more than 1 channel) uses ``area`` resizing: each latent voxel
    gets the fraction of each class inside it. A label map (1 channel) uses
    ``nearest`` resizing, because an average of class indices has no meaning.
    This is the same rule as in nnQC v1.
    """
    is_one_hot = candidate_mask.shape[1] > 1
    resize_mode = "area" if is_one_hot else "nearest"

    return F.interpolate(candidate_mask.float(), size=tuple(latent_spatial_shape), mode=resize_mode)


class MaskLDM3D(nn.Module):
    """Predict the diffusion target for a noisy 3D mask latent.

    Args:
        latent_channels: channels of the mask latent (from ``MaskAutoencoder3D``).
        candidate_channels: channels of the candidate mask: ``num_classes`` if one-hot,
            1 if a label map.
        context_dim: size of each expert token.
        channels: feature channels of each UNet level.
        attention_levels: which levels have (cross-)attention.
        num_res_blocks: residual blocks in each level.
        num_head_channels: channels per attention head.
        norm_num_groups: groups for the group normalization layers.
    """

    def __init__(
        self,
        latent_channels: int,
        candidate_channels: int,
        context_dim: int,
        channels: Sequence[int] = (64, 128, 256),
        attention_levels: Sequence[bool] = (False, True, True),
        num_res_blocks: int = 2,
        num_head_channels: int = 32,
        norm_num_groups: int = 32,
    ) -> None:
        super().__init__()

        self.latent_channels = latent_channels
        self.candidate_channels = candidate_channels
        self.context_dim = context_dim

        self.unet = DiffusionModelUNet(
            spatial_dims=3,
            in_channels=latent_channels + candidate_channels,
            out_channels=latent_channels,
            channels=channels,
            attention_levels=attention_levels,
            num_res_blocks=num_res_blocks,
            num_head_channels=num_head_channels,
            norm_num_groups=norm_num_groups,
            with_conditioning=True,
            cross_attention_dim=context_dim,
        )

    def forward(
        self,
        noisy_mask_latent: torch.Tensor,
        timesteps: torch.Tensor,
        candidate_mask: torch.Tensor,
        context_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """Predict the diffusion target (for example the noise) for ``noisy_mask_latent``.

        Args:
            noisy_mask_latent: [batch, latent_channels, x, y, z].
            timesteps: [batch] integer diffusion steps.
            candidate_mask: [batch, candidate_channels, X, Y, Z] at mask resolution.
            context_tokens: [batch, tokens, context_dim], from ``TeamOfExperts``.
        """
        latent_spatial_shape = noisy_mask_latent.shape[2:]
        candidate_at_latent_size = resize_candidate_to_latent(candidate_mask, latent_spatial_shape)

        # Concat conditioning: the candidate is extra input channels.
        unet_input = torch.cat([noisy_mask_latent, candidate_at_latent_size], dim=1)

        # Cross-attention conditioning: the expert tokens are the context.
        return self.unet(unet_input, timesteps=timesteps, context=context_tokens)
