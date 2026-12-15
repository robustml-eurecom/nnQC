"""3D segmentation-mask autoencoder (stage 1 of nnQC v2).

The model is MONAI's ``AutoencoderKL`` with ``spatial_dims=3``. It encodes a
one-hot mask volume into a small spatial latent, and decodes the latent back
into per-class logits. The diffusion model (stage 2) works in this latent space.

This autoencoder is for **masks**. The scan encoder (frozen MAISI) is a separate
model and lives in ``nnqc.v2.experts``.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from monai.networks.nets import AutoencoderKL
from monai.networks.utils import one_hot
from torch import nn


def labels_to_one_hot(label_volume: torch.Tensor, num_classes: int) -> torch.Tensor:
    """Convert class indices [batch, 1, x, y, z] to one-hot [batch, num_classes, x, y, z]."""
    if label_volume.ndim != 5 or label_volume.shape[1] != 1:
        raise ValueError(
            f"Expected labels of shape [batch, 1, x, y, z], got {tuple(label_volume.shape)}."
        )

    return one_hot(label_volume.long(), num_classes=num_classes, dim=1).float()


class MaskAutoencoder3D(nn.Module):
    """Encode one-hot 3D masks into a spatial latent, and decode the latent into class logits.

    Args:
        num_classes: number of mask channels, background included.
        latent_channels: number of channels in the latent volume.
        channels: feature channels of each encoder level. The latent is smaller than
            the mask by ``2 ** (len(channels) - 1)`` in each spatial axis.
        num_res_blocks: residual blocks in each level.
        norm_num_groups: groups for the group normalization layers.
    """

    def __init__(
        self,
        num_classes: int,
        latent_channels: int = 4,
        channels: Sequence[int] = (32, 64, 128),
        num_res_blocks: int = 2,
        norm_num_groups: int = 32,
    ) -> None:
        super().__init__()

        self.num_classes = num_classes
        self.latent_channels = latent_channels
        self.downsample_factor = 2 ** (len(channels) - 1)

        # No attention in the 3D autoencoder: self-attention over a full volume is
        # too large for memory, and the masks have simple structure.
        no_attention = [False] * len(channels)

        self.network = AutoencoderKL(
            spatial_dims=3,
            in_channels=num_classes,
            out_channels=num_classes,
            channels=channels,
            latent_channels=latent_channels,
            num_res_blocks=num_res_blocks,
            attention_levels=no_attention,
            norm_num_groups=norm_num_groups,
            with_encoder_nonlocal_attn=False,
            with_decoder_nonlocal_attn=False,
        )

    def _check_spatial_shape(self, one_hot_mask: torch.Tensor) -> None:
        spatial_shape = tuple(one_hot_mask.shape[2:])

        if any(size % self.downsample_factor != 0 for size in spatial_shape):
            raise ValueError(
                f"Each spatial size must be a multiple of {self.downsample_factor}, "
                f"got {spatial_shape}."
            )

    def encode(self, one_hot_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the posterior ``(latent_mean, latent_std)`` of a one-hot mask."""
        self._check_spatial_shape(one_hot_mask)

        return self.network.encode(one_hot_mask)

    def sample_latent(self, one_hot_mask: torch.Tensor) -> torch.Tensor:
        """Sample one latent from the posterior. This is the input of the diffusion model."""
        latent_mean, latent_std = self.encode(one_hot_mask)

        return self.network.sampling(latent_mean, latent_std)

    def decode(self, mask_latent: torch.Tensor) -> torch.Tensor:
        """Decode a latent into per-class logits [batch, num_classes, x, y, z]."""
        return self.network.decode(mask_latent)

    def forward(
        self, one_hot_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Reconstruct a mask.

        Return ``(logits, latent_mean, latent_std)`` for the reconstruction and KL losses.
        """
        latent_mean, latent_std = self.encode(one_hot_mask)

        sampled_latent = self.network.sampling(latent_mean, latent_std)
        reconstruction_logits = self.decode(sampled_latent)

        return reconstruction_logits, latent_mean, latent_std
