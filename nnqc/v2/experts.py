"""Experts that turn side information into context tokens for the 3D diffusion model.

Each expert reads the inputs it needs from a dictionary and returns tokens of
shape [batch, tokens, context_dim]. ``TeamOfExperts`` concatenates the tokens of
all enabled experts. To run an ablation, add or remove an expert.

Experts:

- ``MaisiAnatomyExpert``: a frozen NVIDIA MAISI **image** encoder, then a
  per-channel pool to a small grid, flattened into one token. It replaces the
  UniMedCLIP scan expert of nnQC v1.
- ``OrganNameExpert``: a trainable projection of precomputed organ-name text
  embeddings (Qwen3-Embedding-0.6B, see ``nnqc.v2.text_embeddings``). It replaces
  the slice-ratio expert of nnQC v1, which has no meaning in 3D.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

# Architecture of the MAISI image autoencoder ("autoencoder_def" in the MAISI
# tutorial config). The weights are "models/autoencoder_v1.pt" in the Hugging
# Face repo "nvidia/NV-Generate-CT". They have their own NVIDIA license.
MAISI_IMAGE_LATENT_CHANNELS = 4
MAISI_IMAGE_DOWNSAMPLE_FACTOR = 4


class Expert(nn.Module):
    """Turn selected batch inputs into tokens [batch, tokens, context_dim]."""

    def forward(self, inputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        raise NotImplementedError("Implement the expert.")


class TokenProjection(nn.Module):
    """Small MLP that maps features to the context dimension: Linear, GELU, Linear."""

    def __init__(self, input_dim: int, context_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()

        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, context_dim),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.layers(features)


# ---------------------------------------------------------------------------
# Scan expert: frozen MAISI image encoder
# ---------------------------------------------------------------------------


def build_maisi_image_encoder(
    checkpoint_path: str | Path | None = None,
    num_splits: int = 4,
) -> nn.Module:
    """Build the MAISI image autoencoder and, if a checkpoint is given, load its weights.

    ``norm_float16`` is off, so the model runs in float32 on CPU, MPS and CUDA.
    The MAISI bundle turns it on together with CUDA autocast to save memory.

    The MAISI convolutions split the volume into ``num_splits`` chunks along the
    first spatial axis to save memory. This does not change the weights. Each
    chunk must stay larger than the kernel at the deepest level, thus use
    ``num_splits=1`` for small volumes (less than about 64 voxels on that axis).
    """
    from monai.apps.generation.maisi.networks.autoencoderkl_maisi import AutoencoderKlMaisi

    image_autoencoder = AutoencoderKlMaisi(
        spatial_dims=3,
        in_channels=1,
        out_channels=1,
        latent_channels=MAISI_IMAGE_LATENT_CHANNELS,
        num_channels=[64, 128, 256],
        num_res_blocks=[2, 2, 2],
        norm_num_groups=32,
        norm_eps=1e-6,
        attention_levels=[False, False, False],
        with_encoder_nonlocal_attn=False,
        with_decoder_nonlocal_attn=False,
        use_checkpointing=False,
        use_convtranspose=False,
        norm_float16=False,
        num_splits=num_splits,
        dim_split=1,
        save_mem=torch.cuda.is_available(),
    )

    if checkpoint_path is not None:
        state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        image_autoencoder.load_state_dict(state_dict, strict=True)

    return image_autoencoder


class MaisiAnatomyExpert(Expert):
    """Encode the scan with a frozen MAISI image encoder and pool the latent into one token.

    The expert reads one of two inputs:

    - ``inputs["scan_latent"]``: a MAISI latent that was computed before training,
      [batch, 4, x/4, y/4, z/4]. This is the fast path for training.
    - ``inputs["scan"]``: the preprocessed scan [batch, 1, x, y, z]. The expert
      then encodes it with ``image_encoder``. For CT, MAISI clips the intensities
      to [-1000, 1000] HU and scales them to [0, 1].

    Each latent channel is average-pooled to a grid of ``pooled_grid_size ** 3``
    cells, then all values are flattened into one token. The token size is
    ``4 * pooled_grid_size ** 3`` (``token_dim``):

    - ``pooled_grid_size=1``: global average, token size 4;
    - ``pooled_grid_size=4``: token size 256. For a 256**3 scan, the latent is
      [4, 64, 64, 64] and each cell averages 16**3 latent voxels.

    The position of a value in the token tells its channel and its cell, thus no
    position embedding is necessary. The expert has no trainable parameters. The
    cross-attention layers of the diffusion UNet learn their own projection of
    the context (``to_k`` and ``to_v``), thus set ``context_dim=expert.token_dim``
    in ``MaskLDM3D``.

    Args:
        image_encoder: a MAISI image autoencoder (see ``build_maisi_image_encoder``).
            It is frozen here. Give ``None`` to use only precomputed latents.
        pooled_grid_size: number of cells in each spatial axis.
    """

    scan_key = "scan"
    scan_latent_key = "scan_latent"

    def __init__(self, image_encoder: nn.Module | None = None, pooled_grid_size: int = 4) -> None:
        super().__init__()

        self.image_encoder = image_encoder
        self.pooled_grid_size = pooled_grid_size
        self.token_dim = MAISI_IMAGE_LATENT_CHANNELS * pooled_grid_size**3

        if self.image_encoder is not None:
            self.image_encoder.requires_grad_(False)
            self.image_encoder.eval()

    def train(self, mode: bool = True) -> MaisiAnatomyExpert:
        """Keep the frozen encoder in evaluation mode, also when the parent model trains."""
        super().train(mode)

        if self.image_encoder is not None:
            self.image_encoder.eval()

        return self

    @torch.no_grad()
    def encode_scan(self, scan: torch.Tensor) -> torch.Tensor:
        """Return the deterministic MAISI latent (the posterior mean) of a scan."""
        if self.image_encoder is None:
            raise ValueError("This expert has no image encoder. Give 'scan_latent' in the inputs.")

        latent_mean, _latent_std = self.image_encoder.encode(scan)

        return latent_mean

    def _get_scan_latent(self, inputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        if self.scan_latent_key in inputs:
            return inputs[self.scan_latent_key]

        if self.scan_key in inputs:
            return self.encode_scan(inputs[self.scan_key])

        raise KeyError(f"Give '{self.scan_latent_key}' or '{self.scan_key}' in the inputs.")

    def forward(self, inputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        scan_latent = self._get_scan_latent(inputs).float()

        # [batch, channels, x, y, z] -> [batch, channels, grid, grid, grid]
        grid_shape = (self.pooled_grid_size,) * 3
        pooled_latent = F.adaptive_avg_pool3d(scan_latent, grid_shape)

        # [batch, channels, grid, grid, grid] -> [batch, channels * grid**3]
        flat_features = pooled_latent.flatten(start_dim=1)

        # [batch, token_dim] -> [batch, 1 token, token_dim]
        return flat_features.unsqueeze(1)


# ---------------------------------------------------------------------------
# Organ-name expert: precomputed Qwen3 text embeddings
# ---------------------------------------------------------------------------


class OrganNameExpert(Expert):
    """Project precomputed organ-name text embeddings to tokens.

    The expert reads ``inputs["organ_embedding"]``:

    - [batch, text_dim]: one organ for each sample, gives 1 token;
    - [batch, organs, text_dim]: one token for each organ (for example one for
      each foreground class of a multi-class task).

    Compute the embeddings once with ``nnqc.v2.text_embeddings.embed_organ_names``,
    so that the 0.6B text model does not run during training.

    Args:
        context_dim: size of each output token.
        text_dim: size of the text embeddings (1024 for Qwen3-Embedding-0.6B).
        hidden_dim: hidden size of the token projection.
    """

    organ_embedding_key = "organ_embedding"

    def __init__(self, context_dim: int, text_dim: int = 1024, hidden_dim: int = 256) -> None:
        super().__init__()

        self.token_projection = TokenProjection(text_dim, context_dim, hidden_dim)

    def forward(self, inputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        organ_embedding = inputs[self.organ_embedding_key].float()

        if organ_embedding.ndim == 2:
            organ_embedding = organ_embedding.unsqueeze(1)

        return self.token_projection(organ_embedding)


class TextImageFusionExpert(Expert):
    """Fuse the organ-name text embeddings with the MAISI scan latent by cross-attention (XA).

    Each organ-name embedding is a query. The keys and values are scan tokens: the MAISI latent
    pooled to a ``pooled_grid_size ** 3`` grid, one token for each grid position (its latent
    channels, projected, plus a learned position). Thus each organ token gathers the parts of
    the scan that match its name. With many scan tokens, the attention weights depend on both
    the text and the scan (with one token of each, cross-attention cannot fuse them).

    The expert reads ``inputs["scan_latent"]`` [batch, 4, x, y, z] and
    ``inputs["organ_embedding"]`` [batch, organs, text_dim], and returns one fused token for each
    organ: [batch, organs, context_dim].

    Args:
        context_dim: size of each output token.
        text_dim: size of the text embeddings (1024 for Qwen3-Embedding-0.6B).
        latent_channels: channels of the MAISI latent.
        pooled_grid_size: the scan latent is pooled to this grid size along each axis.
        num_heads: attention heads. ``context_dim`` must be divisible by it.
    """

    scan_latent_key = "scan_latent"
    organ_embedding_key = "organ_embedding"

    def __init__(
        self,
        context_dim: int,
        text_dim: int = 1024,
        latent_channels: int = 4,
        pooled_grid_size: int = 4,
        num_heads: int = 8,
    ) -> None:
        super().__init__()

        self.pooled_grid_size = pooled_grid_size
        num_scan_tokens = pooled_grid_size**3

        self.text_projection = nn.Linear(text_dim, context_dim)
        self.scan_projection = nn.Linear(latent_channels, context_dim)
        self.scan_position = nn.Parameter(torch.randn(1, num_scan_tokens, context_dim) * 0.02)

        self.cross_attention = nn.MultiheadAttention(context_dim, num_heads, batch_first=True)
        self.output_norm = nn.LayerNorm(context_dim)

    def forward(self, inputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        scan_latent = inputs[self.scan_latent_key].float()
        organ_embedding = inputs[self.organ_embedding_key].float()

        if organ_embedding.ndim == 2:
            organ_embedding = organ_embedding.unsqueeze(1)

        # Scan tokens: [batch, grid positions, context_dim]
        pooled_latent = F.adaptive_avg_pool3d(scan_latent, self.pooled_grid_size)
        scan_tokens = pooled_latent.flatten(2).transpose(1, 2)
        scan_tokens = self.scan_projection(scan_tokens) + self.scan_position

        # Organ tokens attend to the scan tokens.
        organ_tokens = self.text_projection(organ_embedding)
        attended_scan, _attention_weights = self.cross_attention(
            query=organ_tokens, key=scan_tokens, value=scan_tokens, need_weights=False
        )

        return self.output_norm(organ_tokens + attended_scan)


# ---------------------------------------------------------------------------
# Team of experts
# ---------------------------------------------------------------------------


class TeamOfExperts(nn.Module):
    """Concatenate tokens from named experts in the supplied insertion order.

    Each expert reads the inputs it needs and emits one or more tokens with the
    same batch size and context dimension. Add an expert to enable it.
    """

    def __init__(self, experts: Mapping[str, Expert]) -> None:
        super().__init__()

        if not experts:
            raise ValueError("Provide at least one expert.")

        self.experts = nn.ModuleDict(experts)

    def forward(self, inputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        expert_tokens: list[torch.Tensor] = []

        for expert_name, expert_module in self.experts.items():
            projected_tokens = expert_module(inputs)

            if projected_tokens.ndim != 3:
                raise ValueError(
                    f"Expert {expert_name!r} must return [batch, tokens, context_dim]."
                )

            expert_tokens.append(projected_tokens)

        token_dims = {tokens.shape[-1] for tokens in expert_tokens}
        if len(token_dims) > 1:
            dims_by_expert = {
                expert_name: tokens.shape[-1]
                for expert_name, tokens in zip(self.experts, expert_tokens)
            }
            raise ValueError(
                f"All experts must return tokens of the same size, got {dims_by_expert}."
            )

        return torch.cat(expert_tokens, dim=1)
