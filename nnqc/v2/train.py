"""Train nnQC v2 (3D) on one task, in 3 stages:

1. ``autoencoder``: the mask VAE-GAN.
2. ``reconstruction``: the LDM with the real mask as the candidate. It stops when the generated
   Dice reaches ``--reconstruction-target-dice`` (0.90), or after ``--reconstruction-epochs``.
3. ``diffusion``: the LDM, from the reconstruction weights, with corrupted candidates.

Two processes for the LDM (``--process``):

- ``diffusion``: DDPM training, DDIM sampling from Gaussian noise.
- ``bridge``: deterministic, no noise. The candidate latent is the start point, and the model
  learns the velocity ``z_real - z_candidate`` on the straight path
  ``z_t = (1 - t) * z_candidate + t * z_real`` (cold diffusion, InDI, rectified flow between two
  data points). Sampling follows the predicted velocity from the candidate latent with a few
  Euler steps. The ``reconstruction`` stage is skipped: with a clean candidate the path has
  length 0 and the target is 0.

Usage (one task, all stages)::

    python -m nnqc.v2.train --task spleen --output-dir runs_v2/spleen \\
        --maisi-checkpoint /path/to/maisi_ct_generative/models/autoencoder.pt \\
        --autoencoder-epochs 500 --reconstruction-epochs 5000 --diffusion-epochs 5000

The run continues from ``<output-dir>/<stage>/last.pt``. A finished stage is
skipped. Thus the same command can run again in each job of a Slurm chain.
On SIGUSR1 or SIGTERM (Slurm, before the time limit), the trainer saves a
checkpoint and stops.

TensorBoard logs go to ``<output-dir>/tensorboard/<stage>``:

- SCALARS: training losses, validation Dice and HD95 (in voxels of the
  resized patch) of the reconstructed masks, for each class and their mean.
  The diffusion stage also logs the QC error: |Dice(candidate, generated) - Dice(candidate, real)|.
- IMAGES: slice panels, static 3D renders, and the QC scatter plot.
- MESH: interactive 3D surfaces, real | (candidate |) generated.
"""

from __future__ import annotations

import argparse
import inspect
import math
import signal
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from monai.data import DataLoader
from monai.inferers import LatentDiffusionInferer
from monai.losses import DiceCELoss, PatchAdversarialLoss
from monai.metrics import compute_dice, compute_hausdorff_distance
from monai.networks.nets import PatchDiscriminator
from monai.networks.schedulers import DDIMScheduler, DDPMScheduler
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from nnqc.v2.autoencoder import MaskAutoencoder3D, labels_to_one_hot
from nnqc.v2.corruptions import corrupt_batch, corrupt_labels
from nnqc.v2.data import (
    TASKS,
    DataSource,
    build_datasets,
    build_loaders,
    organ_names_of_source,
)
from nnqc.v2.experts import (
    MaisiAnatomyExpert,
    TeamOfExperts,
    TextImageFusionExpert,
    build_maisi_image_encoder,
)
from nnqc.v2.ldm import MaskLDM3D, resize_candidate_to_latent
from nnqc.v2.text_embeddings import load_organ_embeddings
from nnqc.v2.visualize import render_surfaces, side_by_side_mesh, slice_panel

# The hybrid conditioning (candidate as concatenated channels, expert tokens as cross-attention
# context, in the same call) needs the MONAI branch with ``concat_condition``.
if "concat_condition" not in inspect.signature(LatentDiffusionInferer.__call__).parameters:
    raise ImportError(
        "nnqc.v2 needs the MONAI branch with hybrid conditioning (LatentDiffusionInferer with"
        " concat_condition). Put that MONAI checkout first on PYTHONPATH."
    )


@dataclass
class TrainingConfig:
    task: str
    output_dir: Path
    maisi_checkpoint: str | None
    data_root: str | None = None

    autoencoder_epochs: int = 500
    reconstruction_epochs: int = 5000
    reconstruction_target_dice: float = 0.90
    diffusion_epochs: int = 5000
    seed: int = 0

    # Stage 1: mask VAE-GAN
    autoencoder_batch_size: int = 4
    autoencoder_lr: float = 1e-4
    kl_weight: float = 1e-6
    adversarial_weight: float = 0.01
    adversarial_warmup_epochs: int = 50

    # Stage 2: latent diffusion
    diffusion_batch_size: int = 4
    diffusion_lr: float = 1e-4
    ema_decay: float = 0.999
    num_train_timesteps: int = 1000
    num_sampling_steps: int = 5
    process: str = "diffusion"  # or "bridge" (deterministic, from the candidate latent)
    pooled_grid_size: int = 4
    clean_candidate_probability: float = 0.1

    # Context of the LDM cross-attention. "image": the MAISI scan token only.
    # "image+text": also one token for each organ name, fused with the scan by cross-attention.
    conditioning: str = "image"
    organ_embeddings_path: str | None = None

    # Logging and checkpoints
    validation_interval: int = 50
    visualization_interval: int = 250
    checkpoint_interval: int = 10
    num_visualized_cases: int = 2

    # Debugging
    patch_size: tuple[int, int, int] | None = None
    max_cases: int | None = None
    num_workers: int = 0
    stages: list[str] = field(
        default_factory=lambda: ["autoencoder", "reconstruction", "diffusion"]
    )


# ---------------------------------------------------------------------------
# Stop on Slurm signals
# ---------------------------------------------------------------------------


class StopRequest:
    """Set to True when Slurm asks the job to stop (SIGUSR1 before the time limit, or SIGTERM)."""

    requested = False

    @classmethod
    def install(cls) -> None:
        def handle_signal(signal_number, _frame):
            cls.requested = True
            tqdm.write(f"[nnqc.v2] signal {signal_number}: save a checkpoint and stop.")

        signal.signal(signal.SIGUSR1, handle_signal)
        signal.signal(signal.SIGTERM, handle_signal)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def stage_is_finished(output_dir: Path, stage_name: str, epochs: int) -> bool:
    """A stage is finished when its last checkpoint reached ``epochs`` or its target Dice.

    A larger ``epochs`` extends a stage that stopped at ``epochs``.
    """
    last_path = output_dir / stage_name / "last.pt"

    if not last_path.is_file():
        return False

    checkpoint = torch.load(last_path, map_location="cpu", weights_only=False)

    return checkpoint.get("target_reached", False) or checkpoint["epoch"] >= epochs


def save_checkpoint(state: dict, path: Path) -> None:
    """Write to a temporary file, then rename, so a killed job never leaves a broken file."""
    temporary_path = path.with_suffix(".tmp")
    torch.save(state, temporary_path)
    temporary_path.replace(path)


def autocast_context(device: torch.device):
    """bfloat16 autocast on CUDA, nothing on CPU or MPS."""
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda")


def progress_bar(iterable, **kwargs):
    """tqdm that writes less often when the output is a log file (Slurm), not a terminal."""
    is_terminal = sys.stdout.isatty()
    return tqdm(
        iterable,
        mininterval=1 if is_terminal else 60,
        dynamic_ncols=True,
        file=sys.stdout,
        **kwargs,
    )


def kl_divergence(latent_mean: torch.Tensor, latent_std: torch.Tensor) -> torch.Tensor:
    latent_variance = latent_std.pow(2)
    kl_per_sample = 0.5 * torch.sum(
        latent_mean.pow(2) + latent_variance - torch.log(latent_variance) - 1.0, dim=[1, 2, 3, 4]
    )
    return kl_per_sample.mean()


def mask_metrics(
    predicted_labels: torch.Tensor, reference_labels: torch.Tensor, num_classes: int
) -> tuple[np.ndarray, np.ndarray]:
    """Dice and HD95 (voxels) for each foreground class. Inputs are label maps [batch, 1, x, y, z].

    Return two arrays [batch, num_classes - 1]. A class that is empty in the
    reference gives NaN. HD95 is NaN when one of the two masks is empty.
    """
    predicted_one_hot = labels_to_one_hot(predicted_labels, num_classes)
    reference_one_hot = labels_to_one_hot(reference_labels, num_classes)

    dice = compute_dice(predicted_one_hot, reference_one_hot, include_background=False)
    hd95 = compute_hausdorff_distance(
        predicted_one_hot, reference_one_hot, include_background=False, percentile=95
    )

    dice_values = dice.float().cpu().numpy()
    hd95_values = hd95.float().cpu().numpy()
    hd95_values[~np.isfinite(hd95_values)] = np.nan

    return dice_values, hd95_values


def log_class_metrics(
    writer: SummaryWriter, prefix: str, values: np.ndarray, class_names: tuple[str, ...], epoch: int
) -> float:
    """Log the mean over cases for each class, and the mean over classes. Return that mean."""
    class_means = np.nanmean(values, axis=0)

    for class_name, class_mean in zip(class_names, class_means):
        writer.add_scalar(f"{prefix}/{class_name.replace(' ', '_')}", class_mean, epoch)

    overall_mean = float(np.nanmean(class_means))
    writer.add_scalar(f"{prefix}/mean", overall_mean, epoch)

    return overall_mean


def log_volumes(
    writer: SummaryWriter,
    tag: str,
    scan: torch.Tensor,
    label_volumes: list[torch.Tensor],
    titles: list[str],
    epoch: int,
) -> None:
    """Slice panel, static 3D render and interactive mesh of one validation case."""
    writer.add_figure(f"{tag}/slices", slice_panel(scan, label_volumes, titles), epoch)
    writer.add_figure(f"{tag}/render_3d", render_surfaces(label_volumes, titles), epoch)

    mesh = side_by_side_mesh(label_volumes)
    if mesh is not None:
        vertices, colors, faces = mesh
        writer.add_mesh(
            f"{tag}/mesh_{'_vs_'.join(titles)}",
            vertices,
            colors=colors,
            faces=faces,
            global_step=epoch,
        )

    plt.close("all")


# ---------------------------------------------------------------------------
# Stage 1: mask VAE-GAN
# ---------------------------------------------------------------------------


def build_autoencoder(num_classes: int) -> MaskAutoencoder3D:
    return MaskAutoencoder3D(num_classes=num_classes, latent_channels=4, channels=(32, 64, 128))


@torch.no_grad()
def validate_autoencoder(
    autoencoder: MaskAutoencoder3D,
    validation_loader,
    config: TrainingConfig,
    writer: SummaryWriter,
    epoch: int,
    device: torch.device,
) -> float:
    task = TASKS[config.task]
    autoencoder.eval()

    all_dice, all_hd95 = [], []

    for case_index, batch in enumerate(validation_loader):
        labels = batch["label"].as_tensor().to(device)
        one_hot_mask = labels_to_one_hot(labels, task.num_classes)

        # Deterministic reconstruction: decode the posterior mean.
        with autocast_context(device):
            latent_mean, _latent_std = autoencoder.encode(one_hot_mask)
            reconstruction_logits = autoencoder.decode(latent_mean)

        reconstructed_labels = reconstruction_logits.float().argmax(dim=1, keepdim=True)

        dice, hd95 = mask_metrics(reconstructed_labels, labels, task.num_classes)
        all_dice.append(dice)
        all_hd95.append(hd95)

        should_visualize = (
            epoch % config.visualization_interval == 0 or epoch == config.autoencoder_epochs
        )
        if should_visualize and case_index < config.num_visualized_cases:
            log_volumes(
                writer,
                f"val_case_{case_index}_{batch['name'][0]}",
                batch["image"][0, 0],
                [labels[0, 0], reconstructed_labels[0, 0]],
                ["real", "reconstructed"],
                epoch,
            )

    mean_dice = log_class_metrics(
        writer, "val/dice", np.concatenate(all_dice), task.organ_names, epoch
    )
    mean_hd95 = log_class_metrics(
        writer, "val/hd95_voxels", np.concatenate(all_hd95), task.organ_names, epoch
    )

    tqdm.write(
        f"[autoencoder] epoch {epoch:5d} | val Dice {mean_dice:.4f} | val HD95 {mean_hd95:.2f} voxels"
    )

    autoencoder.train()
    return mean_dice


def train_autoencoder(config: TrainingConfig, loaders, device: torch.device) -> None:
    task = TASKS[config.task]
    training_loader, validation_loader = loaders

    stage_dir = config.output_dir / "autoencoder"
    stage_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(config.output_dir / "tensorboard" / "autoencoder")

    # Models, losses and optimizers
    autoencoder = build_autoencoder(task.num_classes).to(device)
    # Each discriminator layer halves the volume. A thin patch (ACDC: 16 slices) needs fewer layers,
    # or the last 4x4x4 kernel is larger than the feature map.
    patch_size = config.patch_size or task.patch_size
    num_discriminator_layers = max(1, min(3, int(math.log2(min(patch_size))) - 2))

    discriminator = PatchDiscriminator(
        spatial_dims=3,
        num_layers_d=num_discriminator_layers,
        channels=32,
        in_channels=task.num_classes,
        out_channels=1,
        norm="INSTANCE",
    ).to(device)

    reconstruction_loss_function = DiceCELoss(to_onehot_y=True, softmax=True)
    adversarial_loss_function = PatchAdversarialLoss(criterion="least_squares")

    generator_optimizer = torch.optim.Adam(autoencoder.parameters(), lr=config.autoencoder_lr)
    discriminator_optimizer = torch.optim.Adam(discriminator.parameters(), lr=config.autoencoder_lr)

    # Resume
    start_epoch, best_dice = 0, -1.0
    last_path = stage_dir / "last.pt"

    if last_path.is_file():
        checkpoint = torch.load(last_path, map_location=device, weights_only=False)

        if checkpoint["epoch"] >= config.autoencoder_epochs:
            tqdm.write(f"[autoencoder] already finished ({checkpoint['epoch']} epochs), skip.")
            writer.close()
            return

        autoencoder.load_state_dict(checkpoint["autoencoder"])
        discriminator.load_state_dict(checkpoint["discriminator"])
        generator_optimizer.load_state_dict(checkpoint["generator_optimizer"])
        discriminator_optimizer.load_state_dict(checkpoint["discriminator_optimizer"])
        start_epoch, best_dice = checkpoint["epoch"], checkpoint["best_dice"]
        tqdm.write(
            f"[autoencoder] resume from epoch {start_epoch} (best val Dice {best_dice:.4f})."
        )

    def checkpoint_state(completed_epochs: int, finished: bool) -> dict:
        return {
            "epoch": completed_epochs,
            "finished": finished,
            "best_dice": best_dice,
            "config": asdict(config),
            "autoencoder": autoencoder.state_dict(),
            "discriminator": discriminator.state_dict(),
            "generator_optimizer": generator_optimizer.state_dict(),
            "discriminator_optimizer": discriminator_optimizer.state_dict(),
        }

    # Training loop
    autoencoder.train()
    discriminator.train()
    epoch_bar = progress_bar(
        range(start_epoch + 1, config.autoencoder_epochs + 1),
        desc=f"{config.task} autoencoder",
        unit="epoch",
    )

    for epoch in epoch_bar:
        epoch_start_time = time.time()
        use_adversarial = epoch > config.adversarial_warmup_epochs
        running_losses = {
            "reconstruction": 0.0,
            "kl": 0.0,
            "generator_adversarial": 0.0,
            "discriminator": 0.0,
        }

        for batch in training_loader:
            labels = batch["label"].as_tensor().to(device)
            one_hot_mask = labels_to_one_hot(labels, task.num_classes)

            # Generator (autoencoder) step
            generator_optimizer.zero_grad(set_to_none=True)

            with autocast_context(device):
                reconstruction_logits, latent_mean, latent_std = autoencoder(one_hot_mask)

            reconstruction_logits = reconstruction_logits.float()
            reconstruction_probabilities = torch.softmax(reconstruction_logits, dim=1)

            reconstruction_loss = reconstruction_loss_function(reconstruction_logits, labels)
            kl_loss = kl_divergence(latent_mean.float(), latent_std.float())
            generator_loss = reconstruction_loss + config.kl_weight * kl_loss

            if use_adversarial:
                with autocast_context(device):
                    fake_logits = discriminator(reconstruction_probabilities)[-1]
                generator_adversarial_loss = adversarial_loss_function(
                    fake_logits.float(), target_is_real=True, for_discriminator=False
                )
                generator_loss = (
                    generator_loss + config.adversarial_weight * generator_adversarial_loss
                )
                running_losses["generator_adversarial"] += generator_adversarial_loss.item()

            generator_loss.backward()
            generator_optimizer.step()

            # Discriminator step: real one-hot masks against softmax reconstructions
            if use_adversarial:
                discriminator_optimizer.zero_grad(set_to_none=True)

                with autocast_context(device):
                    fake_logits = discriminator(reconstruction_probabilities.detach())[-1]
                    real_logits = discriminator(one_hot_mask)[-1]

                discriminator_loss = 0.5 * (
                    adversarial_loss_function(
                        fake_logits.float(), target_is_real=False, for_discriminator=True
                    )
                    + adversarial_loss_function(
                        real_logits.float(), target_is_real=True, for_discriminator=True
                    )
                )
                (config.adversarial_weight * discriminator_loss).backward()
                discriminator_optimizer.step()
                running_losses["discriminator"] += discriminator_loss.item()

            running_losses["reconstruction"] += reconstruction_loss.item()
            running_losses["kl"] += kl_loss.item()

        # Epoch logging
        num_steps = max(1, len(training_loader))
        for loss_name, loss_sum in running_losses.items():
            writer.add_scalar(f"train/{loss_name}_loss", loss_sum / num_steps, epoch)
        writer.add_scalar("train/epoch_seconds", time.time() - epoch_start_time, epoch)

        # Validation
        if epoch % config.validation_interval == 0 or epoch == config.autoencoder_epochs:
            mean_dice = validate_autoencoder(
                autoencoder, validation_loader, config, writer, epoch, device
            )

            if mean_dice > best_dice:
                best_dice = mean_dice
                save_checkpoint(
                    {
                        "epoch": epoch,
                        "best_dice": best_dice,
                        "autoencoder": autoencoder.state_dict(),
                    },
                    stage_dir / "best.pt",
                )

        epoch_bar.set_postfix(
            recon=f"{running_losses['reconstruction'] / num_steps:.4f}",
            kl=f"{running_losses['kl'] / num_steps:.1f}",
            best_dice=f"{best_dice:.4f}",
        )

        # Checkpoint
        is_finished = epoch == config.autoencoder_epochs
        if is_finished or epoch % config.checkpoint_interval == 0 or StopRequest.requested:
            save_checkpoint(checkpoint_state(epoch, is_finished), last_path)
            writer.flush()

        if StopRequest.requested:
            break

    writer.close()


# ---------------------------------------------------------------------------
# Stage 2: latent diffusion
# ---------------------------------------------------------------------------


def build_noise_schedulers(config: TrainingConfig) -> tuple[DDPMScheduler, DDIMScheduler]:
    schedule = {
        "num_train_timesteps": config.num_train_timesteps,
        "schedule": "scaled_linear_beta",
        "beta_start": 0.0015,
        "beta_end": 0.0195,
    }
    training_scheduler = DDPMScheduler(**schedule)
    sampling_scheduler = DDIMScheduler(**schedule, clip_sample=False)
    sampling_scheduler.set_timesteps(config.num_sampling_steps)

    return training_scheduler, sampling_scheduler


@torch.no_grad()
def cache_scan_latents(
    config: TrainingConfig, loaders, device: torch.device
) -> dict[str, torch.Tensor]:
    """Encode each scan once with the frozen MAISI image encoder. Return {case name: latent} on the CPU."""
    if config.maisi_checkpoint is None:
        tqdm.write("[diffusion] WARNING: no MAISI checkpoint, the scan encoder has random weights.")

    patch_x = (config.patch_size or TASKS[config.task].patch_size)[0]
    image_encoder = (
        build_maisi_image_encoder(config.maisi_checkpoint, num_splits=4 if patch_x >= 64 else 1)
        .to(device)
        .eval()
    )

    scan_latents = {}

    for loader in loaders:
        # A new loader over the whole dataset: the training loader drops its last incomplete batch.
        all_cases_loader = DataLoader(loader.dataset, batch_size=1, shuffle=False, num_workers=0)

        for batch in progress_bar(
            all_cases_loader, desc="MAISI scan latents", unit="case", leave=False
        ):
            scans = batch["image"].as_tensor().to(device)
            latent_means, _latent_stds = image_encoder.encode(scans)

            for case_name, latent_mean in zip(batch["name"], latent_means):
                scan_latents[case_name] = latent_mean.float().cpu()

    del image_encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return scan_latents


def batch_scan_latents(
    scan_latents: dict[str, torch.Tensor], case_names, device: torch.device
) -> torch.Tensor:
    return torch.stack([scan_latents[case_name] for case_name in case_names]).to(device)


@torch.no_grad()
def compute_scale_factor(
    autoencoder: MaskAutoencoder3D, training_loader, num_classes: int, device: torch.device
) -> float:
    """1 / std of the mask latents, so the diffusion model sees latents with unit variance."""
    latent_samples = []

    for batch_index, batch in enumerate(training_loader):
        one_hot_mask = labels_to_one_hot(batch["label"].as_tensor().to(device), num_classes)
        latent_samples.append(autoencoder.sample_latent(one_hot_mask).float().flatten())

        if batch_index == 7:
            break

    return float(1.0 / torch.cat(latent_samples).std())


def build_team(config: TrainingConfig) -> TeamOfExperts:
    """The experts that make the cross-attention context of the LDM."""
    scan_expert = MaisiAnatomyExpert(pooled_grid_size=config.pooled_grid_size)
    experts = {"scan": scan_expert}

    if config.conditioning == "image+text":
        experts["text_image_fusion"] = TextImageFusionExpert(
            context_dim=scan_expert.token_dim, pooled_grid_size=config.pooled_grid_size
        )

    return TeamOfExperts(experts)


def context_dim_of(config: TrainingConfig) -> int:
    return MaisiAnatomyExpert(pooled_grid_size=config.pooled_grid_size).token_dim


def organ_embeddings_of(
    config: TrainingConfig, extra_sources: Sequence[DataSource] = ()
) -> dict[str, torch.Tensor] | None:
    """The Qwen3 embeddings of the organs of each source, if the context uses text.

    Return {source folder: [tokens, 1024]}. A source has the organs of its label map (for example
    spleen, liver and pancreas for AMOS in multi_organ). All the sources get the same number of
    tokens: the largest number of organs of a training source. A source with fewer organs repeats
    its last organ name. ``extra_sources`` are test sets.
    """
    if config.conditioning != "image+text":
        return None

    task = TASKS[config.task]
    organ_names_of_folder = {
        source.folder: organ_names_of_source(config.task, source)
        for source in [*task.sources, *extra_sources]
    }
    num_tokens = max(len(organ_names_of_source(config.task, source)) for source in task.sources)

    embeddings_of_folder = {}

    for folder, organ_names in organ_names_of_folder.items():
        if len(organ_names) > num_tokens:
            raise ValueError(f"{folder} has {len(organ_names)} organs, the model {num_tokens}.")

        padding = [organ_names[-1]] * (num_tokens - len(organ_names))
        embeddings_of_folder[folder] = load_organ_embeddings(
            [*organ_names, *padding], config.organ_embeddings_path
        )

    return embeddings_of_folder


def expert_inputs(
    scan_latents: dict[str, torch.Tensor],
    batch: dict,
    organ_embeddings: dict[str, torch.Tensor] | None,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """The inputs of the experts for one batch: the scan latents, and the organ-name embeddings
    of the source of each case."""
    scan_latent = batch_scan_latents(scan_latents, batch["name"], device)
    inputs = {"scan_latent": scan_latent}

    if organ_embeddings is not None:
        case_embeddings = [organ_embeddings[folder] for folder in batch["source"]]
        inputs["organ_embedding"] = torch.stack(case_embeddings).to(device)

    return inputs


@torch.no_grad()
def sample_masks(
    ldm,
    autoencoder: MaskAutoencoder3D,
    sampling_scheduler: DDIMScheduler,
    candidate_one_hot: torch.Tensor,
    context_tokens: torch.Tensor,
    latent_shape: tuple[int, ...],
    scale_factor: float,
    noise_generator: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    """DDIM sampling of the corrected mask, from pure noise. Return label maps [batch, 1, x, y, z].

    The MONAI inferer gives the candidate as concatenated channels and the expert tokens as
    cross-attention context, in the same call (hybrid conditioning).
    """
    inferer = LatentDiffusionInferer(sampling_scheduler, scale_factor=scale_factor)

    start_noise = torch.randn(latent_shape, generator=noise_generator, device=device)
    candidate_at_latent_size = resize_candidate_to_latent(candidate_one_hot, latent_shape[2:])

    with autocast_context(device):
        logits = inferer.sample(
            input_noise=start_noise,
            autoencoder_model=autoencoder.network,
            diffusion_model=ldm.unet,
            scheduler=sampling_scheduler,
            conditioning=context_tokens,
            mode="crossattn",
            verbose=False,
            concat_conditioning=candidate_at_latent_size,
        )

    return logits.float().argmax(dim=1, keepdim=True)


def encode_scaled_latent(
    autoencoder: MaskAutoencoder3D, one_hot_mask: torch.Tensor, scale_factor: float
) -> torch.Tensor:
    """The latent mean of a mask, times the scale factor (no sampling: the bridge is deterministic)."""
    latent_mean, _latent_std = autoencoder.encode(one_hot_mask)
    return latent_mean.float() * scale_factor


def bridge_timesteps(bridge_time: torch.Tensor, config: TrainingConfig) -> torch.Tensor:
    """Bridge time in [0, 1] -> the timestep scale of the UNet embedding, [0, num_train_timesteps]."""
    return bridge_time * config.num_train_timesteps


@torch.no_grad()
def bridge_sample_masks(
    ldm,
    autoencoder: MaskAutoencoder3D,
    candidate_one_hot: torch.Tensor,
    context_tokens: torch.Tensor,
    scale_factor: float,
    config: TrainingConfig,
    device: torch.device,
) -> torch.Tensor:
    """Deterministic bridge sampling. Return label maps [batch, 1, x, y, z].

    Start at the candidate latent (the only "noise"), then follow the predicted velocity to
    the corrected latent with ``num_sampling_steps`` Euler steps from t = 0 to t = 1.
    """
    with autocast_context(device):
        latent = encode_scaled_latent(autoencoder, candidate_one_hot, scale_factor)

    batch_size = latent.shape[0]
    step_size = 1.0 / config.num_sampling_steps

    for step_index in range(config.num_sampling_steps):
        bridge_time = torch.full((batch_size,), step_index * step_size, device=device)

        with autocast_context(device):
            velocity = ldm(
                latent, bridge_timesteps(bridge_time, config), candidate_one_hot, context_tokens
            )

        latent = latent + step_size * velocity.float()

    with autocast_context(device):
        logits = autoencoder.decode(latent / scale_factor)

    return logits.float().argmax(dim=1, keepdim=True)


def generate_masks(
    config: TrainingConfig,
    ldm,
    autoencoder: MaskAutoencoder3D,
    sampling_scheduler: DDIMScheduler,
    candidate_one_hot: torch.Tensor,
    context_tokens: torch.Tensor,
    latent_shape: tuple[int, ...],
    scale_factor: float,
    noise_generator: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    """The corrected masks of the process of the run: DDIM from noise, or the bridge."""
    if config.process == "bridge":
        return bridge_sample_masks(
            ldm, autoencoder, candidate_one_hot, context_tokens, scale_factor, config, device
        )

    return sample_masks(
        ldm,
        autoencoder,
        sampling_scheduler,
        candidate_one_hot,
        context_tokens,
        latent_shape,
        scale_factor,
        noise_generator,
        device,
    )


def foreground_mean(values: np.ndarray) -> np.ndarray:
    """Mean over classes of each case, ignoring NaN."""
    with np.errstate(all="ignore"):
        return np.nanmean(values, axis=1)


@torch.no_grad()
def validate_diffusion(
    ldm_for_sampling,
    autoencoder: MaskAutoencoder3D,
    team: TeamOfExperts,
    sampling_scheduler: DDIMScheduler,
    scale_factor: float,
    scan_latents: dict[str, torch.Tensor],
    organ_embeddings: dict[str, torch.Tensor] | None,
    validation_loader,
    config: TrainingConfig,
    writer: SummaryWriter,
    epoch: int,
    device: torch.device,
    stage_name: str = "diffusion",
) -> float:
    """Sample a corrected mask for each validation case. Return the mean generated Dice.

    In the reconstruction stage the candidate is the real mask, thus there is no QC score.
    """
    task = TASKS[config.task]
    is_reconstruction = stage_name == "reconstruction"
    stage_epochs = config.reconstruction_epochs if is_reconstruction else config.diffusion_epochs
    ldm_for_sampling.eval()
    team.eval()

    generated_dice, generated_hd95 = [], []
    qc_scores, true_scores = [], []

    for case_index, batch in enumerate(validation_loader):
        labels = batch["label"].as_tensor().to(device)

        # The same candidate and the same start noise at each validation, so the curves are comparable.
        if is_reconstruction:
            candidate_labels = labels
        else:
            case_generator = torch.Generator().manual_seed(10_000 + case_index)
            candidate_labels = corrupt_labels(labels[0, 0], case_generator, clean_probability=0.0)[
                None, None
            ]

        candidate_one_hot = labels_to_one_hot(candidate_labels, task.num_classes)

        context_tokens = team(expert_inputs(scan_latents, batch, organ_embeddings, device))

        latent_size = tuple(size // autoencoder.downsample_factor for size in labels.shape[2:])
        noise_generator = torch.Generator(device=device).manual_seed(20_000 + case_index)

        generated_labels = generate_masks(
            config,
            ldm_for_sampling,
            autoencoder,
            sampling_scheduler,
            candidate_one_hot,
            context_tokens,
            (1, autoencoder.latent_channels, *latent_size),
            scale_factor,
            noise_generator,
            device,
        )

        # Quality of the generated mask, against the real mask
        dice, hd95 = mask_metrics(generated_labels, labels, task.num_classes)
        generated_dice.append(dice)
        generated_hd95.append(hd95)

        # QC: Dice(candidate, generated) must predict Dice(candidate, real)
        qc_dice, _qc_hd95 = mask_metrics(candidate_labels, generated_labels, task.num_classes)
        true_dice, _true_hd95 = mask_metrics(candidate_labels, labels, task.num_classes)
        qc_scores.append(foreground_mean(qc_dice))
        true_scores.append(foreground_mean(true_dice))

        should_visualize = epoch % config.visualization_interval == 0 or epoch == stage_epochs
        if should_visualize and case_index < config.num_visualized_cases:
            log_volumes(
                writer,
                f"val_case_{case_index}_{batch['name'][0]}",
                batch["image"][0, 0],
                [labels[0, 0], candidate_labels[0, 0], generated_labels[0, 0]],
                ["real", "candidate", "generated"],
                epoch,
            )

    # Generated-mask metrics
    mean_dice = log_class_metrics(
        writer, "val/generated_dice", np.concatenate(generated_dice), task.organ_names, epoch
    )
    mean_hd95 = log_class_metrics(
        writer, "val/generated_hd95_voxels", np.concatenate(generated_hd95), task.organ_names, epoch
    )

    if is_reconstruction:
        tqdm.write(
            f"[reconstruction] epoch {epoch:5d} | generated Dice {mean_dice:.4f}"
            f" | generated HD95 {mean_hd95:.2f} voxels"
        )
        return mean_dice

    # QC metrics. A candidate equal to the real mask (Dice 1) is not a QC case: leave it out.
    qc_scores_array = np.concatenate(qc_scores)
    true_scores_array = np.concatenate(true_scores)
    valid_cases = (
        np.isfinite(qc_scores_array)
        & np.isfinite(true_scores_array)
        & (true_scores_array < 1.0 - 1e-6)
    )

    qc_absolute_error = float(
        np.mean(np.abs(qc_scores_array[valid_cases] - true_scores_array[valid_cases]))
    )
    qc_correlation = float(
        np.corrcoef(qc_scores_array[valid_cases], true_scores_array[valid_cases])[0, 1]
    )

    writer.add_scalar("val/qc_mean_absolute_error", qc_absolute_error, epoch)
    writer.add_scalar("val/qc_pearson", qc_correlation, epoch)
    writer.add_scalar(
        "val/candidate_true_dice_mean", float(np.mean(true_scores_array[valid_cases])), epoch
    )

    scatter_figure, scatter_axis = plt.subplots(figsize=(5, 5))
    scatter_axis.scatter(
        true_scores_array[valid_cases],
        qc_scores_array[valid_cases],
        s=30,
        color="#7fa7c9",
        edgecolors="#3a3a3a",
        linewidths=0.8,
    )
    scatter_axis.plot([0, 1], [0, 1], linestyle="--", color="#888888")
    scatter_axis.set_xlabel("true Dice(candidate, real)")
    scatter_axis.set_ylabel("QC score Dice(candidate, generated)")
    scatter_axis.set_title(f"epoch {epoch}: MAE {qc_absolute_error:.3f}, r {qc_correlation:.2f}")
    writer.add_figure("val/qc_scatter", scatter_figure, epoch)
    plt.close(scatter_figure)

    tqdm.write(
        f"[diffusion] epoch {epoch:5d} | generated Dice {mean_dice:.4f} | generated HD95 {mean_hd95:.2f} voxels"
        f" | QC MAE {qc_absolute_error:.4f} | QC r {qc_correlation:.3f}"
    )

    return mean_dice


def bridge_loss(
    ldm,
    team: TeamOfExperts,
    autoencoder: MaskAutoencoder3D,
    real_one_hot: torch.Tensor,
    candidate_one_hot: torch.Tensor,
    scan_latents: dict[str, torch.Tensor],
    batch: dict,
    organ_embeddings: dict[str, torch.Tensor] | None,
    scale_factor: float,
    config: TrainingConfig,
    device: torch.device,
) -> torch.Tensor:
    """MSE between the predicted and the true velocity ``z_real - z_candidate``, at a random
    point ``z_t = (1 - t) * z_candidate + t * z_real`` of the straight path (no noise)."""
    with torch.no_grad(), autocast_context(device):
        real_latent = encode_scaled_latent(autoencoder, real_one_hot, scale_factor)
        candidate_latent = encode_scaled_latent(autoencoder, candidate_one_hot, scale_factor)

    batch_size = real_latent.shape[0]
    bridge_time = torch.rand(batch_size, device=device)
    path_weight = bridge_time.view(batch_size, 1, 1, 1, 1)

    bridge_latent = (1.0 - path_weight) * candidate_latent + path_weight * real_latent
    target_velocity = real_latent - candidate_latent

    with autocast_context(device):
        context_tokens = team(expert_inputs(scan_latents, batch, organ_embeddings, device))
        predicted_velocity = ldm(
            bridge_latent, bridge_timesteps(bridge_time, config), candidate_one_hot, context_tokens
        )

    return F.mse_loss(predicted_velocity.float(), target_velocity)


def train_diffusion(
    config: TrainingConfig, loaders, device: torch.device, stage_name: str = "diffusion"
) -> None:
    """Train the LDM. Two stages use this function:

    - ``reconstruction``: the candidate is the real mask. The stage stops when the generated
      Dice reaches ``reconstruction_target_dice``, or after ``reconstruction_epochs``.
    - ``diffusion``: the candidate is a corrupted mask. The stage starts from the weights of
      the reconstruction stage, if it exists.
    """
    task = TASKS[config.task]
    training_loader, validation_loader = loaders

    is_reconstruction = stage_name == "reconstruction"
    stage_epochs = config.reconstruction_epochs if is_reconstruction else config.diffusion_epochs

    stage_dir = config.output_dir / stage_name
    stage_dir.mkdir(parents=True, exist_ok=True)

    last_path = stage_dir / "last.pt"
    resume_checkpoint = None

    if last_path.is_file():
        resume_checkpoint = torch.load(last_path, map_location=device, weights_only=False)

        if stage_is_finished(config.output_dir, stage_name, stage_epochs):
            tqdm.write(f"[{stage_name}] already finished ({resume_checkpoint['epoch']} epochs).")
            return

    writer = SummaryWriter(config.output_dir / "tensorboard" / stage_name)

    # Frozen stage-1 autoencoder
    autoencoder_path = config.output_dir / "autoencoder" / "best.pt"
    autoencoder = build_autoencoder(task.num_classes).to(device)
    autoencoder.load_state_dict(
        torch.load(autoencoder_path, map_location=device, weights_only=False)["autoencoder"]
    )
    autoencoder.eval().requires_grad_(False)

    # Frozen MAISI scan latents and organ embeddings, and the experts. The text-image fusion
    # expert (if any) trains with the LDM.
    scan_latents = cache_scan_latents(config, loaders, device)
    organ_embeddings = organ_embeddings_of(config)
    team = build_team(config).to(device)

    # Diffusion model, EMA copies and noise schedulers
    ldm = MaskLDM3D(
        latent_channels=autoencoder.latent_channels,
        candidate_channels=task.num_classes,
        context_dim=context_dim_of(config),
    ).to(device)
    ema_ldm = AveragedModel(ldm, multi_avg_fn=get_ema_multi_avg_fn(config.ema_decay))

    # Only the text-image fusion expert has parameters. The image-only team has none.
    num_team_parameters = sum(parameter.numel() for parameter in team.parameters())
    team_is_trainable = num_team_parameters > 0

    ema_team = None
    if team_is_trainable:
        ema_team = AveragedModel(team, multi_avg_fn=get_ema_multi_avg_fn(config.ema_decay))

    trainable_parameters = list(ldm.parameters()) + list(team.parameters())
    optimizer = torch.optim.AdamW(trainable_parameters, lr=config.diffusion_lr, weight_decay=1e-4)
    training_scheduler, sampling_scheduler = build_noise_schedulers(config)

    tqdm.write(
        f"[{stage_name}] conditioning {config.conditioning}"
        f" ({num_team_parameters:,} trainable expert parameters)"
    )

    # Resume, or start from the reconstruction stage, or compute the latent scale factor once
    start_epoch, best_dice, target_reached = 0, -1.0, False
    reconstruction_path = config.output_dir / "reconstruction" / "last.pt"

    if resume_checkpoint is not None:
        ldm.load_state_dict(resume_checkpoint["ldm"])
        ema_ldm.load_state_dict(resume_checkpoint["ema_ldm"])
        if team_is_trainable:
            team.load_state_dict(resume_checkpoint["team"])
            ema_team.load_state_dict(resume_checkpoint["ema_team"])
        optimizer.load_state_dict(resume_checkpoint["optimizer"])
        start_epoch, best_dice = resume_checkpoint["epoch"], resume_checkpoint["best_dice"]
        scale_factor = resume_checkpoint["scale_factor"]
        tqdm.write(
            f"[{stage_name}] resume from epoch {start_epoch} (best generated Dice {best_dice:.4f})."
        )

    elif not is_reconstruction and reconstruction_path.is_file():
        reconstruction_checkpoint = torch.load(
            reconstruction_path, map_location=device, weights_only=False
        )
        ldm.load_state_dict(reconstruction_checkpoint["ldm"])
        ema_ldm.load_state_dict(reconstruction_checkpoint["ema_ldm"])
        if team_is_trainable:
            team.load_state_dict(reconstruction_checkpoint["team"])
            ema_team.load_state_dict(reconstruction_checkpoint["ema_team"])
        scale_factor = reconstruction_checkpoint["scale_factor"]
        tqdm.write(
            f"[{stage_name}] start from the reconstruction stage"
            f" (epoch {reconstruction_checkpoint['epoch']})."
        )

    else:
        scale_factor = compute_scale_factor(autoencoder, training_loader, task.num_classes, device)

    tqdm.write(f"[{stage_name}] latent scale factor {scale_factor:.4f}")
    writer.add_scalar("train/scale_factor", scale_factor, start_epoch)

    # Training through the MONAI inferer: it encodes the real mask, adds the noise, and gives
    # the candidate as concatenated channels and the expert tokens as cross-attention context.
    training_inferer = LatentDiffusionInferer(training_scheduler, scale_factor=scale_factor)

    def checkpoint_state(completed_epochs: int, finished: bool) -> dict:
        state = {
            "epoch": completed_epochs,
            "finished": finished,
            "target_reached": target_reached,
            "best_dice": best_dice,
            "scale_factor": scale_factor,
            "config": asdict(config),
            "ldm": ldm.state_dict(),
            "ema_ldm": ema_ldm.state_dict(),
            "optimizer": optimizer.state_dict(),
        }

        if team_is_trainable:
            state["team"] = team.state_dict()
            state["ema_team"] = ema_team.state_dict()

        return state

    # The EMA experts for the validation, or the parameter-free team itself
    team_for_sampling = ema_team.module if team_is_trainable else team

    corruption_generator = torch.Generator().manual_seed(config.seed + start_epoch)

    # Training loop
    ldm.train()
    team.train()
    epoch_bar = progress_bar(
        range(start_epoch + 1, stage_epochs + 1),
        desc=f"{config.task} {stage_name}",
        unit="epoch",
    )

    for epoch in epoch_bar:
        epoch_start_time = time.time()
        loss_sum = 0.0

        for batch in training_loader:
            labels = batch["label"].as_tensor().to(device)

            batch_size = labels.shape[0]
            latent_size = tuple(size // autoencoder.downsample_factor for size in labels.shape[2:])

            with torch.no_grad():
                real_one_hot = labels_to_one_hot(labels, task.num_classes)

                if is_reconstruction:
                    candidate_labels = labels
                else:
                    candidate_labels = corrupt_batch(
                        labels, corruption_generator, config.clean_candidate_probability
                    )
                candidate_one_hot = labels_to_one_hot(candidate_labels, task.num_classes)
                candidate_at_latent_size = resize_candidate_to_latent(
                    candidate_one_hot, latent_size
                )

            optimizer.zero_grad(set_to_none=True)

            if config.process == "bridge":
                loss = bridge_loss(
                    ldm,
                    team,
                    autoencoder,
                    real_one_hot,
                    candidate_one_hot,
                    scan_latents,
                    batch,
                    organ_embeddings,
                    scale_factor,
                    config,
                    device,
                )
            else:
                noise = torch.randn(
                    (batch_size, autoencoder.latent_channels, *latent_size), device=device
                )
                timesteps = torch.randint(
                    0, config.num_train_timesteps, (batch_size,), device=device
                ).long()

                with autocast_context(device):
                    context_tokens = team(
                        expert_inputs(scan_latents, batch, organ_embeddings, device)
                    )
                    predicted_noise = training_inferer(
                        inputs=real_one_hot,
                        autoencoder_model=autoencoder.network,
                        diffusion_model=ldm.unet,
                        noise=noise,
                        timesteps=timesteps,
                        condition=context_tokens,
                        mode="crossattn",
                        concat_condition=candidate_at_latent_size,
                    )

                loss = F.mse_loss(predicted_noise.float(), noise)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_parameters, max_norm=1.0)
            optimizer.step()
            ema_ldm.update_parameters(ldm)
            if team_is_trainable:
                ema_team.update_parameters(team)

            loss_sum += loss.item()

        # Epoch logging
        num_steps = max(1, len(training_loader))
        loss_name = "velocity_mse_loss" if config.process == "bridge" else "noise_mse_loss"
        writer.add_scalar(f"train/{loss_name}", loss_sum / num_steps, epoch)
        writer.add_scalar("train/epoch_seconds", time.time() - epoch_start_time, epoch)

        # Validation with the EMA model
        if epoch % config.validation_interval == 0 or epoch == stage_epochs:
            mean_dice = validate_diffusion(
                ema_ldm.module,
                autoencoder,
                team_for_sampling,
                sampling_scheduler,
                scale_factor,
                scan_latents,
                organ_embeddings,
                validation_loader,
                config,
                writer,
                epoch,
                device,
                stage_name,
            )

            target_reached = is_reconstruction and mean_dice >= config.reconstruction_target_dice

            if mean_dice > best_dice:
                best_dice = mean_dice
                best_state = {
                    "epoch": epoch,
                    "best_dice": best_dice,
                    "scale_factor": scale_factor,
                    "ldm": ema_ldm.module.state_dict(),
                }
                if team_is_trainable:
                    best_state["team"] = ema_team.module.state_dict()

                save_checkpoint(best_state, stage_dir / "best.pt")

        epoch_bar.set_postfix(mse=f"{loss_sum / num_steps:.4f}", best_dice=f"{best_dice:.4f}")
        ldm.train()
        team.train()

        # Checkpoint
        is_finished = epoch == stage_epochs or target_reached
        if is_finished or epoch % config.checkpoint_interval == 0 or StopRequest.requested:
            save_checkpoint(checkpoint_state(epoch, is_finished), last_path)
            writer.flush()

        if target_reached:
            tqdm.write(
                f"[{stage_name}] generated Dice {best_dice:.4f} reached the target"
                f" {config.reconstruction_target_dice:.2f} at epoch {epoch}: stop."
            )
            break

        if StopRequest.requested:
            break

    writer.close()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def parse_arguments() -> TrainingConfig:
    parser = argparse.ArgumentParser(description="Train nnQC v2 (3D) on one task.")
    parser.add_argument("--task", required=True, choices=sorted(TASKS))
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--maisi-checkpoint",
        default=None,
        help="MAISI image autoencoder weights. 'none' = random (tests only).",
    )
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--autoencoder-epochs", type=int, default=500)
    parser.add_argument(
        "--reconstruction-epochs",
        type=int,
        default=5000,
        help="Maximum length of the LDM stage with clean candidates. 0 skips the stage.",
    )
    parser.add_argument("--reconstruction-target-dice", type=float, default=0.90)
    parser.add_argument("--diffusion-epochs", type=int, default=5000)
    parser.add_argument("--adversarial-warmup-epochs", type=int, default=50)
    parser.add_argument(
        "--stages",
        nargs="+",
        default=["autoencoder", "reconstruction", "diffusion"],
        choices=["autoencoder", "reconstruction", "diffusion"],
    )
    parser.add_argument("--validation-interval", type=int, default=50)
    parser.add_argument("--visualization-interval", type=int, default=250)
    parser.add_argument("--checkpoint-interval", type=int, default=10)
    parser.add_argument("--autoencoder-batch-size", type=int, default=4)
    parser.add_argument("--diffusion-batch-size", type=int, default=4)
    parser.add_argument(
        "--num-sampling-steps",
        type=int,
        default=5,
        help="DDIM steps (diffusion) or Euler steps (bridge).",
    )
    parser.add_argument(
        "--process",
        choices=["diffusion", "bridge"],
        default="diffusion",
        help="diffusion: DDIM from Gaussian noise. bridge: deterministic, from the candidate latent.",
    )
    parser.add_argument(
        "--conditioning",
        choices=["image", "image+text"],
        default="image",
        help="LDM context: the MAISI scan token, or also organ-name tokens fused with the scan.",
    )
    parser.add_argument(
        "--organ-embeddings",
        default=None,
        help="Saved Qwen3 organ embeddings (default: nnqc/v2/assets/qwen3_organ_embeddings.pt).",
    )
    parser.add_argument("--pooled-grid-size", type=int, default=4)
    parser.add_argument(
        "--patch-size",
        type=int,
        nargs=3,
        default=None,
        help="Override the task patch size (tests).",
    )
    parser.add_argument(
        "--max-cases", type=int, default=None, help="Use only the first N cases (tests)."
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="Threads that preprocess the cases. 0 or 1: the main thread (no memory growth).",
    )
    parser.add_argument("--seed", type=int, default=0)
    arguments = parser.parse_args()

    maisi_checkpoint = (
        None if arguments.maisi_checkpoint in (None, "none") else arguments.maisi_checkpoint
    )
    if arguments.maisi_checkpoint is None:
        parser.error("--maisi-checkpoint is required (give 'none' only for tests).")

    return TrainingConfig(
        task=arguments.task,
        output_dir=arguments.output_dir,
        maisi_checkpoint=maisi_checkpoint,
        data_root=arguments.data_root,
        autoencoder_epochs=arguments.autoencoder_epochs,
        reconstruction_epochs=arguments.reconstruction_epochs,
        reconstruction_target_dice=arguments.reconstruction_target_dice,
        diffusion_epochs=arguments.diffusion_epochs,
        adversarial_warmup_epochs=arguments.adversarial_warmup_epochs,
        seed=arguments.seed,
        autoencoder_batch_size=arguments.autoencoder_batch_size,
        diffusion_batch_size=arguments.diffusion_batch_size,
        num_sampling_steps=arguments.num_sampling_steps,
        process=arguments.process,
        conditioning=arguments.conditioning,
        organ_embeddings_path=arguments.organ_embeddings,
        pooled_grid_size=arguments.pooled_grid_size,
        validation_interval=arguments.validation_interval,
        visualization_interval=arguments.visualization_interval,
        checkpoint_interval=arguments.checkpoint_interval,
        patch_size=tuple(arguments.patch_size) if arguments.patch_size else None,
        max_cases=arguments.max_cases,
        num_workers=arguments.num_workers,
        stages=arguments.stages,
    )


def main() -> None:
    config = parse_arguments()
    StopRequest.install()

    torch.manual_seed(config.seed)
    np.random.seed(config.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config.output_dir.mkdir(parents=True, exist_ok=True)

    tqdm.write(
        f"[nnqc.v2] task {config.task} | process {config.process} | device {device}"
        f" | output {config.output_dir}"
    )

    if config.patch_size is not None:
        TASKS[config.task] = replace(TASKS[config.task], patch_size=config.patch_size)

    # The bridge has no reconstruction stage: a clean candidate gives a path of length 0.
    if config.process == "bridge" and "reconstruction" in config.stages:
        config.stages = [
            stage_name for stage_name in config.stages if stage_name != "reconstruction"
        ]
        tqdm.write("[nnqc.v2] process bridge: no reconstruction stage.")

    # Skip the finished stages before the (slow) data caching.
    stage_epochs = {
        "autoencoder": config.autoencoder_epochs,
        "reconstruction": config.reconstruction_epochs,
        "diffusion": config.diffusion_epochs,
    }
    pending_stages = [
        stage_name
        for stage_name in config.stages
        if stage_epochs[stage_name] > 0
        and not stage_is_finished(config.output_dir, stage_name, stage_epochs[stage_name])
    ]
    if not pending_stages:
        tqdm.write("[nnqc.v2] all stages are already finished.")
        return

    # Data: preprocessed and cached in memory once, shared by the stages
    training_dataset, validation_dataset, training_cases, validation_cases = build_datasets(
        config.task, config.data_root, config.num_workers, config.max_cases
    )
    tqdm.write(
        f"[nnqc.v2] {len(training_cases)} training cases, {len(validation_cases)} validation cases"
    )

    for stage_name in pending_stages:
        batch_size = (
            config.autoencoder_batch_size
            if stage_name == "autoencoder"
            else config.diffusion_batch_size
        )
        training_loader, validation_loader = build_loaders(
            training_dataset, validation_dataset, batch_size
        )

        if stage_name == "autoencoder":
            train_autoencoder(config, (training_loader, validation_loader), device)
        else:
            train_diffusion(config, (training_loader, validation_loader), device, stage_name)

        if StopRequest.requested:
            tqdm.write(
                "[nnqc.v2] stopped before the end. The next job continues from the checkpoint."
            )
            return

    tqdm.write("[nnqc.v2] all stages finished.")


if __name__ == "__main__":
    main()
