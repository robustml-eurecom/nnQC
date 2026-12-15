"""Compare the sampling settings of a trained nnQC v2 run on its validation cases.

For each number of DDIM steps and each candidate strength, the script samples a corrected mask
for each validation case, then measures the generated mask and the QC score::

    python -m nnqc.v2.evaluate --run-dir runs_v2/spleen \\
        --maisi-checkpoint /path/to/maisi_ct_generative/models/autoencoder.pt \\
        --num-steps 5 10 --candidate-strengths 1.0 0.75 0.5 0.3

A candidate strength of 1 starts from pure noise (as during training). A value below 1 starts
from the candidate latent with that level of noise, and runs only the last ``num_steps`` steps.

Each case uses the same candidate and the same noise as the validation during training. The
results go to ``<run-dir>/evaluation/sampling_<checkpoint>.csv``.
"""

from __future__ import annotations

import argparse
import csv
import time
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import torch
from monai.data import CacheDataset, DataLoader

from nnqc.v2.autoencoder import labels_to_one_hot
from nnqc.v2.corruptions import corrupt_labels
from nnqc.v2.data import TASKS, build_transforms, find_cases, split_cases
from nnqc.v2.experts import MaisiAnatomyExpert, TeamOfExperts
from nnqc.v2.ldm import MaskLDM3D
from nnqc.v2.train import (
    TrainingConfig,
    batch_scan_latents,
    build_autoencoder,
    build_noise_schedulers,
    cache_scan_latents,
    foreground_mean,
    mask_metrics,
    sample_masks,
)


def load_run(run_dir: Path, checkpoint_name: str, device: torch.device):
    """Load the training config, the frozen autoencoder and the LDM of one run."""
    last_diffusion_checkpoint = torch.load(
        run_dir / "diffusion" / "last.pt", map_location="cpu", weights_only=False
    )
    # Keep only the fields that the current TrainingConfig knows.
    known_fields = {config_field.name for config_field in fields(TrainingConfig)}
    saved_config = {
        name: value
        for name, value in last_diffusion_checkpoint["config"].items()
        if name in known_fields
    }
    config = TrainingConfig(**saved_config)
    task = TASKS[config.task]

    autoencoder = build_autoencoder(task.num_classes).to(device)
    autoencoder.load_state_dict(
        torch.load(run_dir / "autoencoder" / "best.pt", map_location=device, weights_only=False)[
            "autoencoder"
        ]
    )
    autoencoder.eval()

    scan_expert = MaisiAnatomyExpert(pooled_grid_size=config.pooled_grid_size)
    team = TeamOfExperts({"scan": scan_expert}).to(device)

    ldm = MaskLDM3D(
        latent_channels=autoencoder.latent_channels,
        candidate_channels=task.num_classes,
        context_dim=scan_expert.token_dim,
    ).to(device)

    # best.pt holds the EMA weights. last.pt holds both: use its EMA copy too.
    if checkpoint_name == "best":
        ldm_checkpoint = torch.load(
            run_dir / "diffusion" / "best.pt", map_location=device, weights_only=False
        )
        ldm.load_state_dict(ldm_checkpoint["ldm"])
    else:
        ldm_checkpoint = last_diffusion_checkpoint
        ema_weights = {
            name.removeprefix("module."): weights
            for name, weights in ldm_checkpoint["ema_ldm"].items()
            if name.startswith("module.")
        }
        ldm.load_state_dict(ema_weights)

    ldm.eval()

    return config, autoencoder, team, ldm, ldm_checkpoint["epoch"], ldm_checkpoint["scale_factor"]


def build_validation_loader(config: TrainingConfig, num_workers: int) -> DataLoader:
    """Only the validation cases, with the same split as the training."""
    cases = find_cases(config.task, config.data_root)

    if config.max_cases is not None:
        cases = cases[: config.max_cases]

    _training_cases, validation_cases = split_cases(cases)
    validation_dataset = CacheDataset(
        validation_cases,
        transform=build_transforms(config.task),
        cache_rate=1.0,
        num_workers=num_workers,
    )

    return DataLoader(validation_dataset, batch_size=1, shuffle=False, num_workers=0)


def summarize(
    qc_scores: list[float], true_scores: list[float], dice: list, hd95: list
) -> dict[str, float]:
    qc_scores_array = np.asarray(qc_scores)
    true_scores_array = np.asarray(true_scores)
    valid_cases = np.isfinite(qc_scores_array) & np.isfinite(true_scores_array)

    with np.errstate(all="ignore"):
        generated_dice = float(np.nanmean(np.concatenate(dice)))
        generated_hd95 = float(np.nanmean(np.concatenate(hd95)))

    return {
        "generated_dice": generated_dice,
        "generated_hd95": generated_hd95,
        "qc_mae": float(
            np.mean(np.abs(qc_scores_array[valid_cases] - true_scores_array[valid_cases]))
        ),
        "qc_pearson": float(
            np.corrcoef(qc_scores_array[valid_cases], true_scores_array[valid_cases])[0, 1]
        ),
    }


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", choices=["best", "last"], default="best")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--maisi-checkpoint", default=None)
    parser.add_argument("--num-steps", type=int, nargs="+", default=[5, 10])
    parser.add_argument(
        "--candidate-strengths", type=float, nargs="+", default=[1.0, 0.75, 0.5, 0.3]
    )
    parser.add_argument("--num-workers", type=int, default=8)
    arguments = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    config, autoencoder, team, ldm, ldm_epoch, scale_factor = load_run(
        arguments.run_dir, arguments.checkpoint, device
    )

    # The paths of this computer, not those of the training job
    maisi_checkpoint = arguments.maisi_checkpoint
    if maisi_checkpoint == "none":
        maisi_checkpoint = None
    config = replace(
        config,
        data_root=arguments.data_root or config.data_root,
        maisi_checkpoint=maisi_checkpoint,
    )
    if config.patch_size is not None:
        TASKS[config.task] = replace(TASKS[config.task], patch_size=tuple(config.patch_size))

    task = TASKS[config.task]
    print(
        f"[evaluate] task {config.task} | {arguments.checkpoint}.pt of epoch {ldm_epoch}"
        f" | device {device}"
    )

    validation_loader = build_validation_loader(config, arguments.num_workers)
    scan_latents = cache_scan_latents(config, [validation_loader], device)
    _training_scheduler, sampling_scheduler = build_noise_schedulers(config)

    # The same candidates as the validation during training
    cases = []

    for case_index, batch in enumerate(validation_loader):
        labels = batch["label"].as_tensor().to(device)

        case_generator = torch.Generator().manual_seed(10_000 + case_index)
        candidate_labels = corrupt_labels(labels[0, 0], case_generator, clean_probability=0.0)[
            None, None
        ]

        true_dice, _true_hd95 = mask_metrics(candidate_labels, labels, task.num_classes)

        cases.append(
            {
                "labels": labels,
                "candidate_labels": candidate_labels,
                "candidate_one_hot": labels_to_one_hot(candidate_labels, task.num_classes),
                "context_tokens": team(
                    {"scan_latent": batch_scan_latents(scan_latents, batch["name"], device)}
                ),
                "true_score": float(foreground_mean(true_dice)[0]),
            }
        )

    true_scores = [case["true_score"] for case in cases]
    print(
        f"[evaluate] {len(cases)} validation cases"
        f" | mean true Dice(candidate, real) {np.mean(true_scores):.4f}"
    )

    # Baseline: the candidate itself as the corrected mask (QC score 1 for each case)
    rows = []
    baseline_dice, baseline_hd95 = [], []

    for case in cases:
        dice, hd95 = mask_metrics(case["candidate_labels"], case["labels"], task.num_classes)
        baseline_dice.append(dice)
        baseline_hd95.append(hd95)

    baseline = summarize([1.0] * len(cases), true_scores, baseline_dice, baseline_hd95)
    baseline["qc_pearson"] = float("nan")
    rows.append(
        {
            "setting": "candidate as-is",
            "num_steps": 0,
            "candidate_strength": 0.0,
            "start_timestep": 0,
            "seconds_per_case": 0.0,
            **baseline,
        }
    )

    # The grid of sampling settings
    latent_channels = autoencoder.latent_channels

    for num_steps in arguments.num_steps:
        for candidate_strength in arguments.candidate_strengths:
            qc_scores, generated_dice, generated_hd95 = [], [], []
            start_time = time.time()

            for case_index, case in enumerate(cases):
                latent_size = tuple(
                    size // autoencoder.downsample_factor for size in case["labels"].shape[2:]
                )
                noise_generator = torch.Generator(device=device).manual_seed(20_000 + case_index)

                generated_labels = sample_masks(
                    ldm,
                    autoencoder,
                    sampling_scheduler,
                    case["candidate_one_hot"],
                    case["context_tokens"],
                    (1, latent_channels, *latent_size),
                    scale_factor,
                    noise_generator,
                    device,
                    num_steps=num_steps,
                    candidate_strength=candidate_strength,
                )

                dice, hd95 = mask_metrics(generated_labels, case["labels"], task.num_classes)
                generated_dice.append(dice)
                generated_hd95.append(hd95)

                qc_dice, _qc_hd95 = mask_metrics(
                    case["candidate_labels"], generated_labels, task.num_classes
                )
                qc_scores.append(float(foreground_mean(qc_dice)[0]))

            if device.type == "cuda":
                torch.cuda.synchronize()
            seconds_per_case = (time.time() - start_time) / len(cases)

            start_from = "noise" if candidate_strength >= 1.0 else "candidate"
            row = {
                "setting": f"{num_steps} steps from {start_from}",
                "num_steps": num_steps,
                "candidate_strength": candidate_strength,
                "start_timestep": int(sampling_scheduler.timesteps[-num_steps]),
                "seconds_per_case": seconds_per_case,
                **summarize(qc_scores, true_scores, generated_dice, generated_hd95),
            }
            rows.append(row)

            print(
                f"[evaluate] {row['setting']:<26} strength {candidate_strength:.2f}"
                f" (t={row['start_timestep']:4d}) | generated Dice {row['generated_dice']:.4f}"
                f" | HD95 {row['generated_hd95']:6.2f} | QC MAE {row['qc_mae']:.4f}"
                f" | QC r {row['qc_pearson']:6.3f} | {seconds_per_case:.2f} s/case"
            )

    # Save the table
    output_dir = arguments.run_dir / "evaluation"
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / f"sampling_{arguments.checkpoint}.csv"

    with output_path.open("w", newline="") as output_file:
        csv_writer = csv.DictWriter(output_file, fieldnames=list(rows[0]))
        csv_writer.writeheader()
        csv_writer.writerows(rows)

    print(f"[evaluate] saved {output_path}")


if __name__ == "__main__":
    main()
