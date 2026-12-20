"""QC correlation of a trained nnQC v2 run, on its validation cases or on an external test set.

For each case, the script makes candidate masks in Dice bins (default: 5 bins from
0.2 to 0.9), samples a corrected mask for each candidate, and compares the QC score
Dice(candidate, generated) with the true score Dice(candidate, real)::

    python -m nnqc.v2.evaluate --run-dir runs_v2/spleen \\
        --maisi-checkpoint /path/to/maisi_ct_generative/models/autoencoder.pt

Add ``--test-set picai`` for the external PI-CAI test set of the prostate task.

The results go to ``<run-dir>/evaluation/``: one CSV row per candidate, and the correlation plot.
"""

from __future__ import annotations

import argparse
import csv
import time
from dataclasses import fields, replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402
import torch  # noqa: E402
from monai.data import DataLoader  # noqa: E402
from monai.metrics import compute_dice  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from nnqc.v2.autoencoder import labels_to_one_hot  # noqa: E402
from nnqc.v2.corruptions import corrupt_labels  # noqa: E402
from nnqc.v2.data import (  # noqa: E402
    TASKS,
    TEST_SETS,
    build_transforms,
    cache_cases,
    find_cases,
    find_source_cases,
    split_cases,
)
from nnqc.v2.ldm import MaskLDM3D  # noqa: E402
from nnqc.v2.train import (  # noqa: E402
    TrainingConfig,
    build_autoencoder,
    build_noise_schedulers,
    build_team,
    cache_scan_latents,
    context_dim_of,
    expert_inputs,
    generate_masks,
    organ_embeddings_of,
)

EDGE_COLOR = "#3a3a3a"


# ---------------------------------------------------------------------------
# Run and data
# ---------------------------------------------------------------------------


def load_run(run_dir: Path, checkpoint_name: str, device: torch.device):
    """Load the training config, the frozen autoencoder and the LDM (EMA weights) of one run."""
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
    autoencoder_checkpoint = torch.load(
        run_dir / "autoencoder" / "best.pt", map_location=device, weights_only=False
    )
    autoencoder.load_state_dict(autoencoder_checkpoint["autoencoder"])
    autoencoder.eval()

    team = build_team(config).to(device)

    ldm = MaskLDM3D(
        latent_channels=autoencoder.latent_channels,
        candidate_channels=task.num_classes,
        context_dim=context_dim_of(config),
    ).to(device)

    # best.pt holds the EMA weights. last.pt holds the EMA copies under "ema_ldm" and "ema_team".
    if checkpoint_name == "best":
        ldm_checkpoint = torch.load(
            run_dir / "diffusion" / "best.pt", map_location=device, weights_only=False
        )
        ldm.load_state_dict(ldm_checkpoint["ldm"])
        if "team" in ldm_checkpoint:
            team.load_state_dict(ldm_checkpoint["team"])
    else:
        ldm_checkpoint = last_diffusion_checkpoint
        ldm.load_state_dict(averaged_model_weights(ldm_checkpoint["ema_ldm"]))
        if "ema_team" in ldm_checkpoint:
            team.load_state_dict(averaged_model_weights(ldm_checkpoint["ema_team"]))

    ldm.eval()
    team.eval()

    return config, autoencoder, team, ldm, ldm_checkpoint["epoch"], ldm_checkpoint["scale_factor"]


def averaged_model_weights(averaged_state: dict) -> dict:
    """The weights of the module inside a saved ``AveragedModel``."""
    return {
        name.removeprefix("module."): weights
        for name, weights in averaged_state.items()
        if name.startswith("module.")
    }


def step_kind_of(config: TrainingConfig) -> str:
    """The name of the sampling steps: Euler steps for the bridge, DDIM steps for the diffusion."""
    return "Euler" if config.process == "bridge" else "DDIM"


def build_evaluation_loader(
    config: TrainingConfig, test_set: str, num_workers: int, max_cases: int | None
) -> DataLoader:
    """The validation cases of the run (same split as the training), or an external test set."""
    test_sources = []

    if test_set == "validation":
        cases = find_cases(config.task, config.data_root)

        if config.max_cases is not None:
            cases = cases[: config.max_cases]

        _training_cases, cases = split_cases(cases)

    else:
        source_of_task = TEST_SETS[test_set]
        if config.task not in source_of_task:
            raise ValueError(
                f"Test set {test_set!r} is for the tasks {sorted(source_of_task)}, "
                f"not {config.task!r}."
            )

        test_source = source_of_task[config.task]

        cases = find_source_cases(test_source, config.data_root)
        test_sources = [test_source]

    if max_cases is not None:
        cases = cases[:max_cases]

    transforms = build_transforms(config.task, extra_sources=test_sources)
    dataset = cache_cases(cases, transforms, num_workers)

    return DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)


# ---------------------------------------------------------------------------
# Candidates in Dice bins
# ---------------------------------------------------------------------------


def mean_foreground_dice(
    predicted_labels: torch.Tensor, reference_labels: torch.Tensor, num_classes: int
) -> float:
    """Dice of each foreground class, then the mean over the classes. Inputs are [1, 1, x, y, z]."""
    class_dice = compute_dice(
        labels_to_one_hot(predicted_labels, num_classes),
        labels_to_one_hot(reference_labels, num_classes),
        include_background=False,
    )

    return float(torch.nanmean(class_dice.float()))


def find_binned_candidates(
    labels: torch.Tensor,
    bin_edges: np.ndarray,
    num_classes: int,
    generator: torch.Generator,
    max_attempts: int,
) -> list[tuple[torch.Tensor, float] | None]:
    """One candidate for each Dice bin: random corruptions, stronger at each attempt.

    Return, for each bin, (candidate labels [1, 1, x, y, z], true Dice), or None if no attempt
    reached the bin.
    """
    num_bins = len(bin_edges) - 1
    candidates: list[tuple[torch.Tensor, float] | None] = [None] * num_bins

    for attempt in range(max_attempts):
        # From the training corruptions (1 corruption, severity up to 1)
        # to heavy ones (up to 6 corruptions, severity up to 5).
        difficulty = attempt / max_attempts
        candidate_labels = corrupt_labels(
            labels[0, 0],
            generator,
            clean_probability=0.0,
            max_corruptions=1 + round(5 * difficulty),
            max_severity=1.0 + 4.0 * difficulty,
        )[None, None]

        true_dice = mean_foreground_dice(candidate_labels, labels, num_classes)

        # A candidate equal to the real mask (Dice 1) is not a QC case.
        if true_dice >= 1.0 - 1e-6:
            continue

        bin_index = int(np.searchsorted(bin_edges, true_dice, side="right")) - 1

        if bin_index == num_bins and true_dice == bin_edges[-1]:
            bin_index = num_bins - 1

        if 0 <= bin_index < num_bins and candidates[bin_index] is None:
            candidates[bin_index] = (candidate_labels, true_dice)

        if all(candidate is not None for candidate in candidates):
            break

    return candidates


# ---------------------------------------------------------------------------
# Correlation plot
# ---------------------------------------------------------------------------


def plot_correlation(rows: list[dict], title: str, output_path: Path) -> None:
    """True Dice against QC score, one dot per candidate, colored by Dice bin."""
    bin_labels = [f"{row['bin_low']:.2f}-{row['bin_high']:.2f}" for row in rows]
    bin_order = sorted(set(bin_labels))

    sns.set_theme(style="whitegrid", context="notebook")
    figure, axis = plt.subplots(figsize=(7.0, 5.5))

    axis.plot([0, 1], [0, 1], linestyle="--", color="#888888", linewidth=1, zorder=1)
    sns.scatterplot(
        x=[row["true_dice"] for row in rows],
        y=[row["qc_score"] for row in rows],
        hue=bin_labels,
        hue_order=bin_order,
        palette=sns.color_palette("pastel", len(bin_order)),
        s=55,
        edgecolor=EDGE_COLOR,
        linewidth=0.9,
        ax=axis,
        zorder=2,
    )

    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_aspect("equal")
    axis.set_xlabel("true Dice(candidate, real)")
    axis.set_ylabel("QC score Dice(candidate, generated)")
    axis.set_title(title, fontsize=10)
    axis.legend(
        title="true Dice bin",
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        fontsize=8,
        title_fontsize=8,
    )

    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", choices=["best", "last"], default="best")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--maisi-checkpoint", default=None)
    parser.add_argument(
        "--test-set",
        choices=["validation", *TEST_SETS],
        default="validation",
        help="The validation cases of the run, or an external test set of data.TEST_SETS.",
    )
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--num-sampling-steps", type=int, default=5)
    parser.add_argument("--num-bins", type=int, default=5)
    parser.add_argument("--lowest-dice", type=float, default=0.2)
    parser.add_argument("--highest-dice", type=float, default=0.9)
    parser.add_argument("--max-attempts", type=int, default=400)
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="Threads that preprocess the cases. 0 or 1: the main thread (no memory growth).",
    )
    arguments = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    config, autoencoder, team, ldm, ldm_epoch, scale_factor = load_run(
        arguments.run_dir, arguments.checkpoint, device
    )

    # The paths of this computer, not those of the training job
    maisi_checkpoint = None if arguments.maisi_checkpoint == "none" else arguments.maisi_checkpoint
    config = replace(
        config,
        data_root=arguments.data_root or config.data_root,
        maisi_checkpoint=maisi_checkpoint,
        num_sampling_steps=arguments.num_sampling_steps,
    )
    if config.patch_size is not None:
        TASKS[config.task] = replace(TASKS[config.task], patch_size=tuple(config.patch_size))

    task = TASKS[config.task]
    print(
        f"[evaluate] task {config.task} | test set {arguments.test_set}"
        f" | {arguments.checkpoint}.pt of epoch {ldm_epoch}"
        f" | {config.num_sampling_steps} {step_kind_of(config)} steps"
        f" | conditioning {config.conditioning}"
        f" | device {device}"
    )

    evaluation_loader = build_evaluation_loader(
        config, arguments.test_set, arguments.num_workers, arguments.max_cases
    )
    scan_latents = cache_scan_latents(config, [evaluation_loader], device)
    test_sources = []
    if arguments.test_set != "validation":
        test_sources = [TEST_SETS[arguments.test_set][config.task]]

    organ_embeddings = organ_embeddings_of(config, test_sources)
    _training_scheduler, sampling_scheduler = build_noise_schedulers(config)

    bin_edges = np.linspace(arguments.lowest_dice, arguments.highest_dice, arguments.num_bins + 1)
    latent_channels = autoencoder.latent_channels

    rows = []
    sampling_seconds = 0.0

    for case_index, batch in enumerate(evaluation_loader):
        case_name = batch["name"][0]
        labels = batch["label"].as_tensor().to(device)

        context_tokens = team(expert_inputs(scan_latents, batch, organ_embeddings, device))
        latent_size = tuple(size // autoencoder.downsample_factor for size in labels.shape[2:])

        # Candidates in each Dice bin
        case_generator = torch.Generator().manual_seed(10_000 + case_index)
        candidates = find_binned_candidates(
            labels, bin_edges, task.num_classes, case_generator, arguments.max_attempts
        )

        missing_bins = [index for index, candidate in enumerate(candidates) if candidate is None]
        if missing_bins:
            print(f"[evaluate] {case_name}: no candidate for the bins {missing_bins}")

        # One corrected mask and one QC score for each candidate
        for bin_index, candidate in enumerate(candidates):
            if candidate is None:
                continue

            candidate_labels, true_dice = candidate
            candidate_one_hot = labels_to_one_hot(candidate_labels, task.num_classes)
            noise_generator = torch.Generator(device=device).manual_seed(
                20_000 + 10 * case_index + bin_index
            )

            start_time = time.time()
            generated_labels = generate_masks(
                config,
                ldm,
                autoencoder,
                sampling_scheduler,
                candidate_one_hot,
                context_tokens,
                (1, latent_channels, *latent_size),
                scale_factor,
                noise_generator,
                device,
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            sampling_seconds += time.time() - start_time

            rows.append(
                {
                    "case": case_name,
                    "bin_index": bin_index,
                    "bin_low": float(bin_edges[bin_index]),
                    "bin_high": float(bin_edges[bin_index + 1]),
                    "true_dice": true_dice,
                    "qc_score": mean_foreground_dice(
                        candidate_labels, generated_labels, task.num_classes
                    ),
                    "generated_dice": mean_foreground_dice(
                        generated_labels, labels, task.num_classes
                    ),
                }
            )

    # Summary
    true_scores = np.array([row["true_dice"] for row in rows])
    qc_scores = np.array([row["qc_score"] for row in rows])

    qc_absolute_error = float(np.mean(np.abs(qc_scores - true_scores)))
    pearson_correlation = float(np.corrcoef(true_scores, qc_scores)[0, 1])
    spearman_correlation = float(spearmanr(true_scores, qc_scores).statistic)
    num_cases = len({row["case"] for row in rows})

    print(
        f"[evaluate] {num_cases} cases, {len(rows)} candidates"
        f" | QC MAE {qc_absolute_error:.4f} | Pearson r {pearson_correlation:.3f}"
        f" | Spearman {spearman_correlation:.3f}"
        f" | generated Dice {np.mean([row['generated_dice'] for row in rows]):.4f}"
        f" | {sampling_seconds / len(rows):.2f} s per candidate"
    )

    for bin_index in range(arguments.num_bins):
        bin_rows = [row for row in rows if row["bin_index"] == bin_index]
        if not bin_rows:
            continue

        bin_true = np.array([row["true_dice"] for row in bin_rows])
        bin_qc = np.array([row["qc_score"] for row in bin_rows])
        print(
            f"[evaluate]   bin {bin_edges[bin_index]:.2f}-{bin_edges[bin_index + 1]:.2f}"
            f" | {len(bin_rows):3d} candidates | mean true {bin_true.mean():.3f}"
            f" | mean QC {bin_qc.mean():.3f} | MAE {np.mean(np.abs(bin_qc - bin_true)):.3f}"
        )

    # Save the table and the plot
    output_dir = arguments.run_dir / "evaluation"
    output_dir.mkdir(exist_ok=True)
    output_stem = (
        f"qc_correlation_{arguments.test_set}_{arguments.checkpoint}"
        f"_{config.num_sampling_steps}steps"
    )

    csv_path = output_dir / f"{output_stem}.csv"
    with csv_path.open("w", newline="") as csv_file:
        csv_writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
        csv_writer.writeheader()
        csv_writer.writerows(rows)

    plot_path = output_dir / f"{output_stem}.png"
    plot_correlation(
        rows,
        f"{config.task} ({arguments.test_set}), {arguments.checkpoint}.pt (epoch {ldm_epoch}),"
        f" {config.num_sampling_steps} {step_kind_of(config)} steps\n"
        f"{num_cases} cases, {len(rows)} candidates | MAE {qc_absolute_error:.3f}"
        f" | r {pearson_correlation:.2f} | Spearman {spearman_correlation:.2f}",
        plot_path,
    )

    print(f"[evaluate] saved {csv_path} and {plot_path}")


if __name__ == "__main__":
    main()
