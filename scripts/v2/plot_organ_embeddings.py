"""Compare Qwen3 organ-name embeddings (1024 dimensions) with low-dimensional projections.

The organ-name expert of nnQC v2 must output tokens of size 4, the size of the
MAISI scan token. This script shows how much of the 1024-dimensional text space
survives in 4 dimensions, for the label names of MSD, ACDC and AMOS.

Spaces that are compared:

- ``Qwen3 1024-d``: the L2-normalized embeddings, the reference.
- ``PCA k-d``: the best linear k-d projection in terms of kept variance.
  With 32 names, PCA keeps all the variance from k = 31.
- ``Random linear k-d``: ``nn.Linear(1024, k)`` with the PyTorch default
  initialization, the start point of a trainable projection. Metrics are the
  mean over many seeds. The plots show one seed.

Run from the repository root (seaborn is not in the shared venv, so ``uv`` adds
it in a temporary overlay)::

    HF_HUB_OFFLINE=1 uv run --no-project --python ../monai_dev/bin/python --with seaborn \\
        python scripts/v2/plot_organ_embeddings.py --projected-dim 4

``--projected-dim`` is the size of the scan token: 4 for a global pool, 256 for
``MaisiAnatomyExpert(pooled_grid_size=4)``. The default output folder is
``output/v2/organ_embeddings/dim_<k>``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
import torch  # noqa: E402
from scipy.cluster.hierarchy import leaves_list, linkage  # noqa: E402
from scipy.linalg import orthogonal_procrustes  # noqa: E402
from scipy.spatial.distance import squareform  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from torch import nn  # noqa: E402

from nnqc.v2.text_embeddings import embed_organ_names  # noqa: E402

# Label names as text. Tumor classes get their organ, so that the name is not ambiguous.
DATASET_ORGANS: dict[str, list[str]] = {
    "MSD": [
        "brain edema",
        "non-enhancing brain tumor",
        "enhancing brain tumor",
        "left atrium",
        "liver",
        "liver tumor",
        "anterior hippocampus",
        "posterior hippocampus",
        "prostate peripheral zone",
        "prostate transition zone",
        "lung tumor",
        "pancreas",
        "pancreatic tumor",
        "hepatic vessel",
        "hepatic tumor",
        "spleen",
        "colon cancer",
    ],
    "ACDC": [
        "right ventricle",
        "left ventricle myocardium",
        "left ventricle",
    ],
    "AMOS": [
        "spleen",
        "right kidney",
        "left kidney",
        "gallbladder",
        "esophagus",
        "liver",
        "stomach",
        "aorta",
        "inferior vena cava",
        "pancreas",
        "right adrenal gland",
        "left adrenal gland",
        "duodenum",
        "urinary bladder",
        "prostate/uterus",
    ],
}

NUM_RANDOM_SEEDS = 100
NUM_NEIGHBORS = 3
CIRCLE_EDGE_COLOR = "#3a3a3a"


# ---------------------------------------------------------------------------
# Organ table
# ---------------------------------------------------------------------------


def collect_organs() -> pd.DataFrame:
    """Return one row for each unique organ name, with the datasets that use it."""
    datasets_by_organ: dict[str, list[str]] = {}

    for dataset_name, organ_names in DATASET_ORGANS.items():
        for organ_name in organ_names:
            datasets_by_organ.setdefault(organ_name, []).append(dataset_name)

    organ_rows = [
        {"organ": organ_name, "datasets": " + ".join(sorted(dataset_names))}
        for organ_name, dataset_names in datasets_by_organ.items()
    ]

    return pd.DataFrame(organ_rows)


# ---------------------------------------------------------------------------
# Projections and distances
# ---------------------------------------------------------------------------


def pca_projection(embeddings: torch.Tensor, num_components: int) -> tuple[torch.Tensor, float]:
    """Project onto the first principal components. Also return the kept variance fraction."""
    centered_embeddings = embeddings - embeddings.mean(dim=0, keepdim=True)

    _left, singular_values, right_vectors_t = torch.linalg.svd(
        centered_embeddings, full_matrices=False
    )
    principal_axes = right_vectors_t[:num_components].T

    variance_per_axis = singular_values**2
    kept_variance_fraction = float(
        variance_per_axis[:num_components].sum() / variance_per_axis.sum()
    )

    return centered_embeddings @ principal_axes, kept_variance_fraction


@torch.no_grad()
def random_linear_projection(embeddings: torch.Tensor, output_dim: int, seed: int) -> torch.Tensor:
    """Apply an untrained ``nn.Linear`` with the PyTorch default initialization."""
    torch.manual_seed(seed)
    linear_layer = nn.Linear(embeddings.shape[1], output_dim)

    return linear_layer(embeddings)


def pairwise_distances(vectors: torch.Tensor) -> np.ndarray:
    """Euclidean distances. For unit vectors this is sqrt(2 - 2 * cosine similarity)."""
    return torch.cdist(vectors.double(), vectors.double()).numpy()


def classical_mds(distances: np.ndarray, num_components: int = 2) -> np.ndarray:
    """2D map that keeps the pairwise distances as well as possible (classical MDS)."""
    num_points = distances.shape[0]
    centering_matrix = np.eye(num_points) - np.ones((num_points, num_points)) / num_points

    gram_matrix = -0.5 * centering_matrix @ (distances**2) @ centering_matrix
    eigenvalues, eigenvectors = np.linalg.eigh(gram_matrix)

    largest_first = np.argsort(eigenvalues)[::-1][:num_components]
    top_eigenvalues = np.clip(eigenvalues[largest_first], 0.0, None)

    return eigenvectors[:, largest_first] * np.sqrt(top_eigenvalues)


def align_to_reference(points: np.ndarray, reference_points: np.ndarray) -> np.ndarray:
    """Rotate and scale a 2D map onto the reference map, so the panels are comparable."""
    centered_points = points - points.mean(axis=0)
    centered_reference = reference_points - reference_points.mean(axis=0)

    unit_points = centered_points / np.linalg.norm(centered_points)
    reference_norm = np.linalg.norm(centered_reference)

    rotation, _scale = orthogonal_procrustes(unit_points, centered_reference / reference_norm)

    return unit_points @ rotation * reference_norm


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def upper_triangle(matrix: np.ndarray) -> np.ndarray:
    return squareform(matrix, checks=False)


def nearest_neighbors(distances: np.ndarray, num_neighbors: int) -> np.ndarray:
    distances_without_self = distances + np.diag(np.full(distances.shape[0], np.inf))
    return np.argsort(distances_without_self, axis=1)[:, :num_neighbors]


def compare_spaces(
    reference_distances: np.ndarray, projected_distances: np.ndarray
) -> dict[str, float]:
    """Measure how well a projected space keeps the structure of the reference space."""
    rank_correlation = spearmanr(
        upper_triangle(reference_distances), upper_triangle(projected_distances)
    )

    reference_neighbors = nearest_neighbors(reference_distances, NUM_NEIGHBORS)
    projected_neighbors = nearest_neighbors(projected_distances, NUM_NEIGHBORS)

    shared_neighbor_fractions = [
        len(set(reference_row) & set(projected_row)) / NUM_NEIGHBORS
        for reference_row, projected_row in zip(reference_neighbors, projected_neighbors)
    ]

    # Closest pair, relative to the median distance. Near 0 means two organs collapse.
    projected_pairs = upper_triangle(projected_distances)
    closest_pair_ratio = projected_pairs.min() / np.median(projected_pairs)

    return {
        "spearman_distance_correlation": float(rank_correlation.statistic),
        "shared_3_nearest_neighbors": float(np.mean(shared_neighbor_fractions)),
        "closest_pair_over_median_distance": float(closest_pair_ratio),
    }


def closest_pair(distances: np.ndarray, organ_names: list[str]) -> str:
    distances_without_self = distances + np.diag(np.full(distances.shape[0], np.inf))
    first_index, second_index = np.unravel_index(np.argmin(distances_without_self), distances.shape)

    return f"{organ_names[first_index]} / {organ_names[second_index]}"


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------


def plot_maps(
    maps_by_space: dict[str, np.ndarray],
    organ_table: pd.DataFrame,
    hue_palette: dict[str, tuple],
    output_path: Path,
) -> None:
    """One 2D MDS map for each space. The circles are colored by dataset."""
    figure, axes = plt.subplots(1, len(maps_by_space), figsize=(7 * len(maps_by_space), 7))

    for axis, (space_name, map_points) in zip(axes, maps_by_space.items()):
        plot_table = organ_table.assign(map_x=map_points[:, 0], map_y=map_points[:, 1])

        sns.scatterplot(
            data=plot_table,
            x="map_x",
            y="map_y",
            hue="datasets",
            palette=hue_palette,
            s=90,
            edgecolor=CIRCLE_EDGE_COLOR,
            linewidth=1.2,
            ax=axis,
            legend=axis is axes[0],
        )

        for _row_index, organ_row in plot_table.iterrows():
            axis.annotate(
                organ_row["organ"],
                (organ_row["map_x"], organ_row["map_y"]),
                xytext=(5, 4),
                textcoords="offset points",
                fontsize=7,
                color="#222222",
            )

        axis.set_title(space_name)
        axis.set_xlabel("MDS 1")
        axis.set_ylabel("MDS 2")

    sns.move_legend(axes[0], "lower left", title="Dataset", fontsize=8)
    figure.suptitle("Organ names: 2D maps of each embedding space (MDS, aligned to the 1024-d map)")
    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def plot_distance_heatmaps(
    distances_by_space: dict[str, np.ndarray],
    organ_names: list[str],
    output_path: Path,
) -> None:
    """Distance matrices, each divided by its maximum, in one shared organ order."""
    reference_distances = next(iter(distances_by_space.values()))
    cluster_tree = linkage(upper_triangle(reference_distances), method="average")
    organ_order = leaves_list(cluster_tree)
    ordered_names = [organ_names[index] for index in organ_order]

    figure, axes = plt.subplots(
        1, len(distances_by_space), figsize=(8 * len(distances_by_space), 8)
    )

    for axis, (space_name, distances) in zip(axes, distances_by_space.items()):
        normalized_distances = distances / distances.max()
        ordered_distances = normalized_distances[np.ix_(organ_order, organ_order)]

        sns.heatmap(
            pd.DataFrame(ordered_distances, index=ordered_names, columns=ordered_names),
            cmap="rocket",
            vmin=0.0,
            vmax=1.0,
            square=True,
            cbar_kws={"shrink": 0.6, "label": "distance / max distance"},
            ax=axis,
        )

        axis.set_title(space_name)
        axis.tick_params(labelsize=6)

    figure.suptitle("Pairwise distances (organ order from clustering of the 1024-d space)")
    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def plot_shepard(
    reference_distances: np.ndarray,
    projected_distances_by_space: dict[str, np.ndarray],
    metrics_by_space: dict[str, dict[str, float]],
    output_path: Path,
) -> None:
    """Scatter of each organ pair: distance in 1024-d against distance in the projected space."""
    reference_pairs = upper_triangle(reference_distances)
    num_panels = len(projected_distances_by_space)

    figure, axes = plt.subplots(1, num_panels, figsize=(6 * num_panels, 5.5))

    for axis, (space_name, distances) in zip(axes, projected_distances_by_space.items()):
        projected_pairs = upper_triangle(distances)

        sns.scatterplot(
            x=reference_pairs / reference_pairs.max(),
            y=projected_pairs / projected_pairs.max(),
            s=28,
            color="#7fa7c9",
            edgecolor=CIRCLE_EDGE_COLOR,
            linewidth=0.8,
            alpha=0.85,
            ax=axis,
        )

        space_metrics = metrics_by_space[space_name]
        axis.set_title(
            f"{space_name}\n"
            f"Spearman = {space_metrics['spearman_distance_correlation']:.2f}, "
            f"shared 3-NN = {space_metrics['shared_3_nearest_neighbors']:.2f}"
        )
        axis.set_xlabel("distance in Qwen3 1024-d / max")
        axis.set_ylabel("distance in projected space / max")

    figure.suptitle("Each circle is one organ pair")
    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    argument_parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    argument_parser.add_argument("--projected-dim", type=int, default=4)
    argument_parser.add_argument("--output-dir", type=Path, default=None)
    arguments = argument_parser.parse_args()

    projected_dim: int = arguments.projected_dim
    default_output_dir = Path("output/v2/organ_embeddings") / f"dim_{projected_dim}"
    output_dir: Path = arguments.output_dir or default_output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid", context="paper")

    # 1. Embed the organ names.
    organ_table = collect_organs()
    organ_names = organ_table["organ"].tolist()

    text_embeddings = embed_organ_names(organ_names)
    torch.save(dict(zip(organ_names, text_embeddings)), output_dir / "organ_embeddings_qwen3.pt")

    # 2. Project to 4 dimensions.
    pca_embeddings, pca_kept_variance = pca_projection(text_embeddings, projected_dim)
    random_embeddings = random_linear_projection(text_embeddings, projected_dim, seed=0)

    reference_space = "Qwen3 1024-d"
    pca_space = f"PCA {projected_dim}-d ({pca_kept_variance:.0%} of variance)"
    random_space = f"Random linear {projected_dim}-d (seed 0)"

    distances_by_space = {
        reference_space: pairwise_distances(text_embeddings),
        pca_space: pairwise_distances(pca_embeddings),
        random_space: pairwise_distances(random_embeddings),
    }
    reference_distances = distances_by_space[reference_space]

    # 3. Metrics. The random projection is averaged over many seeds.
    metrics_by_space = {
        space_name: compare_spaces(reference_distances, distances)
        for space_name, distances in distances_by_space.items()
    }

    random_seed_metrics = pd.DataFrame(
        [
            compare_spaces(
                reference_distances,
                pairwise_distances(random_linear_projection(text_embeddings, projected_dim, seed)),
            )
            for seed in range(NUM_RANDOM_SEEDS)
        ]
    )

    metrics_table = pd.DataFrame(metrics_by_space).T
    metrics_table.loc[f"Random linear {projected_dim}-d (mean of {NUM_RANDOM_SEEDS} seeds)"] = (
        random_seed_metrics.mean()
    )
    metrics_table.loc[f"Random linear {projected_dim}-d (std of {NUM_RANDOM_SEEDS} seeds)"] = (
        random_seed_metrics.std()
    )
    metrics_table["closest_pair"] = [
        closest_pair(distances_by_space[name], organ_names) if name in distances_by_space else ""
        for name in metrics_table.index
    ]
    metrics_table.to_csv(output_dir / "projection_metrics.csv")

    # 4. Plots.
    dataset_groups = sorted(organ_table["datasets"].unique())
    hue_palette = dict(zip(dataset_groups, sns.color_palette("colorblind", len(dataset_groups))))

    reference_map = classical_mds(reference_distances)
    maps_by_space = {
        space_name: align_to_reference(classical_mds(distances), reference_map)
        for space_name, distances in distances_by_space.items()
    }

    plot_maps(maps_by_space, organ_table, hue_palette, output_dir / "organ_embedding_maps.png")
    plot_distance_heatmaps(
        distances_by_space, organ_names, output_dir / "organ_distance_heatmaps.png"
    )

    projected_distances_by_space = {
        space_name: distances
        for space_name, distances in distances_by_space.items()
        if space_name != reference_space
    }
    plot_shepard(
        reference_distances,
        projected_distances_by_space,
        metrics_by_space,
        output_dir / "organ_distance_shepard.png",
    )

    with pd.option_context("display.width", 200, "display.precision", 3):
        print(metrics_table)
    print(f"Wrote the figures and metrics to {output_dir}")


if __name__ == "__main__":
    main()
