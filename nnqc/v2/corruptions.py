"""Synthetic 3D corruptions of segmentation masks, on the GPU.

The diffusion model learns to recover the true mask from a corrupted candidate.
These corruptions imitate common segmentation errors:

- ``erode`` / ``dilate``: under- or over-segmentation of one class;
- ``cut``: a missing part (an ellipsoid set to background);
- ``blob``: a false positive (an ellipsoid of a class near the organ);
- ``shift``: a class displaced by a few voxels;
- ``swap``: two classes exchanged inside a region (multi-class tasks);
- ``drop_slices``: some z-slices of the foreground set to background.

All functions take and return label maps ``[x, y, z]`` (long) for one volume.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

CORRUPTION_NAMES = ("erode", "dilate", "cut", "blob", "shift", "swap", "drop_slices")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _random_int(low: int, high: int, generator: torch.Generator) -> int:
    """Uniform integer in [low, high]."""
    return int(torch.randint(low, high + 1, (1,), generator=generator).item())


def _random_foreground_class(labels: torch.Tensor, generator: torch.Generator) -> int | None:
    present_classes = [int(c) for c in labels.unique().tolist() if c != 0]

    if not present_classes:
        return None

    return present_classes[_random_int(0, len(present_classes) - 1, generator)]


def _random_voxel_of(class_mask: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    voxel_coordinates = class_mask.nonzero()
    chosen_index = _random_int(0, voxel_coordinates.shape[0] - 1, generator)

    return voxel_coordinates[chosen_index]


def _ellipsoid(
    shape: torch.Size, center: torch.Tensor, radii: tuple[float, float, float]
) -> torch.Tensor:
    """Boolean ellipsoid of ``shape`` around ``center``."""
    axes = [torch.arange(size, device=center.device, dtype=torch.float32) for size in shape]
    grid_x, grid_y, grid_z = torch.meshgrid(*axes, indexing="ij")

    normalized_distance = (
        ((grid_x - center[0]) / radii[0]) ** 2
        + ((grid_y - center[1]) / radii[1]) ** 2
        + ((grid_z - center[2]) / radii[2]) ** 2
    )

    return normalized_distance <= 1.0


def _morphology(
    binary_mask: torch.Tensor, radius: int, z_radius: int, dilate: bool
) -> torch.Tensor:
    """Binary dilation or erosion with a box kernel, through max pooling."""
    kernel_size = (2 * radius + 1, 2 * radius + 1, 2 * z_radius + 1)
    padding = (radius, radius, z_radius)

    volume = binary_mask.float()[None, None]

    if dilate:
        result = F.max_pool3d(volume, kernel_size, stride=1, padding=padding)
    else:
        result = 1.0 - F.max_pool3d(1.0 - volume, kernel_size, stride=1, padding=padding)

    return result[0, 0] > 0.5


def _region_size(labels: torch.Tensor, severity: float) -> tuple[float, float, float]:
    """Ellipsoid radii as a fraction of the volume size, scaled by severity."""
    size_x, size_y, size_z = labels.shape
    fraction = 0.05 + 0.15 * severity

    return (size_x * fraction, size_y * fraction, max(1.0, size_z * fraction))


# ---------------------------------------------------------------------------
# Corruptions
# ---------------------------------------------------------------------------


def erode_or_dilate(
    labels: torch.Tensor, severity: float, generator: torch.Generator, dilate: bool
) -> torch.Tensor:
    target_class = _random_foreground_class(labels, generator)
    if target_class is None:
        return labels

    radius = _random_int(1, 1 + round(3 * severity), generator)
    z_radius = 1 if labels.shape[2] >= 32 else 0

    class_mask = labels == target_class
    changed_mask = _morphology(class_mask, radius, z_radius, dilate=dilate)

    corrupted = labels.clone()

    # A dilated class also grows into its neighbor classes (for example LV into myocardium).
    if dilate:
        corrupted[changed_mask & (labels != target_class)] = target_class
    else:
        corrupted[class_mask & ~changed_mask] = 0

    return corrupted


def cut(labels: torch.Tensor, severity: float, generator: torch.Generator) -> torch.Tensor:
    target_class = _random_foreground_class(labels, generator)
    if target_class is None:
        return labels

    center = _random_voxel_of(labels == target_class, generator)
    region = _ellipsoid(labels.shape, center, _region_size(labels, severity))

    corrupted = labels.clone()
    corrupted[region & (labels == target_class)] = 0

    return corrupted


def blob(labels: torch.Tensor, severity: float, generator: torch.Generator) -> torch.Tensor:
    target_class = _random_foreground_class(labels, generator)
    if target_class is None:
        return labels

    # Center the false positive on the border of the organ, so it touches it.
    class_mask = labels == target_class
    border = _morphology(class_mask, 2, 0, dilate=True) & ~class_mask
    if not border.any():
        return labels

    center = _random_voxel_of(border, generator)
    region = _ellipsoid(labels.shape, center, _region_size(labels, severity))

    # The false positive can cover background and other classes.
    corrupted = labels.clone()
    corrupted[region & (labels != target_class)] = target_class

    return corrupted


def shift(labels: torch.Tensor, severity: float, generator: torch.Generator) -> torch.Tensor:
    target_class = _random_foreground_class(labels, generator)
    if target_class is None:
        return labels

    max_offset = 1 + round(6 * severity)
    offsets = [_random_int(-max_offset, max_offset, generator) for _ in range(2)] + [0]

    if offsets[0] == 0 and offsets[1] == 0:
        offsets[0] = 1

    class_mask = labels == target_class
    shifted_mask = torch.roll(class_mask, shifts=offsets, dims=(0, 1, 2))

    corrupted = labels.clone()
    corrupted[class_mask] = 0
    corrupted[shifted_mask] = target_class

    return corrupted


def swap(labels: torch.Tensor, severity: float, generator: torch.Generator) -> torch.Tensor:
    present_classes = [int(c) for c in labels.unique().tolist() if c != 0]
    if len(present_classes) < 2:
        return erode_or_dilate(labels, severity, generator, dilate=False)

    first_class = present_classes[_random_int(0, len(present_classes) - 1, generator)]
    other_classes = [c for c in present_classes if c != first_class]
    second_class = other_classes[_random_int(0, len(other_classes) - 1, generator)]

    center = _random_voxel_of(labels == first_class, generator)
    region = _ellipsoid(labels.shape, center, _region_size(labels, severity))

    corrupted = labels.clone()
    corrupted[region & (labels == first_class)] = second_class
    corrupted[region & (labels == second_class)] = first_class

    return corrupted


def drop_slices(labels: torch.Tensor, severity: float, generator: torch.Generator) -> torch.Tensor:
    foreground_slices = (labels > 0).any(dim=(0, 1)).nonzero().flatten()
    if foreground_slices.numel() < 2:
        return labels

    max_dropped = max(1, round(foreground_slices.numel() * 0.3 * severity))
    num_dropped = _random_int(1, max_dropped, generator)

    first_position = _random_int(0, foreground_slices.numel() - num_dropped, generator)
    dropped_slices = foreground_slices[first_position : first_position + num_dropped]

    corrupted = labels.clone()
    corrupted[:, :, dropped_slices] = 0

    return corrupted


# ---------------------------------------------------------------------------
# Random corruption of a batch
# ---------------------------------------------------------------------------


def corrupt_labels(
    labels: torch.Tensor,
    generator: torch.Generator,
    clean_probability: float = 0.1,
    max_corruptions: int = 3,
    max_severity: float = 1.0,
) -> torch.Tensor:
    """Apply 1 to ``max_corruptions`` random corruptions to one label map [x, y, z].

    With probability ``clean_probability`` the mask stays unchanged, so the model
    also learns that a correct mask needs no change. Each severity is uniform in
    [0, ``max_severity``]. A value above 1 gives larger errors than the training.
    """
    if torch.rand(1, generator=generator).item() < clean_probability:
        return labels

    corrupted = labels
    num_corruptions = _random_int(1, max_corruptions, generator)

    for _ in range(num_corruptions):
        corruption_name = CORRUPTION_NAMES[_random_int(0, len(CORRUPTION_NAMES) - 1, generator)]
        severity = max_severity * float(torch.rand(1, generator=generator).item())

        if corruption_name == "erode":
            corrupted = erode_or_dilate(corrupted, severity, generator, dilate=False)
        elif corruption_name == "dilate":
            corrupted = erode_or_dilate(corrupted, severity, generator, dilate=True)
        elif corruption_name == "cut":
            corrupted = cut(corrupted, severity, generator)
        elif corruption_name == "blob":
            corrupted = blob(corrupted, severity, generator)
        elif corruption_name == "shift":
            corrupted = shift(corrupted, severity, generator)
        elif corruption_name == "swap":
            corrupted = swap(corrupted, severity, generator)
        else:
            corrupted = drop_slices(corrupted, severity, generator)

    return corrupted


def corrupt_batch(
    label_batch: torch.Tensor, generator: torch.Generator, clean_probability: float = 0.1
) -> torch.Tensor:
    """Corrupt each volume of a batch of label maps [batch, 1, x, y, z]."""
    corrupted_volumes = [
        corrupt_labels(volume[0], generator, clean_probability)[None] for volume in label_batch
    ]

    return torch.stack(corrupted_volumes)
