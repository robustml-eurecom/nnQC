"""Datasets and transforms for nnQC v2 (3D).

Each task is a folder with ``imagesTr/`` and ``labelsTr/`` (MSD layout). The
transforms crop the volume to the foreground of the label, then resize the crop
to a fixed ``patch_size``. All the transforms are deterministic, thus each
volume is preprocessed once and cached in memory.
"""

from __future__ import annotations

import os
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from monai.data import CacheDataset, DataLoader
from monai.transforms import (
    Compose,
    CropForegroundd,
    EnsureChannelFirstd,
    EnsureTyped,
    LoadImaged,
    Orientationd,
    Resized,
    ScaleIntensityRanged,
    ScaleIntensityRangePercentilesd,
)

DEFAULT_DATA_ROOT = "/lustre/fswork/projects/rech/rpv/uxl51vf/PanQC/datasets"


@dataclass(frozen=True)
class DataSource:
    """One folder in MSD layout (``imagesTr/``, ``labelsTr/``) under the data root.

    ``label_suffix`` is added to the image file stem to get the label file name (ACDC uses ``_gt``).
    """

    folder: str
    image_glob: str
    label_suffix: str = ""


@dataclass(frozen=True)
class TaskSpec:
    """Where the data of one task is, and how to preprocess it.

    ``num_classes`` includes the background. All the sources of a task use the same labels.
    """

    sources: tuple[DataSource, ...]
    modality: str
    num_classes: int
    patch_size: tuple[int, int, int]
    crop_margin: tuple[int, int, int]
    organ_names: tuple[str, ...]
    image_channel: int | None = None


TASKS: dict[str, TaskSpec] = {
    "spleen": TaskSpec(
        sources=(DataSource("Task09_Spleen", "spleen_*.nii.gz"),),
        modality="ct",
        num_classes=2,
        patch_size=(128, 128, 64),
        crop_margin=(16, 16, 4),
        organ_names=("spleen",),
    ),
    "prostate": TaskSpec(
        # MSD prostate (expert labels), and ProstateX from PI-CAI (AI-derived zonal labels,
        # HeviAI23), converted by scripts/v2/jz/prepare_prostatex.py. Both: 1 = PZ, 2 = TZ.
        sources=(
            DataSource("Task05_Prostate", "prostate_*.nii.gz"),
            DataSource("ProstateX_PICAI", "prostatex_*.nii.gz"),
        ),
        modality="mri",
        num_classes=3,
        patch_size=(128, 128, 32),
        crop_margin=(16, 16, 2),
        organ_names=("prostate peripheral zone", "prostate transition zone"),
        image_channel=0,  # T2. MSD channel 1 is ADC. ProstateX has only T2.
    ),
    # ProstateX alone (PI-CAI, AI-derived HeviAI23 zonal labels), same preprocessing as prostate.
    "prostatex": TaskSpec(
        sources=(DataSource("ProstateX_PICAI", "prostatex_*.nii.gz"),),
        modality="mri",
        num_classes=3,
        patch_size=(128, 128, 32),
        crop_margin=(16, 16, 2),
        organ_names=("prostate peripheral zone", "prostate transition zone"),
        image_channel=0,
    ),
    "cardiac": TaskSpec(
        sources=(DataSource("ACDC", "patient*_frame[0-9][0-9].nii.gz", label_suffix="_gt"),),
        modality="mri",
        num_classes=4,
        patch_size=(128, 128, 16),
        crop_margin=(16, 16, 1),
        organ_names=("right ventricle", "left ventricle myocardium", "left ventricle"),
    ),
}


# ---------------------------------------------------------------------------
# File discovery and split
# ---------------------------------------------------------------------------


def _file_stem(path: Path) -> str:
    return path.name.removesuffix(".gz").removesuffix(".nii")


def _patient_of(case_name: str) -> str:
    """Group the cases of one patient so that they stay in the same split.

    ACDC: ``patient001_frame01`` -> ``patient001``. ProstateX: ``prostatex_<patient>_<study>``
    -> ``prostatex_<patient>``. Other tasks: one case for each patient.
    """
    if "_frame" in case_name:
        return case_name.split("_frame")[0]

    if case_name.startswith("prostatex_"):
        return case_name.rsplit("_", 1)[0]

    return case_name


def find_cases(task_name: str, data_root: str | Path | None = None) -> list[dict[str, str]]:
    """Return ``[{"name", "image", "label"}, ...]`` for each image that has a label."""
    task = TASKS[task_name]
    root = Path(data_root or os.environ.get("NNQC_DATA_ROOT", DEFAULT_DATA_ROOT))

    cases = []

    for source in task.sources:
        source_folder = root / source.folder
        source_cases = []

        for image_path in sorted((source_folder / "imagesTr").glob(source.image_glob)):
            if image_path.name.startswith("._"):
                continue

            case_name = _file_stem(image_path)
            label_path = source_folder / "labelsTr" / f"{case_name}{source.label_suffix}.nii.gz"

            if label_path.is_file():
                source_cases.append(
                    {"name": case_name, "image": str(image_path), "label": str(label_path)}
                )

        if not source_cases:
            raise FileNotFoundError(
                f"No image-label pairs for task {task_name!r} in {source_folder}."
            )

        cases.extend(source_cases)

    return cases


def split_cases(
    cases: Sequence[dict[str, str]], validation_fraction: float = 0.2, seed: int = 0
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Split by patient, with a fixed seed, so that the split is the same in each job."""
    patients = sorted({_patient_of(case["name"]) for case in cases})
    random.Random(seed).shuffle(patients)

    num_validation_patients = max(1, round(len(patients) * validation_fraction))
    validation_patients = set(patients[:num_validation_patients])

    training_cases = [
        case for case in cases if _patient_of(case["name"]) not in validation_patients
    ]
    validation_cases = [case for case in cases if _patient_of(case["name"]) in validation_patients]

    return training_cases, validation_cases


# ---------------------------------------------------------------------------
# Transforms
# ---------------------------------------------------------------------------


class SelectImageChannel:
    """Keep one channel of a multi-channel image (for example T2 of MSD prostate)."""

    def __init__(self, channel: int) -> None:
        self.channel = channel

    def __call__(self, data: dict) -> dict:
        data = dict(data)
        data["image"] = data["image"][self.channel : self.channel + 1]
        return data


def build_transforms(task_name: str) -> Compose:
    """Load, reorient, scale the intensity to [0, 1], crop to the label and resize."""
    task = TASKS[task_name]

    transforms = [
        LoadImaged(keys=["image", "label"], image_only=True),
        EnsureChannelFirstd(keys=["image", "label"]),
    ]

    if task.image_channel is not None:
        transforms.append(SelectImageChannel(task.image_channel))

    transforms.append(Orientationd(keys=["image", "label"], axcodes="RAS"))

    # MAISI preprocessing: CT from [-1000, 1000] HU, MRI from percentiles 0 to 99.5.
    if task.modality == "ct":
        transforms.append(
            ScaleIntensityRanged(
                keys="image", a_min=-1000, a_max=1000, b_min=0.0, b_max=1.0, clip=True
            )
        )
    else:
        transforms.append(
            ScaleIntensityRangePercentilesd(
                keys="image", lower=0, upper=99.5, b_min=0.0, b_max=1.0, clip=True
            )
        )

    transforms += [
        CropForegroundd(
            keys=["image", "label"],
            source_key="label",
            margin=task.crop_margin,
            allow_smaller=True,
        ),
        Resized(keys="image", spatial_size=task.patch_size, mode="trilinear"),
        Resized(keys="label", spatial_size=task.patch_size, mode="nearest"),
        EnsureTyped(keys="image", dtype=torch.float32),
        EnsureTyped(keys="label", dtype=torch.long),
    ]

    return Compose(transforms)


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------


def build_datasets(
    task_name: str,
    data_root: str | Path | None = None,
    num_workers: int = 8,
    max_cases: int | None = None,
) -> tuple[CacheDataset, CacheDataset, list[dict[str, str]], list[dict[str, str]]]:
    """Preprocess and cache all the volumes once. Return the two datasets and the two case lists."""
    cases = find_cases(task_name, data_root)

    if max_cases is not None:
        cases = cases[:max_cases]

    training_cases, validation_cases = split_cases(cases)
    transforms = build_transforms(task_name)

    training_dataset = CacheDataset(
        training_cases, transform=transforms, cache_rate=1.0, num_workers=num_workers
    )
    validation_dataset = CacheDataset(
        validation_cases, transform=transforms, cache_rate=1.0, num_workers=num_workers
    )

    return training_dataset, validation_dataset, training_cases, validation_cases


def build_loaders(
    training_dataset: CacheDataset, validation_dataset: CacheDataset, batch_size: int
) -> tuple[DataLoader, DataLoader]:
    """Shuffled training batches, and validation one case at a time.

    The data is already in memory, thus the loaders need no worker processes.
    """
    training_loader = DataLoader(
        training_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=len(training_dataset) > batch_size,
        num_workers=0,
    )
    validation_loader = DataLoader(validation_dataset, batch_size=1, shuffle=False, num_workers=0)

    return training_loader, validation_loader
