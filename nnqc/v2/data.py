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
from monai.data import CacheDataset, DataLoader, Dataset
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
from tqdm import tqdm

DEFAULT_DATA_ROOT = "/lustre/fswork/projects/rech/rpv/uxl51vf/PanQC/datasets"


@dataclass(frozen=True)
class DataSource:
    """One folder in MSD layout (``imagesTr/``, ``labelsTr/``) under the data root.

    ``label_suffix`` is added to the image file stem to get the label file name (ACDC uses ``_gt``).
    ``splits`` are the folder suffixes to read: ``("Tr", "Ts")`` also reads ``imagesTs/`` and
    ``labelsTs/`` (when the test labels are public).
    ``label_map`` gives the task label of each source label value, for example ``((6, 1),)`` for
    the liver of AMOS. The values that are not in the map become background. ``None`` keeps the
    labels as they are.
    ``excluded_cases`` are case names to leave out, for example cases without the organ of the
    task (an empty label gives an empty crop).
    ``modality`` and ``image_channel`` replace the values of the task for this source (a task with
    CT and MRI sources). ``None`` uses the values of the task.
    """

    folder: str
    image_glob: str
    label_suffix: str = ""
    splits: tuple[str, ...] = ("Tr",)
    label_map: tuple[tuple[int, int], ...] | None = None
    excluded_cases: tuple[str, ...] = ()
    modality: str | None = None
    image_channel: int | None = None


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


# The 50 FLARE22 scans are MSD pancreas scans. These MSD pancreas cases have the shape and spacing
# of a FLARE22 scan (2 of them by chance), thus they stay out of training: FLARE22 is a test set.
PANCREAS_CASES_IN_FLARE22 = (
    "pancreas_001", "pancreas_004", "pancreas_006", "pancreas_015", "pancreas_016",
    "pancreas_021", "pancreas_024", "pancreas_029", "pancreas_049", "pancreas_055",
    "pancreas_056", "pancreas_067", "pancreas_089", "pancreas_091", "pancreas_094",
    "pancreas_095", "pancreas_096", "pancreas_100", "pancreas_101", "pancreas_102",
    "pancreas_104", "pancreas_105", "pancreas_107", "pancreas_109", "pancreas_119",
    "pancreas_120", "pancreas_125", "pancreas_175", "pancreas_224", "pancreas_227",
    "pancreas_231", "pancreas_241", "pancreas_242", "pancreas_244", "pancreas_246",
    "pancreas_253", "pancreas_254", "pancreas_256", "pancreas_258", "pancreas_264",
    "pancreas_278", "pancreas_286", "pancreas_287", "pancreas_292", "pancreas_300",
    "pancreas_302", "pancreas_303", "pancreas_304", "pancreas_308", "pancreas_309",
    "pancreas_311", "pancreas_313",
)  # fmt: skip

# The shared label space of the multi_organ task (0 = background).
MULTI_ORGAN_NAMES = (
    "spleen",
    "liver",
    "pancreas",
    "prostate peripheral zone",
    "prostate transition zone",
    "right ventricle",
    "left ventricle myocardium",
    "left ventricle",
)

TASKS: dict[str, TaskSpec] = {
    "spleen": TaskSpec(
        sources=(DataSource("Task09_Spleen", "spleen_*.nii.gz"),),
        modality="ct",
        num_classes=2,
        patch_size=(128, 128, 64),
        crop_margin=(16, 16, 4),
        organ_names=("spleen",),
    ),
    "spleen_amos": TaskSpec(
        # MSD spleen and AMOS CT (1 = spleen in both), with the public test labels of both.
        # The task "spleen" stays MSD only, so that the splits of its runs do not change.
        sources=(
            DataSource("Task09_Spleen", "spleen_*.nii.gz", splits=("Tr", "Ts")),
            DataSource(
                "AMOS22_CT",
                "amos_*.nii.gz",
                splits=("Tr", "Ts"),
                label_map=((1, 1),),
                excluded_cases=("amos_0057", "amos_0115"),  # no spleen
            ),
        ),
        modality="ct",
        num_classes=2,
        patch_size=(128, 128, 64),
        crop_margin=(16, 16, 4),
        organ_names=("spleen",),
    ),
    "prostate": TaskSpec(
        # MSD prostate (expert labels), and ProstateX from PI-CAI (AI-derived zonal labels,
        # HeviAI23), converted by scripts/v2/jz/prepare_picai.py. Both: 1 = PZ, 2 = TZ.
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
    "cardiac": TaskSpec(
        sources=(DataSource("ACDC", "patient*_frame[0-9][0-9].nii.gz", label_suffix="_gt"),),
        modality="mri",
        num_classes=4,
        patch_size=(128, 128, 16),
        crop_margin=(16, 16, 1),
        organ_names=("right ventricle", "left ventricle myocardium", "left ventricle"),
    ),
    "liver": TaskSpec(
        # MSD liver (1 = liver, 2 = tumor inside the liver) and AMOS CT (6 = liver). The public
        # test labels of both are used for training too.
        sources=(
            DataSource(
                "Task03_Liver",
                "liver_*.nii.gz",
                splits=("Tr", "Ts"),
                label_map=((1, 1), (2, 1)),
            ),
            DataSource(
                "AMOS22_CT",
                "amos_*.nii.gz",
                splits=("Tr", "Ts"),
                label_map=((6, 1),),
            ),
        ),
        modality="ct",
        num_classes=2,
        patch_size=(128, 128, 64),
        crop_margin=(16, 16, 4),
        organ_names=("liver",),
    ),
    "multi_organ": TaskSpec(
        # One model for all organs: CT abdomen, MRI prostate and MRI heart. Each source maps its
        # labels into MULTI_ORGAN_NAMES. A case has only the organs of its source.
        sources=(
            DataSource(
                "Task09_Spleen",
                "spleen_*.nii.gz",
                splits=("Tr", "Ts"),
                label_map=((1, 1),),
                modality="ct",
            ),
            DataSource(
                "Task07_Pancreas",
                "pancreas_*.nii.gz",
                splits=("Tr", "Ts"),
                label_map=((1, 3), (2, 3)),  # tumor merged into the pancreas
                excluded_cases=PANCREAS_CASES_IN_FLARE22,
                modality="ct",
            ),
            DataSource(
                "AMOS22_CT",
                "amos_*.nii.gz",
                splits=("Tr", "Ts"),
                label_map=((1, 1), (6, 2), (10, 3)),  # spleen, liver, pancreas
                modality="ct",
            ),
            DataSource(
                "Task05_Prostate",
                "prostate_*.nii.gz",
                label_map=((1, 4), (2, 5)),
                modality="mri",
                image_channel=0,  # T2
            ),
            DataSource(
                "ProstateX_PICAI",
                "prostatex_*.nii.gz",
                label_map=((1, 4), (2, 5)),
                modality="mri",
            ),
            DataSource(
                "ACDC",
                "patient*_frame[0-9][0-9].nii.gz",
                label_suffix="_gt",
                label_map=((1, 6), (2, 7), (3, 8)),
                modality="mri",
            ),
        ),
        modality="ct",
        num_classes=1 + len(MULTI_ORGAN_NAMES),
        patch_size=(128, 128, 32),
        crop_margin=(16, 16, 2),
        organ_names=MULTI_ORGAN_NAMES,
    ),
}


# External test sets, never used in training: {test set: {task: source}}. A test set uses the
# preprocessing of the task, and the label map of its source for that task.
# picai: the PI-CAI cases that are not ProstateX, with AI-derived zonal labels (HeviAI23),
# converted by scripts/v2/jz/prepare_picai.py --subset others.
# flare: the 50 labeled CT cases of FLARE22 (1 = liver, 3 = spleen), converted by
# scripts/v2/jz/prepare_flare22.py.
TEST_SETS: dict[str, dict[str, DataSource]] = {
    "picai": {
        "prostate": DataSource("PICAI_test", "picai_*.nii.gz"),
        "multi_organ": DataSource(
            "PICAI_test", "picai_*.nii.gz", label_map=((1, 4), (2, 5)), modality="mri"
        ),
    },
    "flare": {
        "liver": DataSource("FLARE22", "flare22_*.nii.gz", label_map=((1, 1),)),
        "spleen_amos": DataSource("FLARE22", "flare22_*.nii.gz", label_map=((3, 1),)),
        "spleen": DataSource("FLARE22", "flare22_*.nii.gz", label_map=((3, 1),)),
        "multi_organ": DataSource(
            "FLARE22",
            "flare22_*.nii.gz",
            label_map=((3, 1), (1, 2), (4, 3)),  # spleen, liver, pancreas
            modality="ct",
        ),
    },
}


def organ_names_of_source(task_name: str, source: DataSource) -> tuple[str, ...]:
    """The organs that the labels of one source can hold: the targets of its label map, or all the
    organs of the task."""
    task = TASKS[task_name]

    if source.label_map is None:
        return task.organ_names

    task_values = sorted({task_value for _source_value, task_value in source.label_map})
    return tuple(task.organ_names[task_value - 1] for task_value in task_values)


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


def find_source_cases(source: DataSource, data_root: str | Path | None = None) -> list[dict]:
    """Return ``[{"name", "image", "label", "source"}, ...]`` for each image with a label."""
    root = Path(data_root or os.environ.get("NNQC_DATA_ROOT", DEFAULT_DATA_ROOT))
    source_folder = root / source.folder

    cases = []

    for split in source.splits:
        image_folder = source_folder / f"images{split}"
        label_folder = source_folder / f"labels{split}"

        for image_path in sorted(image_folder.glob(source.image_glob)):
            if image_path.name.startswith("._"):
                continue

            case_name = _file_stem(image_path)
            if case_name in source.excluded_cases:
                continue

            label_path = label_folder / f"{case_name}{source.label_suffix}.nii.gz"

            if label_path.is_file():
                cases.append(
                    {
                        "name": case_name,
                        "image": str(image_path),
                        "label": str(label_path),
                        "source": source.folder,
                    }
                )

    if not cases:
        raise FileNotFoundError(f"No image-label pairs in {source_folder}.")

    return cases


def find_cases(task_name: str, data_root: str | Path | None = None) -> list[dict[str, str]]:
    """All the cases of all the sources of a task (training and validation)."""
    cases = []

    for source in TASKS[task_name].sources:
        cases.extend(find_source_cases(source, data_root))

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


class MapSourceLabels:
    """Give the labels of each source the values of the task (``DataSource.label_map``).

    It reads the ``source`` key of the case (the key stays: the organ-name experts use it). The
    sources without a map keep their labels.
    """

    def __init__(self, sources: Sequence[DataSource]) -> None:
        self.label_map_of_source = {
            source.folder: source.label_map for source in sources if source.label_map is not None
        }

    def __call__(self, data: dict) -> dict:
        data = dict(data)
        source_folder = data.get("source")
        label_map = self.label_map_of_source.get(source_folder)

        if label_map is None:
            return data

        source_label = data["label"]
        task_label = source_label.clone()  # keeps the MetaTensor metadata
        task_label.zero_()

        for source_value, task_value in label_map:
            task_label[source_label == source_value] = task_value

        data["label"] = task_label
        return data


class PreprocessImageBySource:
    """Select the image channel and scale the intensity to [0, 1], with the values of the source.

    MAISI preprocessing: CT from [-1000, 1000] HU, MRI from the percentiles 0 to 99.5.
    """

    def __init__(self, task: TaskSpec, sources: Sequence[DataSource]) -> None:
        self.task = task
        self.source_of_folder = {source.folder: source for source in sources}

        self.scale_ct = ScaleIntensityRanged(
            keys="image", a_min=-1000, a_max=1000, b_min=0.0, b_max=1.0, clip=True
        )
        self.scale_mri = ScaleIntensityRangePercentilesd(
            keys="image", lower=0, upper=99.5, b_min=0.0, b_max=1.0, clip=True
        )

    def __call__(self, data: dict) -> dict:
        data = dict(data)
        source = self.source_of_folder.get(data.get("source"))

        modality = self.task.modality
        image_channel = self.task.image_channel

        if source is not None:
            modality = source.modality or modality
            if source.image_channel is not None:
                image_channel = source.image_channel

        if image_channel is not None:
            data["image"] = data["image"][image_channel : image_channel + 1]

        if modality == "ct":
            return self.scale_ct(data)

        return self.scale_mri(data)


def build_transforms(task_name: str, extra_sources: Sequence[DataSource] = ()) -> Compose:
    """Load, map the labels, reorient, scale the intensity to [0, 1], crop to the label, resize.

    ``extra_sources`` are the sources that are not in the task, for example a test set, so that
    their label maps are applied too.
    """
    task = TASKS[task_name]

    all_sources = [*task.sources, *extra_sources]

    transforms = [
        LoadImaged(keys=["image", "label"], image_only=True),
        EnsureChannelFirstd(keys=["image", "label"]),
        MapSourceLabels(all_sources),
        PreprocessImageBySource(task, all_sources),
        Orientationd(keys=["image", "label"], axcodes="RAS"),
    ]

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


def cache_cases(cases: Sequence[dict], transforms: Compose, num_workers: int = 0) -> Dataset:
    """Preprocess each case once and keep the result in memory.

    With ``num_workers`` 0 or 1, the cases are preprocessed one after the other in the main
    thread. On Jean Zay, the thread pool of MONAI ``CacheDataset`` kept about one full-size scan
    for each case in memory, and the jobs with large CT scans (MSD liver, AMOS) ran out of memory.
    In the main thread the memory stays flat.
    """
    if num_workers > 1:
        return CacheDataset(cases, transform=transforms, cache_rate=1.0, num_workers=num_workers)

    preprocessed_cases = [
        transforms(case) for case in tqdm(cases, desc="Preprocessing", unit="case", mininterval=30)
    ]

    return Dataset(preprocessed_cases)


def build_datasets(
    task_name: str,
    data_root: str | Path | None = None,
    num_workers: int = 0,
    max_cases: int | None = None,
) -> tuple[Dataset, Dataset, list[dict[str, str]], list[dict[str, str]]]:
    """Preprocess and cache all the volumes once. Return the two datasets and the two case lists."""
    cases = find_cases(task_name, data_root)

    if max_cases is not None:
        cases = cases[:max_cases]

    training_cases, validation_cases = split_cases(cases)
    transforms = build_transforms(task_name)

    training_dataset = cache_cases(training_cases, transforms, num_workers)
    validation_dataset = cache_cases(validation_cases, transforms, num_workers)

    return training_dataset, validation_dataset, training_cases, validation_cases


def build_loaders(
    training_dataset: Dataset, validation_dataset: Dataset, batch_size: int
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
