"""Convert the 50 labeled CT cases of FLARE22 to the MSD layout of nnQC v2.

Source: ``FLARE22Train.zip`` of the MICCAI FLARE22 challenge (Zenodo record 7860267, about
1.5 GB, md5 f6b1a257deb8ad98eb901328b0762cc4). Research use only: the CT images come from the
Medical Segmentation Decathlon, the organ labels from AbdomenCT-1K.

The zip holds ``FLARE22Train/images/FLARE22_Tr_<id>_0000.nii.gz`` and
``FLARE22Train/labels/FLARE22_Tr_<id>.nii.gz`` (13 organs, 1 = liver, 3 = spleen). The labels
stay as they are: ``data.TEST_SETS["flare"]`` keeps the organ of each task.

Output::

    <output-dir>/imagesTr/flare22_<id>.nii.gz
    <output-dir>/labelsTr/flare22_<id>.nii.gz

Run it once on a Jean Zay login node::

    curl -L -o $SCRATCH/tmp/FLARE22Train.zip \\
        "https://zenodo.org/records/7860267/files/FLARE22Train.zip?download=1"
    python scripts/v2/jz/prepare_flare22.py --zip $SCRATCH/tmp/FLARE22Train.zip \\
        --output-dir $WORK/PanQC/datasets/FLARE22
"""

from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from pathlib import Path


def case_id_of(member_name: str) -> str:
    """``FLARE22Train/images/FLARE22_Tr_0007_0000.nii.gz`` -> ``0007``."""
    file_name = Path(member_name).name
    return file_name.removeprefix("FLARE22_Tr_").split("_")[0].removesuffix(".nii.gz")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--zip", type=Path, required=True, help="FLARE22Train.zip")
    parser.add_argument("--output-dir", type=Path, required=True)
    arguments = parser.parse_args()

    image_folder = arguments.output_dir / "imagesTr"
    label_folder = arguments.output_dir / "labelsTr"
    image_folder.mkdir(parents=True, exist_ok=True)
    label_folder.mkdir(parents=True, exist_ok=True)

    case_ids = []

    with zipfile.ZipFile(arguments.zip) as archive:
        for member in archive.infolist():
            if not member.filename.endswith(".nii.gz"):
                continue

            if "/images/" in member.filename:
                output_folder = image_folder
            elif "/labels/" in member.filename:
                output_folder = label_folder
            else:
                continue

            case_id = case_id_of(member.filename)
            output_path = output_folder / f"flare22_{case_id}.nii.gz"

            with archive.open(member) as source_file, open(output_path, "wb") as output_file:
                shutil.copyfileobj(source_file, output_file)

            if output_folder == label_folder:
                case_ids.append(case_id)

    case_ids.sort()

    dataset_description = {
        "name": "FLARE22 (50 labeled CT cases)",
        "source": "https://zenodo.org/records/7860267",
        "license": "research use only (images from MSD, labels from AbdomenCT-1K)",
        "modality": {"0": "CT"},
        "labels": {"0": "background", "1": "liver", "3": "spleen"},
        "note": "The labels keep the 13 FLARE22 organs. nnQC v2 uses 1 (liver) and 3 (spleen).",
        "numTraining": len(case_ids),
        "training": [
            {
                "image": f"./imagesTr/flare22_{case_id}.nii.gz",
                "label": f"./labelsTr/flare22_{case_id}.nii.gz",
            }
            for case_id in case_ids
        ],
    }

    with open(arguments.output_dir / "dataset.json", "w") as description_file:
        json.dump(dataset_description, description_file, indent=2)

    print(f"[prepare_flare22] {len(case_ids)} cases in {arguments.output_dir}")


if __name__ == "__main__":
    main()
