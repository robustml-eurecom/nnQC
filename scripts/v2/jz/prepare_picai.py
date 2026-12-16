"""Convert PI-CAI cases with zonal labels to the MSD layout of nnQC v2.

PI-CAI holds the scans as ``.mha`` (``picai_public_images_fold*/<patient>/``), and AI-derived
zonal labels as ``.nii.gz`` (``anatomical_delineations/zonal_pz_tz/AI/<model>/``).
``additional_resources/ProstateX-mapping.json`` gives the PI-CAI case of each ProstateX case.

Two subsets:

- ``prostatex``: the 328 ProstateX cases, for training (with MSD prostate).
- ``others``: all the other PI-CAI cases, as an external test set.

The zonal labels use the MSD convention: 1 = peripheral zone, 2 = transition zone (the label 1
is posterior to the label 2 in each case that we checked). Thus they need no remapping.

Output, readable by MONAI without ITK (prefix ``prostatex_`` or ``picai_``)::

    <output-dir>/imagesTr/<prefix><patient>_<study>.nii.gz   (T2-weighted)
    <output-dir>/labelsTr/<prefix><patient>_<study>.nii.gz   (0, 1, 2)

Run it once for each subset on a Jean Zay login node::

    module load arch/h100 pytorch-gpu/py3/2.8.0
    python scripts/v2/jz/prepare_picai.py --subset prostatex --picai-dir $WORK/picai_labels \\
        --output-dir $WORK/PanQC/datasets/ProstateX_PICAI
    python scripts/v2/jz/prepare_picai.py --subset others --picai-dir $WORK/picai_labels \\
        --output-dir $WORK/PanQC/datasets/PICAI_test
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk


def find_t2w_images(picai_dir: Path) -> dict[str, Path]:
    """Return {PI-CAI case ("<patient>_<study>"): T2-weighted image path}."""
    t2w_images = {}

    for image_path in sorted(picai_dir.glob("picai_public_images_fold*/*/*_t2w.mha")):
        case_name = image_path.name.removesuffix("_t2w.mha")
        t2w_images[case_name] = image_path

    return t2w_images


def label_on_image_grid(label: sitk.Image, image: sitk.Image) -> sitk.Image:
    """The label on the grid of the image. Resample (nearest neighbor) only if the grids differ."""
    same_grid = (
        label.GetSize() == image.GetSize()
        and np.allclose(label.GetSpacing(), image.GetSpacing(), atol=1e-3)
        and np.allclose(label.GetOrigin(), image.GetOrigin(), atol=1e-2)
        and np.allclose(label.GetDirection(), image.GetDirection(), atol=1e-3)
    )

    if same_grid:
        label.CopyInformation(image)
        return label

    return sitk.Resample(label, image, sitk.Transform(), sitk.sitkNearestNeighbor, 0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--subset", choices=["prostatex", "others"], required=True)
    parser.add_argument("--picai-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--label-model", default="HeviAI23", choices=["HeviAI23", "Yuan23"])
    arguments = parser.parse_args()

    mapping_path = arguments.picai_dir / "additional_resources" / "ProstateX-mapping.json"
    prostatex_cases = set(json.loads(mapping_path.read_text()).values())

    label_dir = (
        arguments.picai_dir
        / "anatomical_delineations"
        / "zonal_pz_tz"
        / "AI"
        / arguments.label_model
    )
    t2w_images = find_t2w_images(arguments.picai_dir)

    if arguments.subset == "prostatex":
        selected_cases = sorted(prostatex_cases)
        name_prefix = "prostatex_"
    else:
        selected_cases = sorted(set(t2w_images) - prostatex_cases)
        name_prefix = "picai_"

    image_output_dir = arguments.output_dir / "imagesTr"
    label_output_dir = arguments.output_dir / "labelsTr"
    image_output_dir.mkdir(parents=True, exist_ok=True)
    label_output_dir.mkdir(parents=True, exist_ok=True)

    num_written, num_resampled, skipped = 0, 0, []

    for picai_case in selected_cases:
        image_path = t2w_images.get(picai_case)
        label_path = label_dir / f"{picai_case}.nii.gz"

        if image_path is None or not label_path.is_file():
            skipped.append(f"{picai_case}: missing image or label")
            continue

        image = sitk.ReadImage(str(image_path))
        label = sitk.Cast(sitk.ReadImage(str(label_path)), sitk.sitkUInt8)

        resampled_label = label_on_image_grid(label, image)
        if resampled_label is not label:
            num_resampled += 1

        label_values = set(np.unique(sitk.GetArrayViewFromImage(resampled_label)).tolist())
        if not label_values <= {0, 1, 2} or label_values == {0}:
            skipped.append(f"{picai_case}: label values {sorted(label_values)}")
            continue

        output_name = f"{name_prefix}{picai_case}.nii.gz"
        sitk.WriteImage(image, str(image_output_dir / output_name), useCompression=True)
        sitk.WriteImage(resampled_label, str(label_output_dir / output_name), useCompression=True)
        num_written += 1

    # Where the data comes from, next to the data
    source_note = {
        "description": f"PI-CAI cases ({arguments.subset}), T2-weighted, AI-derived zonal labels.",
        "labels": {"0": "background", "1": "peripheral zone", "2": "transition zone"},
        "label_model": arguments.label_model,
        "picai_dir": str(arguments.picai_dir),
        "num_cases": num_written,
    }
    (arguments.output_dir / "dataset.json").write_text(json.dumps(source_note, indent=2))

    print(
        f"[picai] wrote {num_written} cases to {arguments.output_dir}"
        f" ({num_resampled} labels resampled, {len(skipped)} skipped)"
    )
    for reason in skipped:
        print(f"[picai] skipped {reason}")


if __name__ == "__main__":
    main()
