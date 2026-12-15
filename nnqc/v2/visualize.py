"""3D and slice views of masks for TensorBoard.

- ``side_by_side_mesh``: one surface mesh with the volumes next to each other
  (for example real | candidate | generated), for ``SummaryWriter.add_mesh``.
  TensorBoard shows it as an interactive 3D view in the MESH tab.
- ``render_surfaces``: the same surfaces as a static matplotlib figure, for the
  IMAGES tab (works also when the mesh plugin is slow).
- ``slice_panel``: the three middle planes with the class labels.
"""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402
from skimage.measure import marching_cubes  # noqa: E402

# One color for each foreground class (RGB, 0-255).
CLASS_COLORS = np.array(
    [
        [228, 26, 28],
        [55, 126, 184],
        [77, 175, 74],
        [152, 78, 163],
        [255, 127, 0],
    ],
    dtype=np.uint8,
)


def _class_surfaces(
    labels: np.ndarray, step_size: int = 2
) -> list[tuple[np.ndarray, np.ndarray, int]]:
    """Marching-cubes surface of each foreground class: ``[(vertices, faces, class), ...]``."""
    surfaces = []

    for class_index in sorted(int(c) for c in np.unique(labels) if c != 0):
        class_volume = np.pad((labels == class_index).astype(np.float32), 1)

        if class_volume.sum() < 8:
            continue

        vertices, faces, _normals, _values = marching_cubes(
            class_volume, level=0.5, step_size=step_size
        )
        surfaces.append((vertices - 1.0, faces, class_index))

    return surfaces


def side_by_side_mesh(
    label_volumes: Sequence[torch.Tensor], gap: int = 16
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Build one mesh with the volumes placed next to each other along x.

    Return ``(vertices [1, N, 3], colors [1, N, 3], faces [1, F, 3])`` for
    ``add_mesh``, or ``None`` if all the volumes are empty.
    """
    all_vertices, all_colors, all_faces = [], [], []
    num_vertices_so_far = 0
    x_offset = 0.0

    for label_volume in label_volumes:
        labels = label_volume.detach().cpu().numpy().astype(np.int64)

        for vertices, faces, class_index in _class_surfaces(labels):
            shifted_vertices = vertices + np.array([x_offset, 0.0, 0.0])
            class_color = CLASS_COLORS[(class_index - 1) % len(CLASS_COLORS)]

            all_vertices.append(shifted_vertices)
            all_colors.append(np.tile(class_color, (len(vertices), 1)))
            all_faces.append(faces + num_vertices_so_far)

            num_vertices_so_far += len(vertices)

        x_offset += labels.shape[0] + gap

    if not all_vertices:
        return None

    vertices = torch.as_tensor(np.concatenate(all_vertices), dtype=torch.float32)[None]
    colors = torch.as_tensor(np.concatenate(all_colors), dtype=torch.uint8)[None]
    faces = torch.as_tensor(np.concatenate(all_faces), dtype=torch.int32)[None]

    return vertices, colors, faces


def render_surfaces(label_volumes: Sequence[torch.Tensor], titles: Sequence[str]) -> plt.Figure:
    """Static 3D render of each volume, one panel for each volume."""
    figure = plt.figure(figsize=(5 * len(label_volumes), 5))

    for panel_index, (label_volume, title) in enumerate(zip(label_volumes, titles), start=1):
        axis = figure.add_subplot(1, len(label_volumes), panel_index, projection="3d")
        labels = label_volume.detach().cpu().numpy().astype(np.int64)

        for vertices, faces, class_index in _class_surfaces(labels, step_size=2):
            class_color = CLASS_COLORS[(class_index - 1) % len(CLASS_COLORS)] / 255.0
            surface = Poly3DCollection(vertices[faces], alpha=0.6)
            surface.set_facecolor(class_color)
            surface.set_edgecolor((0.23, 0.23, 0.23, 0.08))
            axis.add_collection3d(surface)

        axis.set_xlim(0, labels.shape[0])
        axis.set_ylim(0, labels.shape[1])
        axis.set_zlim(0, labels.shape[2])
        axis.set_box_aspect(labels.shape)
        axis.set_title(title)
        axis.set_axis_off()

    figure.tight_layout()
    return figure


def slice_panel(
    scan: torch.Tensor, label_volumes: Sequence[torch.Tensor], titles: Sequence[str]
) -> plt.Figure:
    """Middle axial, coronal and sagittal planes: the scan, then each label map on top."""
    scan_volume = scan.detach().cpu().float().numpy()
    centers = [size // 2 for size in scan_volume.shape]

    plane_names = ("axial", "coronal", "sagittal")
    num_columns = 1 + len(label_volumes)
    figure, axes = plt.subplots(3, num_columns, figsize=(3 * num_columns, 9))

    for row_index, plane_name in enumerate(plane_names):
        for column_index in range(num_columns):
            axis = axes[row_index, column_index]

            if row_index == 0:
                scan_plane = scan_volume[:, :, centers[2]]
            elif row_index == 1:
                scan_plane = scan_volume[:, centers[1], :]
            else:
                scan_plane = scan_volume[centers[0], :, :]

            axis.imshow(np.rot90(scan_plane), cmap="gray", aspect="auto")

            if column_index > 0:
                labels = label_volumes[column_index - 1].detach().cpu().numpy()
                label_plane = [
                    labels[:, :, centers[2]],
                    labels[:, centers[1], :],
                    labels[centers[0], :, :],
                ][row_index]

                masked_labels = np.ma.masked_equal(np.rot90(label_plane), 0)
                axis.imshow(masked_labels, cmap="tab10", vmin=0, vmax=9, alpha=0.5, aspect="auto")

            title = "scan" if column_index == 0 else titles[column_index - 1]
            axis.set_title(f"{title} ({plane_name})", fontsize=8)
            axis.set_axis_off()

    figure.tight_layout()
    return figure
