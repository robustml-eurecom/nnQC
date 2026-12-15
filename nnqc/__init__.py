"""nnQC - segmentation quality control with a latent diffusion model.

Layout: ``nnqc.v1`` is the 2D model of the TMI 2026 paper, ``nnqc.v2`` is the 3D
model (work in progress), and ``nnqc.commons`` holds the QC metrics they share.
The top-level API below is the v1 API.

A trained nnQC model reconstructs a *correct* segmentation mask from a
*corrupted* one, conditioned on the underlying CT/MR scan. The Dice between the
input mask and the reconstruction is the QC signal.

Quick start (notebook)::

    import nnqc
    nnqc.train_autoencoder(task="prostate", epochs=500, lr=5e-5)
    nnqc.train_diffusion(task="prostate", epochs=4000, lr=2.5e-5,
                         scheduler="cosine", warmup_dice_epochs=100)
    nnqc.evaluate(task="prostate", num_steps=5)

Quick start (CLI)::

    nnqc train-autoencoder --task prostate --epochs 500
    nnqc train-diffusion   --task prostate --epochs 4000 --scheduler cosine
    nnqc evaluate          --task prostate --num-steps 5
"""
from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

__version__ = "0.1.0"

# Lightweight, torch-free helpers are safe to import eagerly.
from nnqc.v1.config import available_tasks, resolve_config

# Heavy entry points (pull in torch/monai) are loaded lazily on first access.
_LAZY = {
    "train_autoencoder": ("nnqc.v1.train", "train_autoencoder"),
    "train_diffusion": ("nnqc.v1.train", "train_diffusion"),
    "evaluate": ("nnqc.v1.evaluate", "evaluate"),
    "check": ("nnqc.v1.infer", "check"),
    "QCResult": ("nnqc.v1.infer", "QCResult"),
    "download_weights": ("nnqc.v1.hub", "download_weights"),
    "Metric": ("nnqc.commons", "Metric"),
    "DiceMetric": ("nnqc.commons", "DiceMetric"),
    "IoUMetric": ("nnqc.commons", "IoUMetric"),
    "FunctionMetric": ("nnqc.commons", "FunctionMetric"),
}

__all__ = ["__version__", "available_tasks", "resolve_config", *_LAZY]

if TYPE_CHECKING:  # for type checkers / IDEs only
    from nnqc.commons import DiceMetric, FunctionMetric, IoUMetric, Metric
    from nnqc.v1.evaluate import evaluate
    from nnqc.v1.hub import download_weights
    from nnqc.v1.infer import QCResult, check
    from nnqc.v1.train import train_autoencoder, train_diffusion


def __getattr__(name: str):
    if name in _LAZY:
        module_name, attr = _LAZY[name]
        return getattr(import_module(module_name), attr)
    raise AttributeError(f"module 'nnqc' has no attribute {name!r}")


def __dir__():
    return sorted(__all__)
