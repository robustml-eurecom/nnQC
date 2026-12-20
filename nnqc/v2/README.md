# nnQC v2: 3D models

nnQC v2 is a standalone 3D version of nnQC. Compatibility with the 2D API and
checkpoints is not required. The v1 2D code is in `nnqc/v1/`. The QC metrics
that both versions use are in `nnqc/commons.py`.

## Components

- `autoencoder.py`: `MaskAutoencoder3D`, MONAI `AutoencoderKL` with
  `spatial_dims=3` on one-hot masks. The latent is 4x smaller in each axis
  with the default 3 levels. `labels_to_one_hot` converts label maps.
- `ldm.py`: `MaskLDM3D`, MONAI `DiffusionModelUNet` with `spatial_dims=3` and
  hybrid conditioning in one call. The candidate mask, resized to the latent
  grid, is concatenated to the noisy latent. The expert tokens go to
  cross-attention as `context`. `resize_candidate_to_latent` uses `area` for
  one-hot masks and `nearest` for label maps, as in nnQC v1.
- `experts.py`: `TeamOfExperts` concatenates the tokens of its experts in
  insertion order. To run an ablation, add or remove an expert.
  - `MaisiAnatomyExpert`: frozen MAISI image encoder. It reads a precomputed
    `scan_latent` (fast path) or encodes `scan`. It pools each of the 4 latent
    channels to a `pooled_grid_size ** 3` grid and flattens all values into
    one token of size `token_dim = 4 * pooled_grid_size ** 3`. The default
    grid of 4 gives 256. A grid of 1 gives the global average (size 4). It has
    no trainable parameters. The UNet cross-attention learns its own
    projection of the context (`to_k`, `to_v`), thus set
    `context_dim=expert.token_dim` in `MaskLDM3D`.
  - All tokens must have the same size. Set `OrganNameExpert(context_dim=...)`
    to the `token_dim` of the scan expert.
  - `OrganNameExpert`: a trainable MLP on precomputed `organ_embedding`
    vectors. One token for each organ. It replaces the 2D slice-ratio expert.
  - `build_maisi_image_encoder`: the MAISI image autoencoder architecture,
    in float32, with an optional checkpoint.
- `data.py`: task registry (`spleen`, `prostate`, `cardiac`) on the MSD
  layout (`imagesTr/`, `labelsTr/`), patient-wise split (seed 0, 20 % for
  validation), and cached deterministic transforms: RAS, MAISI intensity
  scaling (CT -1000..1000 HU, MRI percentiles 0..99.5), crop to the label
  foreground, resize to the task `patch_size`.
- `corruptions.py`: 3D corruptions on the GPU (erode, dilate, cut, blob,
  shift, class swap, dropped slices) that make the candidate masks.
- `train.py`: `python -m nnqc.v2.train`, both stages with resume:
  - stage 1, mask VAE-GAN: Dice-CE + KL (1e-6) + least-squares adversarial
    loss (0.01, after 50 epochs). A 3D `PatchDiscriminator` sees softmax
    probabilities. There is no perceptual loss.
  - stage 2, LDM: noise MSE with a DDPM schedule (1000 steps), EMA (0.999),
    DDIM sampling (5 steps) for validation. The MAISI scan latents are
    computed once at the start of the stage.
  - validation: Dice and HD95 (voxels of the resized patch) for each class,
    QC error |Dice(candidate, generated) - Dice(candidate, real)| and Pearson r,
    slice panels, 3D renders and TensorBoard meshes (real | candidate | generated).
- `visualize.py`: marching-cubes meshes and figures for TensorBoard.
- `text_embeddings.py`: `embed_organ_names` gives L2-normalized
  Qwen3-Embedding-0.6B vectors (1024 values) with last-token pooling. Run it
  once before training and save the result.

The mask autoencoder and scan image encoder have different roles. The former
supplies a mask latent for diffusion. The latter supplies anatomy information
for conditioning. Do not substitute one checkpoint for the other.

## Training on Jean Zay

Sync the code to `$WORK/nnQC-v2`, then submit a chain of 20 h jobs for each
task (`vnc@h100`, `qos_gpu_h100-t3`):

```sh
scripts/v2/jz/submit_chain.sh spleen 2 --autoencoder-epochs 500 --diffusion-epochs 5000
```

Runs go to `$SCRATCH/nnqc/runs_v2/<task>/` (`autoencoder/`, `diffusion/`,
`tensorboard/`, `slurm_logs/`). The data comes from `$WORK/PanQC/datasets`.
`$SCRATCH` deletes files that nobody reads for 30 days: copy the final
checkpoints to `$WORK`. To monitor, run `scripts/v2/jz/tensorboard.sh` on
your own computer and open http://localhost:6006. Jean Zay refuses ssh port
forwarding, thus the script copies the TensorBoard events and Slurm logs to
`output/v2/jz_runs/` every 2 minutes and runs TensorBoard locally.

## MAISI image encoder notes

- The image checkpoint is `models/autoencoder_v1.pt` in the Hugging Face
  repo `nvidia/NV-Generate-CT`. On Jean Zay, the training uses
  `models/autoencoder.pt` of the `maisi_ct_generative` bundle in
  `commun/grace-med/checkpoints/maisi/`. It loads strictly into
  `build_maisi_image_encoder`. It is not confirmed to be the same file as
  `autoencoder_v1.pt`.
- The MAISI convolutions split the volume into `num_splits` chunks along
  the first spatial axis. Use `num_splits=1` for volumes smaller than
  about 64 voxels on that axis. The weights do not change.
- `nnqc/v1/maisi_vae.py` wraps a different checkpoint for segmentation masks. It
  is not an image encoder. Its mask encoder uses a stochastic latent.
- For the MONAI `AutoencoderKlMaisi` interface in the local MONAI checkout,
  `vae.encode(image)` returns `(mean, standard_deviation)`. The mean is a
  deterministic latent. `encode_stage_2_inputs` samples instead.
- The MAISI tutorial clips CT intensities from -1000 to 1000 Hounsfield units
  and scales them to `[0, 1]`. Match preprocessing to the chosen checkpoint
  and modality. Do not assume MRI inputs match a CT checkpoint.
- Freeze the image encoder, exclude its parameters from the optimizer, and
  keep it in evaluation mode when the parent model enters training mode. Use
  `torch.no_grad()` for frozen encoding if input gradients are not needed.
- For a 256**3 scan, the MAISI latent is [4, 64, 64, 64] (4x smaller in each
  axis). With `pooled_grid_size=4`, each value of the token is the mean of a
  16**3 latent block. With one token, the attention weight is always 1, thus
  cross-attention adds the same learned vector at each position.
- `scripts/v2/plot_organ_embeddings.py --projected-dim <k>` measures how much of
  the Qwen3 space a k-d organ token keeps (32 names from MSD, ACDC, AMOS).
  For k = 4: Spearman 0.88 (PCA) and 0.34 (random linear); the left/right
  adrenal glands almost merge in PCA. For k = 256: 1.00 (PCA) and
  0.93 ± 0.02 (random linear); no pair collapses.
- Precomputed features require fixed preprocessing and geometry. Record the
  checkpoint, transforms, shape, and affine. Keep features aligned with masks.
- NVIDIA's weights have a separate license from the tutorial code. Review the
  checkpoint license before use.

## Review before removing code

The following remain review candidates, not confirmed obsolete code. External
imports and research workflows were not checked.

### Deleted in this step

- `nnqc/presets/` (8 files for cardiac, liver, prostate, and spleen)
- `configs/` (4 files for prostate and spleen)
- `scripts/fig_demo_slices.py` (existing static assets under `docs/assets/`
  were kept)

### Remaining candidates tied to the 2D workflow

- `nnqc/v1/train.py`, `nnqc/v1/evaluate.py`, `nnqc/v1/infer.py`, and `nnqc/v1/xa.py`
  implement the 2D workflow. The current API and CLI still call them, so their
  removal also needs changes to the entry points.
- `nnqc/v1/config.py`, `nnqc/v1/cli.py`, `README.md`, and `tutorials/` still refer
  to the deleted 2D presets and scripts.
- `tutorials/` and the current project documentation describe 2D workflows.
  Review them separately before removing or replacing them.

### Review for possible 3D reuse

- `nnqc/v1/maisi_vae.py` has no in-repository caller. It is a frozen **mask** VAE
  experiment with task-label mapping limits. It is not a scan image encoder.
- `nnqc/v1/utils.py` contains uncalled 3D loaders and older corruption helpers.
  Its other functions support the 2D pipeline. The experimental 3D LDM loader
  does not crop its MAISI latent with the masks.
- `nnqc/v1/corruptions.py` targets 2D masks but contains some N-dimensional
  primitives. `nnqc/commons.py` contains overlap metrics that can work on
  volumes. Review both before deciding whether to adapt them.

## Change log

- The cases are preprocessed in the main thread by default (`--num-workers 0`).
  On Jean Zay the thread pool of MONAI `CacheDataset` kept about one
  full-size scan for each case in memory: the liver and multi_organ jobs ran
  out of their 120 GB. In the main thread the memory stays flat.
- Task `multi_organ`: one model for 8 organs in a shared label space (spleen,
  liver, pancreas, prostate PZ and TZ, RV, myocardium, LV), patch
  128x128x32. Sources: MSD spleen, MSD pancreas (without the 52 cases that are
  FLARE22 scans), AMOS CT (spleen, liver, pancreas), MSD prostate, ProstateX,
  ACDC. Test sets: `flare` (spleen, liver, pancreas) and `picai`.
  `DataSource.modality` and `DataSource.image_channel` set the preprocessing
  of each source (CT and MRI in one task). The organ-name tokens are now the
  organs of the source of each case (padded by repetition), not all the
  organs of the task. `scripts/v2/jz/submit_multi_organ.sh` trains one shared
  autoencoder, then DDIM and bridge, each with image and image+text context.
- Branch `nnqc-v2-bridge`: `--process bridge`, a deterministic variant with no
  Gaussian noise. The candidate latent is the start point. The LDM learns the
  velocity `z_real - z_candidate` on the path
  `z_t = (1 - t) z_candidate + t z_real` (cold diffusion, InDI, rectified flow
  between data points), with the same hybrid conditioning. Sampling: a few
  Euler steps from the candidate latent (`--num-sampling-steps`, 1 is
  allowed). There is no reconstruction stage: a clean candidate gives a path
  of length 0.
- New task `spleen_amos` (CT): MSD Task09_Spleen (41 cases) and AMOS22 CT
  (label 1), with the public test labels of both. The task `spleen` stays MSD
  only, so the validation split of its runs does not change. `TEST_SETS` now
  gives one source for each task: `--test-set flare` uses label 1 (liver) for
  `liver` and label 3 (spleen) for `spleen` and `spleen_amos`.
- New task `liver` (CT, 1 class): MSD Task03_Liver (131 cases, tumor merged
  into the liver) and AMOS22 CT (300 cases, label 6), with the public test
  labels of both. External test set `flare`: the 50 labeled FLARE22 cases
  (label 1), converted by `scripts/v2/jz/prepare_flare22.py`. No FLARE22 scan
  has the shape and spacing of a training scan.
- `DataSource.label_map` gives the task labels of each source (the other
  values become background), and `DataSource.splits` also reads
  `imagesTs/` and `labelsTs/`. The organ-name embeddings now include "liver".

- Training and sampling use the MONAI `LatentDiffusionInferer` of the branch
  `9267-hybrid-conditioning` (`concat_condition`): the candidate goes in as
  concatenated channels and the expert tokens as cross-attention context, in
  the same call. `nnqc.v2.train` refuses to start with a MONAI without it.
  On Jean Zay the branch is in `$WORK/MONAI-hybrid` (`NNQC_MONAI_DIR`).
- `--conditioning image+text`: a `TextImageFusionExpert` adds one token for
  each organ name. The Qwen3 organ-name embedding is the query of a
  cross-attention over the 64 tokens of the pooled MAISI scan latent. The
  embeddings are saved in `nnqc/v2/assets/qwen3_organ_embeddings.pt`
  (`python -m nnqc.v2.text_embeddings`). The expert trains with the LDM, with
  its own EMA copy.
- External test set `picai` for the prostate task: the PI-CAI cases that are
  not ProstateX, with their AI-derived zonal labels (HeviAI23).
  `scripts/v2/jz/prepare_picai.py --subset others` converts them, and
  `python -m nnqc.v2.evaluate --test-set picai` evaluates on them.
- LDM training in 2 stages. `reconstruction`: the candidate is the real mask,
  until the generated Dice reaches 0.90 (`--reconstruction-target-dice`) or
  after `--reconstruction-epochs` (5000). `diffusion`: from these weights,
  with corrupted candidates, for `--diffusion-epochs` (5000).
- The QC metrics and plots leave out candidates equal to the real mask (Dice 1).
- Prostate also uses ProstateX (328 cases of PI-CAI, T2-weighted, with
  AI-derived HeviAI23 zonal labels, 1 = PZ and 2 = TZ as in MSD). Convert them
  once with `scripts/v2/jz/prepare_picai.py --subset prostatex`. A task can now have several
  `DataSource` folders.
- Sampling uses 5 DDIM steps from noise. On the trained runs, 5 steps gave
  a lower QC error than 10 steps for each task.
- `python -m nnqc.v2.evaluate` measures the QC correlation on the validation
  cases, with 5 candidates for each case in 5 Dice bins from 0.2 to 0.9
  (`scripts/v2/jz/evaluate.slurm`).
- Separate stage lengths: `--autoencoder-epochs` (default 500) and
  `--diffusion-epochs` (default 5000). The patch discriminator uses fewer
  layers for thin patches (2 for the 16 slices of ACDC), because 3 layers
  crashed at the end of the adversarial warm-up.
- Added the training pipeline (`data.py`, `corruptions.py`, `train.py`,
  `visualize.py`) and the Jean Zay scripts in `scripts/v2/jz/`.
- Moved the v1 modules to `nnqc/v1/`, the shared QC metrics (`metrics.py`) to
  `nnqc/commons.py`, and the v2 scripts to `scripts/v2/`. The top-level
  `nnqc` API and the `nnqc` command still work (they point to `nnqc.v1`).
- `MaisiAnatomyExpert` now pools each channel to a grid and flattens it into
  one token (`pooled_grid_size`, default 4, token size 256). Added
  `scripts/v2/plot_organ_embeddings.py` to compare organ-name spaces.
- Simplified `MaisiAnatomyExpert` to a global average pool with no trainable
  parameters. Removed the token grid, the MLP and the position embedding.
  `TeamOfExperts` now rejects tokens of different sizes with a clear error.
- Implemented the 3D mask autoencoder, the hybrid-conditioning LDM, the
  MAISI anatomy expert, the organ-name expert and the Qwen3 embedding
  helper. Replaced `tests/v2/test_templates.py` with `tests/v2/test_models.py`
  (16 tests, 1 opt-in with `NNQC_TEST_QWEN=1`).
- Deleted the approved 2D preset files (`nnqc/presets/`, `configs/`) and
  `scripts/fig_demo_slices.py`. Updated `nnqc.config.available_tasks` to
  check for both JSON files and clarified `nnqc/v2/` variable names.
- Set the direction to standalone 3D. Compatibility with the 2D API and
  checkpoints is not required.
- Added separate 3D model and expert templates on `nnqc-v2`. The model and
  MAISI expert methods remain for the researcher to implement.
- Added local CPU tests in `tests/v2/test_templates.py`. The repository ignores
  `tests/`, so Git will not include those tests without a separate decision.
  Run them from the repository root with:

  ```sh
  PYTHONDONTWRITEBYTECODE=1 ../monai_dev/bin/python -m unittest discover -s tests/v2 -v
  ```
