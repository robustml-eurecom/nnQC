#!/bin/bash
# QC correlation of the finished nnQC v2 runs (5 DDIM steps, 5 candidates for each validation
# case in Dice bins from 0.2 to 0.9), on one H100 of Jean Zay. Run it from the code folder:
#
#   sbatch scripts/v2/jz/evaluate.slurm spleen prostate cardiac
#
# The CSV and the plot go to ${NNQC_RUNS_DIR}/<task>/evaluation/.
# Extra arguments for nnqc.v2.evaluate go in NNQC_EVALUATE_ARGS, for example "--checkpoint last".
#
#SBATCH -A vnc@h100
#SBATCH -C h100
#SBATCH --qos=qos_gpu_h100-dev
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --time=01:30:00
#SBATCH --job-name=nnqc-v2-evaluate

set -euo pipefail

NNQC_CODE_DIR="${NNQC_CODE_DIR:-${SLURM_SUBMIT_DIR}}"
NNQC_RUNS_DIR="${NNQC_RUNS_DIR:-${SCRATCH}/nnqc/runs_v2}"
NNQC_DATA_ROOT="${NNQC_DATA_ROOT:-${WORK}/PanQC/datasets}"
NNQC_MAISI_CHECKPOINT="${NNQC_MAISI_CHECKPOINT:-/lustre/fswork/projects/rech/rpv/commun/grace-med/checkpoints/maisi/maisi_ct_generative/models/autoencoder.pt}"

module purge
module load arch/h100 pytorch-gpu/py3/2.8.0

export PYTHONUNBUFFERED=1
export PYTHONPATH="${NNQC_CODE_DIR}"

cd "${NNQC_CODE_DIR}"

echo "[slurm] job ${SLURM_JOB_ID} on $(hostname), tasks $*"

for TASK in "$@"; do
    srun python -m nnqc.v2.evaluate \
        --run-dir "${NNQC_RUNS_DIR}/${TASK}" \
        --data-root "${NNQC_DATA_ROOT}" \
        --maisi-checkpoint "${NNQC_MAISI_CHECKPOINT}" \
        --num-sampling-steps 5 \
        ${NNQC_EVALUATE_ARGS:-}
done
