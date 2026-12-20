#!/bin/bash
# Submit a chain of Slurm jobs that train nnQC v2 on one task until the end.
#
# Usage (from the repository root on Jean Zay):
#   scripts/v2/jz/submit_chain.sh <task> <number of jobs> [extra trainer arguments]
#
# Example:
#   scripts/v2/jz/submit_chain.sh spleen 2 --autoencoder-epochs 500 --diffusion-epochs 5000
#
# Each job starts after the previous one ends (afterany), and continues from the
# last checkpoint. When the training is finished, the remaining jobs stop at once.
#
# NNQC_AFTER_OK_JOB=<job id> makes the first job wait until that job ends with
# success (afterok), for example a shared autoencoder job.

set -euo pipefail

TASK="$1"
NUMBER_OF_JOBS="$2"
shift 2

export NNQC_CODE_DIR="${NNQC_CODE_DIR:-$(pwd)}"
export NNQC_RUNS_DIR="${NNQC_RUNS_DIR:-${SCRATCH}/nnqc/runs_v2}"
export NNQC_DATA_ROOT="${NNQC_DATA_ROOT:-${WORK}/PanQC/datasets}"
export NNQC_MONAI_DIR="${NNQC_MONAI_DIR:-${WORK}/MONAI-hybrid}"
export NNQC_MAISI_CHECKPOINT="${NNQC_MAISI_CHECKPOINT:-/lustre/fswork/projects/rech/rpv/commun/grace-med/checkpoints/maisi/maisi_ct_generative/models/autoencoder.pt}"

LOG_DIR="${NNQC_RUNS_DIR}/${TASK}/slurm_logs"
mkdir -p "${LOG_DIR}"

previous_job_id=""

for job_number in $(seq 1 "${NUMBER_OF_JOBS}"); do
    dependency_option=()
    if [[ -n "${previous_job_id}" ]]; then
        dependency_option=(--dependency="afterany:${previous_job_id}")
    elif [[ -n "${NNQC_AFTER_OK_JOB:-}" ]]; then
        dependency_option=(--dependency="afterok:${NNQC_AFTER_OK_JOB}")
    fi

    previous_job_id=$(sbatch --parsable \
        "${dependency_option[@]}" \
        ${NNQC_SBATCH_OPTIONS:-} \
        --job-name="nnqc-v2-${TASK}" \
        --output="${LOG_DIR}/%x_%j.out" \
        --export=ALL \
        scripts/v2/jz/train.slurm "${TASK}" "$@")

    echo "job ${job_number} of ${NUMBER_OF_JOBS}: ${previous_job_id}"
done
