#!/bin/bash
# Train nnQC v2 (3D) on one task, both stages, on one H100 of Jean Zay.
# Do not submit this file directly: use submit_chain.sh, which chains jobs of 20 h.
#
# The trainer continues from the last checkpoint of the run. Slurm sends SIGUSR1
# 10 minutes before the time limit: the trainer then saves a checkpoint and stops.
#
#SBATCH -A vnc@h100
#SBATCH -C h100
#SBATCH --qos=qos_gpu_h100-t3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --time=20:00:00
#SBATCH --signal=USR1@600

set -euo pipefail

TASK="$1"
shift

module purge
module load arch/h100 pytorch-gpu/py3/2.8.0

export PYTHONUNBUFFERED=1
# The MONAI branch with hybrid conditioning (LatentDiffusionInferer with concat_condition),
# before the MONAI of the module.
NNQC_MONAI_DIR="${NNQC_MONAI_DIR:-${WORK}/MONAI-hybrid}"
export PYTHONPATH="${NNQC_MONAI_DIR}:${NNQC_CODE_DIR}"

cd "${NNQC_CODE_DIR}"

python -c "import monai; print(f'[slurm] MONAI {monai.__version__} from {monai.__file__}')"

echo "[slurm] job ${SLURM_JOB_ID} on $(hostname), task ${TASK}, code ${NNQC_CODE_DIR}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

srun python -m nnqc.v2.train \
    --task "${TASK}" \
    --output-dir "${NNQC_RUNS_DIR}/${TASK}" \
    --data-root "${NNQC_DATA_ROOT}" \
    --maisi-checkpoint "${NNQC_MAISI_CHECKPOINT}" \
    "$@"
