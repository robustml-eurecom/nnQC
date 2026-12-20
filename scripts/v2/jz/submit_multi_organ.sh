#!/bin/bash
# Train one nnQC v2 model on all the organs (task multi_organ), in 4 configurations:
#
#   ddim_image     DDIM, scan token only
#   ddim_fusion    DDIM, scan token + organ-name tokens fused with the scan (image+text)
#   bridge_image   deterministic bridge from the candidate latent, scan token only
#   bridge_fusion  deterministic bridge, image+text
#
# The 4 runs use the same mask autoencoder: a chain of 2 jobs trains it in ddim_image,
# and the other runs link to it. The 4 chains start when the last autoencoder job ends
# with success, and they never run the autoencoder stage themselves (no two jobs write
# the shared autoencoder at the same time).
#
# Usage (from the code folder on Jean Zay, branch nnqc-v2-bridge):
#   scripts/v2/jz/submit_multi_organ.sh [DDIM jobs] [bridge jobs]
#
# Runs: ${NNQC_MULTI_RUNS_DIR:-$SCRATCH/nnqc/runs_v2_multi}/<configuration>/multi_organ

set -euo pipefail

DDIM_JOBS="${1:-8}"
BRIDGE_JOBS="${2:-7}"
NUM_WORKERS="${NNQC_NUM_WORKERS:-0}"
MULTI_RUNS_DIR="${NNQC_MULTI_RUNS_DIR:-${SCRATCH}/nnqc/runs_v2_multi}"

SHARED_AUTOENCODER="${MULTI_RUNS_DIR}/ddim_image/multi_organ/autoencoder"

# The shared autoencoder (2 jobs; the second one stops at once if the first one finishes)
autoencoder_job=$(
    NNQC_RUNS_DIR="${MULTI_RUNS_DIR}/ddim_image" \
        scripts/v2/jz/submit_chain.sh multi_organ 2 --stages autoencoder --num-workers "${NUM_WORKERS}" |
        tail -n 1 | awk '{print $NF}'
)
echo "autoencoder: last job ${autoencoder_job}"

# The 4 configurations, after the autoencoder
declare -A trainer_arguments=(
    [ddim_image]="--stages reconstruction diffusion"
    [ddim_fusion]="--stages reconstruction diffusion --conditioning image+text"
    [bridge_image]="--stages diffusion --process bridge"
    [bridge_fusion]="--stages diffusion --process bridge --conditioning image+text"
)

for configuration in ddim_image ddim_fusion bridge_image bridge_fusion; do
    run_dir="${MULTI_RUNS_DIR}/${configuration}/multi_organ"
    mkdir -p "${run_dir}"

    if [[ "${configuration}" != "ddim_image" && ! -L "${run_dir}/autoencoder" ]]; then
        ln -s "${SHARED_AUTOENCODER}" "${run_dir}/autoencoder"
    fi

    number_of_jobs="${DDIM_JOBS}"
    if [[ "${configuration}" == bridge_* ]]; then
        number_of_jobs="${BRIDGE_JOBS}"
    fi

    echo "== ${configuration} (${number_of_jobs} jobs)"
    # shellcheck disable=SC2086
    NNQC_RUNS_DIR="${MULTI_RUNS_DIR}/${configuration}" NNQC_AFTER_OK_JOB="${autoencoder_job}" \
        scripts/v2/jz/submit_chain.sh multi_organ "${number_of_jobs}" \
        --num-workers "${NUM_WORKERS}" ${trainer_arguments[${configuration}]}
done
