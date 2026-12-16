#!/bin/bash
# Monitor the nnQC v2 runs of Jean Zay with TensorBoard on your own computer.
#
# Jean Zay refuses ssh port forwarding ("administratively prohibited"), thus
# TensorBoard cannot run there behind a tunnel. This script copies the
# TensorBoard events and the Slurm logs to this computer every 2 minutes,
# and runs TensorBoard here.
#
# Run from the repository root on your own computer:
#   scripts/v2/jz/tensorboard.sh [runs folders in $SCRATCH/nnqc ...] [local port]
# Then open http://localhost:<local port> (default 6006). Ctrl-C stops both.
# With several folders, TensorBoard shows them side by side, named by folder.
#
# Examples:
#   scripts/v2/jz/tensorboard.sh                                   # $SCRATCH/nnqc/runs_v2
#   scripts/v2/jz/tensorboard.sh runs_v2_smoke                     # the smoke tests
#   scripts/v2/jz/tensorboard.sh runs_v2_curriculum runs_v2_fusion 6007

set -euo pipefail

# A number is the port. The other arguments are runs folders. (Works with the bash 3.2 of macOS.)
LOCAL_PORT=6006
RUNS_FOLDERS=()
for argument in "$@"; do
    if [[ "${argument}" =~ ^[0-9]+$ ]]; then
        LOCAL_PORT="${argument}"
    else
        RUNS_FOLDERS+=("${argument}")
    fi
done
if [[ ${#RUNS_FOLDERS[@]} -eq 0 ]]; then
    RUNS_FOLDERS=(runs_v2)
fi
SYNC_SECONDS="${NNQC_SYNC_SECONDS:-120}"

REMOTE_SCRATCH=$(ssh -o BatchMode=yes jz 'bash -lc "echo \$SCRATCH"' | tail -1)

LOGDIR_SPEC=""
for runs_folder in "${RUNS_FOLDERS[@]}"; do
    mkdir -p "output/v2/jz_runs/${runs_folder}"
    LOGDIR_SPEC="${LOGDIR_SPEC:+${LOGDIR_SPEC},}${runs_folder}:output/v2/jz_runs/${runs_folder}"
done

sync_once() {
    for runs_folder in "${RUNS_FOLDERS[@]}"; do
        rsync -az --prune-empty-dirs \
            --include='*/' \
            --include='tensorboard/**' \
            --include='slurm_logs/**' \
            --include='evaluation/**' \
            --exclude='*' \
            "jz:${REMOTE_SCRATCH}/nnqc/${runs_folder}/" "output/v2/jz_runs/${runs_folder}/"
    done
}

echo "Copy ${RUNS_FOLDERS[*]} from ${REMOTE_SCRATCH}/nnqc to output/v2/jz_runs (every ${SYNC_SECONDS} s) ..."
sync_once

(
    while true; do
        sleep "${SYNC_SECONDS}"
        sync_once || echo "[sync] failed, retry in ${SYNC_SECONDS} s" >&2
    done
) &
SYNC_PROCESS=$!
trap 'kill "${SYNC_PROCESS}" 2>/dev/null' EXIT

echo "TensorBoard: http://localhost:${LOCAL_PORT}  (Ctrl-C to stop)"

uvx --from tensorboard tensorboard \
    --logdir_spec "${LOGDIR_SPEC}" \
    --port "${LOCAL_PORT}" \
    --reload_interval 60 \
    --samples_per_plugin images=200,tensors=50
