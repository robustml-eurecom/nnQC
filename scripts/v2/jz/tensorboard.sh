#!/bin/bash
# Monitor the nnQC v2 runs of Jean Zay with TensorBoard on your own computer.
#
# Jean Zay refuses ssh port forwarding ("administratively prohibited"), thus
# TensorBoard cannot run there behind a tunnel. This script copies the
# TensorBoard events and the Slurm logs to this computer every 2 minutes,
# and runs TensorBoard here.
#
# Run from the repository root on your own computer:
#   scripts/v2/jz/tensorboard.sh [runs folder in $SCRATCH/nnqc] [local port]
# Then open http://localhost:<local port> (default 6006). Ctrl-C stops both.
#
# Examples:
#   scripts/v2/jz/tensorboard.sh                  # the real runs: $SCRATCH/nnqc/runs_v2
#   scripts/v2/jz/tensorboard.sh runs_v2_smoke    # the smoke tests

set -euo pipefail

RUNS_FOLDER="${1:-runs_v2}"
LOCAL_PORT="${2:-6006}"
SYNC_SECONDS="${NNQC_SYNC_SECONDS:-120}"

LOCAL_COPY="output/v2/jz_runs/${RUNS_FOLDER}"
mkdir -p "${LOCAL_COPY}"

REMOTE_SCRATCH=$(ssh -o BatchMode=yes jz 'bash -lc "echo \$SCRATCH"' | tail -1)
REMOTE_RUNS="${REMOTE_SCRATCH}/nnqc/${RUNS_FOLDER}/"

sync_once() {
    rsync -az --prune-empty-dirs \
        --include='*/' \
        --include='tensorboard/**' \
        --include='slurm_logs/**' \
        --exclude='*' \
        "jz:${REMOTE_RUNS}" "${LOCAL_COPY}/"
}

echo "Copy ${REMOTE_RUNS} to ${LOCAL_COPY} (every ${SYNC_SECONDS} s) ..."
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
    --logdir "${LOCAL_COPY}" \
    --port "${LOCAL_PORT}" \
    --reload_interval 60 \
    --samples_per_plugin images=200,tensors=50
