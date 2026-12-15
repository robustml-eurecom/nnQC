#!/bin/bash
# Open TensorBoard for the nnQC v2 runs on Jean Zay, through an ssh tunnel.
#
# Run this on your own computer (not on Jean Zay):
#   scripts/v2/jz/tensorboard.sh [local port] [runs folder in $SCRATCH/nnqc]
# Then open http://localhost:<local port> (default 6006).
#
# Examples:
#   scripts/v2/jz/tensorboard.sh                      # the real runs: $SCRATCH/nnqc/runs_v2
#   scripts/v2/jz/tensorboard.sh 6006 runs_v2_smoke   # the smoke tests
#
# TensorBoard runs on the Jean Zay login node of this ssh session, and stops
# when you close the session (Ctrl-C).

set -euo pipefail

LOCAL_PORT="${1:-6006}"
RUNS_FOLDER="${2:-runs_v2}"
REMOTE_PORT=$((20000 + RANDOM % 20000))

echo "TensorBoard: http://localhost:${LOCAL_PORT}  (Ctrl-C to stop)"

ssh -t -L "${LOCAL_PORT}:localhost:${REMOTE_PORT}" jz \
    "bash -lc 'module purge >/dev/null 2>&1; module load arch/h100 pytorch-gpu/py3/2.8.0 >/dev/null 2>&1; \
     export IDR_DEBUG=WARN; \
     tensorboard --logdir \"\${SCRATCH}/nnqc/${RUNS_FOLDER}\" --port ${REMOTE_PORT} --host localhost \
     --samples_per_plugin images=200,tensors=50'"
