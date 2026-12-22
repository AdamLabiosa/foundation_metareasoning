#!/usr/bin/env bash
# Submit cluster/eval.sub (CPU pool; SUB_FILE=eval_gpu.sub for the GPU pool), one job per line of commands.txt,
# from an already-installed remote folder.
#   ./cluster/cluster_submit.sh [remote_folder]
# Extra condor_submit arguments: CONDOR_ARGS='-a GPUJobLength=medium' ./cluster/cluster_submit.sh ...
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
DEST_NAME="${1:-$REPO_NAME}"
CONDOR_ARGS="${CONDOR_ARGS:-}"
SUB_FILE="${SUB_FILE:-eval.sub}"
ssh "$SUBMIT_HOST" "cd ${REMOTE_HOME}/${DEST_NAME}/cluster && condor_submit ${CONDOR_ARGS} ${SUB_FILE}"
