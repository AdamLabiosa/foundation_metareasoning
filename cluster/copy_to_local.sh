#!/usr/bin/env bash
# Bring finished job outputs home into outputs/chtc_results_<time>/.
#
#   ./cluster/copy_to_local.sh [--full] [remote_folder]
#
# Default: the analysis files only (CSVs, configs, JSON summaries, logs). --full adds the checkpoints
# (*.msgpack: sub-agents and meta-agents, to reuse with init_from=...) and the wandb dirs.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source cluster/config.sh

full=false; positional=()
for arg in "$@"; do
  case "$arg" in
    --full) full=true ;;
    -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
    *) positional+=("$arg") ;;
  esac
done
DEST_NAME="${positional[0]:-$REPO_NAME}"
REMOTE_CLUSTER_DIR="${REMOTE_HOME}/${DEST_NAME}/cluster"
OUTPUT_FOLDER="${LOCAL_OUTPUT_DIR:-outputs/chtc_results_$(date +"%Y%m%d_%H%M%S")}"
mkdir -p "$OUTPUT_FOLDER"

if [[ "$full" == true ]]; then
  remote_tar="tar -czf results.tar.gz results"
else
  remote_tar="find results -type f \\( -name '*.csv' -o -name '*.yaml' -o -name '*.log' -o -name '*.txt' \
    -o -name '*.json' \\) -print0 | tar --null -czf results.tar.gz --files-from=-"
fi
# Job folders land next to the submit file as <cluster>_<proc>_results; gather them under results/ first.
ssh "$SUBMIT_HOST" "cd '${REMOTE_CLUSTER_DIR}' && mkdir -p results && \
  for p in *_results; do if [ -d \"\$p\" ]; then mv \"\$p\" results/; fi; done && \
  ${remote_tar} && echo \"archive: \$(du -h results.tar.gz | cut -f1)\""
scp "$SUBMIT_HOST:${REMOTE_CLUSTER_DIR}/results.tar.gz" "$OUTPUT_FOLDER/"
tar -xzf "$OUTPUT_FOLDER/results.tar.gz" -C "$OUTPUT_FOLDER"
rm -f "./$OUTPUT_FOLDER/results.tar.gz"
ssh "$SUBMIT_HOST" "rm -f '${REMOTE_CLUSTER_DIR}/results.tar.gz'"
# The job logs too (stdout has every stage's steps/s and progress lines).
mkdir -p "$OUTPUT_FOLDER/logs"
scp -q "$SUBMIT_HOST:${REMOTE_CLUSTER_DIR}/logs/*.out" "$OUTPUT_FOLDER/logs/" 2>/dev/null || true
echo "Done. Results are in: ${OUTPUT_FOLDER}/results"
find "$OUTPUT_FOLDER/results" -name config.yaml | sort | sed 's/^/  /'
echo "Plot: uv run python scripts/plot.py ${OUTPUT_FOLDER}/results"
