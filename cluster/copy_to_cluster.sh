#!/usr/bin/env bash
# Ship the code to /staging and the submit files to the access point.
#   ./cluster/copy_to_cluster.sh [remote_folder]     (defaults to the repo name)
# The code tarball is named after the remote folder, so a --small run never overwrites a real one's code.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"

SUBMIT_DEST="${1:-$REPO_NAME}"
SUBMIT_DEST_SAFE="$(printf '%s' "$SUBMIT_DEST" | tr -c 'A-Za-z0-9_.-' '_')"
CODE_TARBALL="${REPO_NAME}_${SUBMIT_DEST_SAFE}.tar.gz"
CLUSTER_TARBALL="cluster.tar.gz"

cd "$(dirname "${BASH_SOURCE[0]}")/.."
cleanup() { rm -f "./$CODE_TARBALL" "./$CLUSTER_TARBALL"; }
trap cleanup EXIT

echo "Creating code bundle: $CODE_TARBALL"
# checkpoints/: earlier runs a job starts from (init_from=checkpoints/<run>: their pretrained sub-agents / metas).
extra=()
[[ -d checkpoints ]] && extra+=(checkpoints)
COPYFILE_DISABLE=1 tar -czf "$CODE_TARBALL" \
  --dereference \
  --exclude="__pycache__" \
  --exclude="*.pyc" \
  --exclude="*.egg-info" \
  pyproject.toml uv.lock README.md meta_agents scripts ${extra[@]+"${extra[@]}"}

echo "Uploading code bundle to $SUBMIT_HOST:$STAGING_DIR/$CODE_TARBALL"
scp "$CODE_TARBALL" "$SUBMIT_HOST:$STAGING_DIR/"

echo "Creating submit bundle: $CLUSTER_TARBALL"
COPYFILE_DISABLE=1 tar -czf "$CLUSTER_TARBALL" --exclude="cluster/logs" --exclude="cluster/results" \
  --exclude="cluster/*.tar.gz" cluster

echo "Installing submit bundle at ${REMOTE_HOME}/${SUBMIT_DEST}"
scp "$CLUSTER_TARBALL" "$SUBMIT_HOST:${REMOTE_HOME}/"
ssh "$SUBMIT_HOST" "\
  rm -rf '${REMOTE_HOME}/${SUBMIT_DEST}' && \
  mkdir -p '${REMOTE_HOME}/${SUBMIT_DEST}' && \
  tar -xzf '${REMOTE_HOME}/${CLUSTER_TARBALL}' -C '${REMOTE_HOME}/${SUBMIT_DEST}' && \
  printf '%s\n' '${CODE_TARBALL}' > '${REMOTE_HOME}/${SUBMIT_DEST}/cluster/code_tarball_name.txt' && \
  mkdir -p '${REMOTE_HOME}/${SUBMIT_DEST}/cluster/logs' '${REMOTE_HOME}/${SUBMIT_DEST}/cluster/results' && \
  rm -f '${REMOTE_HOME}/${CLUSTER_TARBALL}'"

echo "Done. Submit with: ./cluster/cluster_submit.sh $SUBMIT_DEST"
