#!/usr/bin/env bash
# Generate commands.txt, ship code and submit files, and submit. Do --small first.
#
#   ./cluster/submit_experiment.sh (--small | --bench | --sanity | --exp1 | --exp1_sources | --exp2)
#                                  [--pool cpu|gpu] [--name <remote_folder>] [--gpu <regexp>] [--no-submit]
#
# --pool cpu (default) submits eval.sub to CHTC's CPU pool with scale=cpu; --pool gpu submits eval_gpu.sub with
# scale=gpu. --gpu (GPU pool only) replaces eval_gpu.sub's GPU allow-list for this submission, e.g. `--gpu H100`.
# Each preset goes in its own remote folder and code tarball (rl_meta_agents_<preset>), so presets never collide.
# Before the first submission: the image is built and pushed (Dockerfile), and ~/.wandb_key exists on the access
# point if gen_commands.py has WANDB = True.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source cluster/config.sh

preset=""; remote_name=""; do_submit=true; gpu=; pool=cpu
while [[ $# -gt 0 ]]; do
  case "$1" in
    --small|--bench|--sanity|--exp1|--exp1_sources|--exp2) preset="${1#--}"; shift ;;
    --pool) pool="$2"; shift 2 ;;
    --name) remote_name="$2"; shift 2 ;;
    --gpu) gpu="$2"; shift 2 ;;
    --no-submit) do_submit=false; shift ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done
if [[ -z "$preset" ]]; then echo "Pick a preset (--small first). See --help." >&2; exit 2; fi
if [[ "$pool" != cpu && "$pool" != gpu ]]; then echo "--pool: cpu or gpu" >&2; exit 2; fi
if [[ -n "$gpu" && "$pool" != gpu ]]; then echo "--gpu needs --pool gpu" >&2; exit 2; fi
remote_name="${remote_name:-${REPO_NAME}_${preset}}"
sub_file=eval.sub; [[ "$pool" == gpu ]] && sub_file=eval_gpu.sub

echo "--- 1/3 generating cluster/commands.txt (${preset}) ---"
uv run python cluster/gen_commands.py "--${preset}" --pool "$pool"
sed 's/^/  /' cluster/commands_clean.txt

echo "--- 2/3 copying code and submit files ---"
./cluster/copy_to_cluster.sh "$remote_name"

if [[ "$do_submit" != true ]]; then
  echo "--no-submit: stopping before condor_submit. Submit later with: SUB_FILE=${sub_file} ./cluster/cluster_submit.sh ${remote_name}"
  exit 0
fi
echo "--- 3/3 submitting ---"
if [[ -n "$gpu" ]]; then
  if [[ ! "$gpu" =~ ^[A-Za-z0-9|$.-]+$ ]]; then echo "--gpu: letters, digits and | $ . - only" >&2; exit 2; fi
  # -append lands just before eval_gpu.sub's queue line, so it overrides the file's require_gpus.
  export CONDOR_ARGS="${CONDOR_ARGS:-} -append 'require_gpus = regexp(\"${gpu}\", DeviceName)'"
  echo "GPUs pinned for this submission: regexp(\"${gpu}\", DeviceName)"
fi
SUB_FILE="$sub_file" ./cluster/cluster_submit.sh "$remote_name"
echo "Watch:   ssh ${SUBMIT_HOST} condor_q"
echo "Follow:  ssh ${SUBMIT_HOST} tail -f ${REMOTE_HOME}/${remote_name}/cluster/logs/<cluster>_0.out"
echo "Fetch:   ./cluster/copy_to_local.sh ${remote_name}"
