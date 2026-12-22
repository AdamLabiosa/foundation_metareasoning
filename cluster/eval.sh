#!/usr/bin/env bash
# One CHTC job: unpack the code, run the command, collect the outputs.
# Adapted from ../llm_planner_metareasoning/cluster/eval.sh (no LLM server here).
#
#   eval.sh <star_separated_command> <cluster_id> <process_id>
#
# The command is one line of commands.txt with "*" for spaces (HTCondor passes it as one argument). Leading
# KEY=VALUE parts are exported, not run. The command writes under outputs/chtc/, which comes home as
# <cluster>_<proc>_results/<cluster>_<proc>_chtc/.
set -euo pipefail

if [[ $# -lt 3 ]]; then
  echo "Usage: $0 <star_separated_command> <cluster_id> <process_id>" >&2
  exit 2
fi

cmd_arg="$1"
job_id="${2}_${3}"
initial_dir="$(pwd)"
STAGING_DIR="${STAGING_DIR:-/staging/l/labiosa}"  # overridable only for local testing

WORK_DIR="${initial_dir}/${job_id}_work"
RESULTS_PATH="${initial_dir}/${job_id}_results"
OUTPUT_PATH="outputs/chtc"

collect_results() {
  mkdir -p "${RESULTS_PATH:?}"
  if [[ -d "${WORK_DIR:?}/${OUTPUT_PATH}" ]]; then
    rm -rf "${RESULTS_PATH:?}/${job_id:?}_chtc"
    mv "${WORK_DIR:?}/${OUTPUT_PATH}" "${RESULTS_PATH:?}/${job_id:?}_chtc"
  fi
  # HTCondor refuses to transfer symlinks to directories (wandb leaves some).
  find "${RESULTS_PATH:?}" -type l -delete 2>/dev/null || true
  rm -rf "${WORK_DIR:?}"
}
trap collect_results EXIT

# ---- the command: leading KEY=VALUE parts are environment ----
IFS='*' read -r -a cmd_parts <<< "${cmd_arg}"
while [[ ${#cmd_parts[@]} -gt 0 && "${cmd_parts[0]}" =~ ^[A-Z_][A-Z0-9_]*= ]]; do
  export "${cmd_parts[0]}"
  echo "env: ${cmd_parts[0]}"
  cmd_parts=("${cmd_parts[@]:1}")
done
echo "Python command: ${cmd_parts[*]}"

# ---- code ----
CODE_TARBALL="$(tr -d '\r\n' < "${initial_dir}/code_tarball_name.txt")"
if [[ ! -f "${STAGING_DIR}/${CODE_TARBALL}" ]]; then
  echo "Code bundle ${STAGING_DIR}/${CODE_TARBALL} is missing - re-run cluster/copy_to_cluster.sh." >&2
  exit 1
fi
mkdir -p "${WORK_DIR}"
cd "${WORK_DIR}"
cp "${STAGING_DIR}/${CODE_TARBALL}" .
tar -xzf "${CODE_TARBALL}"
rm -f "./${CODE_TARBALL}"
export PYTHONPATH="${WORK_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

# The image is read-only under Apptainer: every cache lives in the scratch dir.
export HOME="${WORK_DIR}/home"
export XDG_CACHE_HOME="${WORK_DIR}/cache"
export MPLCONFIGDIR="${XDG_CACHE_HOME}/matplotlib"
mkdir -p "${HOME}" "${MPLCONFIGDIR}"
# JAX_PLATFORMS comes from the job's command (gen_commands.py: cpu for the CPU pool, cuda for the GPU pool, so
# a GPU job never falls back to the CPU silently). On the CPU, keep XLA's threads to the cores HTCondor gave us.
export JAX_PLATFORMS="${JAX_PLATFORMS:-cpu}"
if [[ "${JAX_PLATFORMS}" == "cpu" ]]; then
  ncpu="${_CONDOR_REQUEST_CPUS:-${OMP_NUM_THREADS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu)}}"
  export XLA_FLAGS="${XLA_FLAGS:-} --xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=${ncpu}"
  export OMP_NUM_THREADS="${ncpu}"
  echo "CPU job: ${ncpu} threads"
fi

python3 --version
python3 -c "import meta_agents, jax; print('repo importable; JAX devices:', jax.devices())"
if [[ "${JAX_PLATFORMS}" != "cpu" ]]; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
fi

# ---- wandb (optional; the key arrives through transfer_input_files) ----
if [[ -f "${initial_dir}/.wandb_key" ]]; then
  WANDB_API_KEY="$(tr -d '\r\n' < "${initial_dir}/.wandb_key")"
  export WANDB_API_KEY
  export WANDB_DIR="${WORK_DIR}/${OUTPUT_PATH}/wandb"
  mkdir -p "${WANDB_DIR}"
fi

# ---- run ----
"${cmd_parts[@]}"
