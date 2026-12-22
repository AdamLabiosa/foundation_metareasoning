# CHTC runs

Each job runs one whole pipeline (`python -m meta_agents.{exp1,exp2,sanity,bench}`) with JAX. All its seeds are
vmapped in one program, and all its stages depend only on each other, so jobs never wait on each other. This was
adapted from `../llm_planner_metareasoning/cluster`, minus the LLM server.

Jobs go to the **CPU pool** by default (`eval.sub`, 4 cores, 8 GB, `scale=cpu`): no GPU request, so they start
quickly. `--pool gpu` uses `eval_gpu.sub` and `scale=gpu` instead.

## One-time setup

1. **Image**: start Docker Desktop, then
   - CPU pool: `docker buildx build --platform linux/amd64 -t labiosa/rl_meta_agents:0.2.0-cpu --push .`
   - GPU pool (only if needed): add `--build-arg JAX_CUDA=cuda12` and tag `0.2.0-cuda12`.
   - The tag must match `container_image` in `eval.sub` / `eval_gpu.sub`. Bump it on every rebuild.
2. **wandb**: `eval.sub` transfers `~/.wandb_key` from the access point, so the file must exist. Create an empty
   one if you don't use wandb: `touch ~/.wandb_key`. To use wandb, write the key there
   (`printf '%s' '<key>' > ~/.wandb_key && chmod 600 ~/.wandb_key`) and set `WANDB = True` in `gen_commands.py`.

## Each experiment

```bash
./cluster/submit_experiment.sh --small          # every pipeline at tiny scale: proves image + code
./cluster/copy_to_local.sh rl_meta_agents_small
./cluster/submit_experiment.sh --bench          # steps/s at num_envs 64..512 on a CHTC CPU node (bench.json)
./cluster/submit_experiment.sh --sanity         # premise checks, one job per domain (5 jobs)
./cluster/submit_experiment.sh --exp1           # zero-shot from multiroom: cost {0.01,0.03,0.1} x delay {1,3,6} x 3 seed groups
./cluster/submit_experiment.sh --exp1_sources   # each domain in turn as the training domain (5 arms x 3 seed groups)
./cluster/submit_experiment.sh --exp2           # 5 domains x teaching bonus eta {0.1,0.5} x 3 seed groups
./cluster/copy_to_local.sh rl_meta_agents_exp1  # CSVs, configs, JSON, logs; --full adds checkpoints
uv run python scripts/plot.py outputs/chtc_results_<time>/results
```

- **Time per job** (`scale=cpu`, from the M2 benchmark; CHTC cores are usually slower, so budget ~1.5x): Exp 1 is
  about 4–6 h, dominated by pretraining 5 sub-agents.
- **Reusing pretrained sub-agents** saves most of that. Fetch a sanity or Exp 1 run with `--full`, copy its run dir
  to `checkpoints/<name>/` (only `checkpoints/*.msgpack` is needed), and add `init_from=checkpoints/<name>` to the
  arm's overrides in `gen_commands.py`. `copy_to_cluster.sh` ships `checkpoints/`. The sub-agents depend on
  `env.*` (e.g. the plan delay), not on the call cost.
- **Arms and seeds:** edit `cluster/gen_commands.py` (`presets()`, `SEED_GROUPS`). Each seed group is one more job
  of `num_seeds` (2 at `scale=cpu`) vmapped seeds.
- **GPU pool:** `--pool gpu`, optionally `--gpu H100` to pin the GPU type for one submission.
- **`--no-submit`** ships the code and stops. Submit later with `SUB_FILE=eval.sub ./cluster/cluster_submit.sh <remote_folder>`.
- **Following a job live:** `ssh labiosa@ap2001.chtc.wisc.edu tail -f ~/rl_meta_agents_<preset>/cluster/logs/<cluster>_0.out`

## What a job writes

`outputs/chtc/<preset>/<arm>/seed<k>/` comes home as `results/<cluster>_<proc>_results/<cluster>_<proc>_chtc/...`.
The files are the same as a local run: `train_metrics.csv`, `eval_*.csv`, `config.yaml` and `checkpoints/`.

## Testing `eval.sh` without the cluster

```bash
S=$(mktemp -d); mkdir -p $S/staging $S/job
tar -czf $S/staging/code.tar.gz pyproject.toml uv.lock meta_agents; echo code.tar.gz > $S/job/code_tarball_name.txt
uv run python cluster/gen_commands.py --small
(cd $S/job && STAGING_DIR=$S/staging PATH=$PWD/.venv/bin:$PATH \
   bash $OLDPWD/cluster/eval.sh "$(sed -n 4p $OLDPWD/cluster/commands.txt)" 1 0)
```
