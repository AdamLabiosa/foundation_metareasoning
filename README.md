# rl_meta_agents: when to ask a slow planner

The question: how can meta-reasoning (deciding when to spend computation) be learned sample-efficiently? The
first test is **zero-shot transfer**: train a meta-agent in one domain, freeze it, and deploy it unchanged in
held-out domains with different mechanics.

Three parts, in JAX gridworlds (purejaxrl-style PPO, written in this repo, all on the CPU):

- **Sub-agent**: a GRU PPO actor-critic. It sees only a **5×5 window** around itself (`env.view_radius`) plus a
  small vector (has_key, time, its position, and the plan inputs). Reward = task progress +
  `reward.follow_beta` per plan cell it steps onto.
- **Planner**: an oracle that knows the whole map. It computes the shortest route under the true dynamics (what A*
  returns with uniform costs) but hands over only a **local subgoal**. The route stops at the first landmark
  (doorway, junction, lava gap, key, door, goal), at the first cell `env.plan_radius` = 4 away from the caller
  (just past its view), or after `env.plan_max_len` actions. The sub-agent sees the route cells inside its window,
  the suggested next action and the offset to the subgoal. The planner is **asynchronous**: a call at step t
  shows up at t + `env.plan_delay`, computed from the state at the call (so it may be stale).
- **Meta-agent**: a GRU PPO policy deciding call / no call every step. It sees **only** the sub-agent's action
  probabilities, **sorted** (so it cannot learn which action is which, and the same input works in any domain or
  action space), their entropy, how much they changed since the last step, and 2 bits (request in flight, plan
  active). Reward = task progress − `reward.call_cost` per call.

Because the planner sees what the sub-agent cannot, a plan's value changes within an episode: high when the goal is
out of view or at a junction, low when the goal is in sight. The metrics track this (`*/call_rate_goal_seen` vs
`*/call_rate_goal_unseen`; the meta-agent never sees it).

Each domain has **ID** layouts (the family its sub-agent trains on; `id_test` holds out layouts of it) and an
**OOD** family with different structure. All maps are 15×15.

| Domain | Mechanics | ID | OOD |
|---|---|---|---|
| multiroom (meta-agent's training domain) | doorways | 3–4 large rooms (random partition) | 7–9 small rooms, farther starts |
| maze | corridors | perfect maze, goal in a corner | braided (loops), goal inside |
| lava | touching lava ends the episode | 1–2 vertical strips with one gap | horizontal / 3 strips |
| keydoor | the key opens a locked door | vertical wall, key on the start side | horizontal wall, key in a pocket |
| ice | a move onto ice slides until it leaves the ice or hits something | ice patches | a room of ice with rocks |

## Experiments

- **Exp 1, zero-shot transfer** (`meta_agents/exp1.py`):
  1. Every domain gets its own sub-agent, pretrained on ID only.
  2. One meta-agent trains on `exp1.train_domains` (default multiroom) on an ID/OOD mix, then is frozen.
  3. It is evaluated on every other domain with that domain's sub-agent. It is compared with: an in-domain
     meta-agent (the reference "1"), never (the "0"), always, periodic, an entropy threshold tuned on the source
     (the zero-shot heuristic baseline), an entropy threshold tuned in-domain, and random calls at the zero-shot
     meta-agent's rate.
  - Optional: `exp1.finetune` (keep training the transferred meta-agent on each target and compare with training
    from scratch: the sample-efficiency curve) and `exp1.fresh_learner` (the frozen meta-agent guiding a brand-new
    sub-agent).
- **Exp 2, teaching / distillation** (`meta_agents/exp2.py`):
  - The sub-agent keeps learning on ID + OOD with a distillation loss `α·KL(sg[π(·|plan)] ‖ π(·|no plan))`, plan
    dropout, and 20% exam episodes with no planner.
  - The *teacher* meta-agent also gets `η·KL(π(·|plan) ‖ π(·|no plan))` while a plan is visible (the disagreement
    bonus). It is compared with a pure meta-agent, a frozen Exp 1-style meta-agent, always, never, random, and the
    teacher without distillation.
  - Main metric: plan-free OOD exam success against cumulative planner calls.
- **Sanity checks** (`meta_agents/sanity.py`), run first:
  - Plans speed up learning.
  - OOD hurts the plan-free sub-agent.
  - A higher call cost means fewer calls.

## History

The first version (2026-12-19) gave the sub-agent the **full 13×13 grid**. Two lessons from it shaped this one:

- **Plan-reliance:** pretraining with random planner calls alone made the sub-agent useless without plans (Rooms ID:
  100% success with them, 0% without). Pretraining now adds plan-free practice (`pretrain.*`: exam episodes,
  distillation, plan dropout).
- **Confidently wrong OOD:** the sub-agent's action entropy was *lower* on OOD than on ID in every domain. That
  makes a one-step entropy threshold a weak signal.

With the full grid, a plan only made up for the network generalizing poorly, and the meta-agent's job reduced to
spotting OOD episodes. Partial observability fixes both.

## Running locally

```bash
uv sync
uv run pytest                                            # env/planner tests + tiny end-to-end pipelines (~3 min)
uv run python -m meta_agents.sanity scale=local          # premise checks
uv run python -m meta_agents.exp1 scale=local            # outputs/local/exp1_<time>/
uv run python -m meta_agents.exp2 scale=local init_from=outputs/local/exp1_<time>   # reuses its sub-agents/metas
uv run python scripts/plot.py outputs/local              # figures + tables
```

- **Overrides** are Hydra `key=value`, e.g. `reward.call_cost=0.1 env.plan_delay=6 'exp1.train_domains=[maze]'`.
- **Scales:**
  - `scale=tiny`: pipeline check.
  - `scale=local`: an M2, 128 envs, 2 seeds.
  - `scale=cpu`: one CHTC CPU-pool job, 256 envs, 2 seeds, 20M pretraining steps.
  - `scale=gpu`: 512 envs, 8 seeds.
- **Throughput on an M2** (all seeds together): sub-agent pretraining 13–18k steps/s, meta-agent training 45–80k
  steps/s. There are no convolutions (the window is small enough for an MLP encoder), so the CPU runs everything
  well.

## Outputs (per run directory)

- `train_metrics.csv`: one row per stage, seed and update.
  - Episode means per split (`id`/`ood`) × (`plan` episodes | `exam` episodes): success, return, calls,
    cost-adjusted return, length, deaths.
  - Step means: entropy, calls, plan visibility, KL, follow rate, and call rates with the goal in / out of view.
  - The PPO losses.
- `eval_exp1.csv` / `eval_exp2.csv` (plus `_hist.csv`: P(call | entropy bin) per split), `entropy_taus.json`,
  `checkpoints/*.msgpack`, `config.yaml`.

## Cluster (CHTC)

See [cluster/README.md](cluster/README.md). Jobs go to the **CPU pool** by default (no GPU request). Build and push
the CPU image once, run `./cluster/submit_experiment.sh --small` to prove the pipeline, then `--sanity` and
`--exp1`. Fetch results with `./cluster/copy_to_local.sh rl_meta_agents_<preset>`.

## Code map

```
meta_agents/envs/layouts.py    numpy layout generators per domain × split; successor tables (sliding), distance fields
meta_agents/envs/gridworld.py  JAX dynamics (a successor-table lookup) and the egocentric window
meta_agents/envs/planner.py    oracle route to a local subgoal; follow / suggestion / offset / path-map helpers
meta_agents/envs/meta_env.py   env + async planner (pending → active), call accounting, auto-reset
meta_agents/agents/            networks (GRU sub-agent and meta-agent, meta features), PPO losses, heuristic callers
meta_agents/train.py           joint rollout + both recurrent PPO updates; domain groups; loop/fused runners; metrics
meta_agents/common.py          config → TrainConfig, stage runner, shared pretraining, checkpoints, CSV/wandb logging
meta_agents/{exp1,exp2,sanity,bench}.py   pipelines (Hydra entry points)
scripts/plot.py                figures
cluster/                       CHTC submission (adapted from ../llm_planner_metareasoning/cluster)
```
