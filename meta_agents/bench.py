"""Throughput at a few num_envs settings, to choose the GPU scale (cluster: gen_commands.py --bench).

    uv run python -m meta_agents.bench scale=gpu 'bench.num_envs=[256,512,1024]'
Writes bench.json: steps/s (all seeds together) for a sub-agent training stage and a meta-agent training stage.
"""

from __future__ import annotations

import time
from pathlib import Path

import hydra
import jax
from omegaconf import DictConfig, open_dict

from meta_agents.common import Pipeline, policy, train_config
from meta_agents.train import make_hparams, make_runner


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    with open_dict(cfg):
        cfg.domains = ["maze"]
    pl = Pipeline(cfg, Path(cfg.out_dir))
    results = []
    for E in cfg.bench.num_envs:
        with open_dict(cfg):
            cfg.num_envs = int(E)
        for stage, kw, pol in (
            ("sub", dict(sub_learn=True, meta_learn=False), policy("random", rate=0.15)),
            ("meta", dict(sub_learn=False, meta_learn=True), policy("learned")),
            ("exp2", dict(sub_learn=True, meta_learn=True, compute_noplan=True, plan_dropout=0.1),
             policy("learned")),
        ):
            tcfg = train_config(cfg, (0,), **kw)
            n = int(cfg.bench.updates)
            run = make_runner(tcfg, n, cfg.runner_mode)
            sub, meta = pl.fresh(tcfg)
            hp = make_hparams(p_ood=0.5, exam_frac=0.2, distill_alpha=1.0, teach_eta=0.1, **pol)
            rngs = jax.random.split(pl.rng(), int(cfg.num_seeds))
            t = time.time()
            jax.block_until_ready(run(rngs, sub, meta, hp, pl.bank))
            first = time.time() - t
            t = time.time()
            jax.block_until_ready(run(rngs, sub, meta, hp, pl.bank))
            dt = time.time() - t
            sps = n * tcfg.steps_per_update() * int(cfg.num_seeds) / dt
            r = dict(stage=stage, num_envs=int(E), num_seeds=int(cfg.num_seeds), compile_and_run_s=first,
                     run_s=dt, steps_per_s=sps, device=str(jax.devices()[0]))
            print(r, flush=True)
            results.append(r)
            pl.save_json("bench.json", results)
    pl.finish()


if __name__ == "__main__":
    main()
