"""The trainer and the pipelines run end to end at tiny scale (nothing is expected to learn)."""

import jax
import numpy as np
from hydra import compose, initialize_config_module

from meta_agents.agents import heuristics as H
from meta_agents.envs.gridworld import bank_to_jax
from meta_agents.envs.layouts import make_banks
from meta_agents.train import TrainConfig, aggregate, init_params, make_hparams, make_runner, summarize


def test_trainer_runs_both_modes_and_groups():
    bank = bank_to_jax(make_banks(("multiroom", "ice"), {"id_train": 16, "id_test": 8, "ood": 8}, 0))
    tcfg = TrainConfig(num_envs=8, num_steps=16, group_domains=(0, 1), sub_learn=True, meta_learn=True,
                       compute_noplan=True, sub_hidden=32, meta_hidden=16, plan_dropout=0.1)
    sub, meta = init_params(jax.random.PRNGKey(0), tcfg, 2)
    hp = make_hparams(p_ood=0.5, exam_frac=0.2, distill_alpha=1.0, teach_eta=0.1, **H.learned())
    for mode in ("loop", "fused"):
        sub2, meta2, m = make_runner(tcfg, 2, mode)(jax.random.split(jax.random.PRNGKey(1), 2), sub, meta, hp, bank)
        assert jax.tree.leaves(sub2)[0].shape[:2] == (2, 2)
        assert np.asarray(m["id/steps"]).shape == (2, 2)
        s = summarize(aggregate({k: v for k, v in m.items() if not k.startswith("hist")}, axis=1), 0.03)
        assert np.all(np.isfinite(np.asarray(s["sub/pg_loss"])))
        assert np.all(np.isfinite(np.asarray(s["meta/pg_loss"])))


def _cfg(tmp_path, name, *extra):
    with initialize_config_module(config_module="meta_agents.configs", version_base=None):
        return compose("config", overrides=["scale=tiny", f"out_dir={tmp_path / name}", "log_every=0",
                                            "domains=[multiroom,lava,ice]", *extra])


def test_exp1_and_exp2_pipelines(tmp_path):
    from meta_agents.exp1 import run_exp1
    from meta_agents.exp2 import run_exp2

    pl = run_exp1(_cfg(tmp_path, "e1", "exp1.finetune=true", "exp1.fresh_learner=true"))
    for f in ("train_metrics.csv", "eval_exp1.csv", "eval_exp1_hist.csv", "entropy_taus.json",
              "checkpoints/meta_src.msgpack", "checkpoints/meta_lava.msgpack", "checkpoints/sub_ice.msgpack"):
        assert (pl.out / f).exists(), f
    cfg2 = _cfg(tmp_path, "e2", "exp2.domains=[lava]", "exp2.conditions=[teacher,frozen_meta,random_matched]")
    cfg2.init_from = str(pl.out)  # reuses Exp 1's sub-agents and meta-agents
    pl2 = run_exp2(cfg2)
    assert (pl2.out / "eval_exp2.csv").exists()


def test_sanity_pipeline(tmp_path):
    from meta_agents.sanity import run_sanity

    run_sanity(_cfg(tmp_path, "s", "sanity.domains=[ice]", "sanity.costs=[0.03]"))
    assert (tmp_path / "s" / "sanity_summary.json").exists()
