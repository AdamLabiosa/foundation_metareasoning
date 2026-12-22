"""Premise checks to run before the expensive experiments.

  1. plan_value:  on each domain, a fresh sub-agent learning ID tasks with the planner always on vs never on.
                  Plans should speed learning up.
  2. ood_premise: the pretrained sub-agent (the shared recipe, ID only), evaluated plan-free on held-out ID layouts
                  vs OOD. OOD should show lower success and, ideally, higher action entropy. That is what the
                  meta-agent has to detect from the probabilities alone.
  3. cost_sweep:  meta-agents trained with call_cost in sanity.costs. The call rate should fall as the cost rises.
  4. throughput:  steps/s for the main stage types (printed by every stage).

    uv run python -m meta_agents.sanity scale=local sanity.domains=[rooms,maze]
Writes sanity_summary.json, train_metrics.csv, eval_sanity.csv in out_dir.
"""

from __future__ import annotations

from pathlib import Path

import hydra
import numpy as np
from omegaconf import DictConfig

from meta_agents.common import Pipeline, policy, pretrain_sub, save_params, train_config


def run_sanity(cfg: DictConfig) -> dict:
    pl = Pipeline(cfg, Path(cfg.out_dir))
    sc = cfg.sanity
    lam, beta = float(cfg.reward.call_cost), float(cfg.reward.follow_beta)
    summary = {}
    for d in sc.domains:
        di = pl.dom(d)
        res = summary.setdefault(d, {})
        # 1. plan value (+ the pretrained sub-agent for 2 and 3)
        subs = {}
        for name in sc.plan_value_policies:
            if name == "pretrain":
                subs[name], df = pretrain_sub(pl, d, label="plan_value", check="plan_value", policy=name)
            else:
                tcfg = train_config(cfg, (di,), sub_learn=True, meta_learn=False)
                sub0, meta0 = pl.fresh(tcfg)
                hp = dict(call_cost=lam, follow_beta=beta, p_ood=0.0, id_split=0, **policy(name))
                subs[name], _, m = pl.run(tcfg, cfg.steps.sub_pretrain, sub0, meta0, hp,
                                          label=f"plan_value {d} {name}")
                df = pl.log_training(m, tcfg, lam, check="plan_value", domain=d, policy=name)
            last = df[df["update"] > 0.8 * df["update"].max()]
            res[f"plan_value/{name}/success_last20pct"] = float(last["id_plan/success"].mean())
            res[f"plan_value/{name}/exam_success_last20pct"] = float(last["id_exam/success"].mean())
            # steps until success >= 0.5 (seed-mean curve)
            curve = df.groupby("env_steps")["id_plan/success"].mean()
            hit = curve[curve >= 0.5]
            res[f"plan_value/{name}/steps_to_0.5"] = float(hit.index[0]) if len(hit) else None
        sub = subs.get("pretrain", subs.get("always"))
        save_params(pl.out / "checkpoints" / f"sub_{d}.msgpack", sub)

        # 2. OOD premise: plan-free on held-out ID vs OOD
        tcfg = train_config(cfg, (di,), sub_learn=False, meta_learn=False)
        _, meta0 = pl.fresh(tcfg)
        hp = dict(call_cost=lam, follow_beta=beta, p_ood=0.5, id_split=1, exam_frac=1.0, **policy("never"))
        _, _, m = pl.run(tcfg, cfg.steps.eval, sub, meta0, hp, label=f"ood_premise {d}")
        pl.log_eval("eval_sanity", m, lam, check="ood_premise", domain=d)
        s = pl.eval_summary(m, lam)
        for k in ("id_exam/success", "ood_exam/success", "id/exam_entropy", "ood/exam_entropy",
                  "id_exam/length", "ood_exam/length"):
            res[f"ood_premise/{k}"] = float(np.nanmean(s[k]))
        # the same with the planner always on: how much plans rescue OOD
        hp = dict(call_cost=lam, follow_beta=beta, p_ood=0.5, id_split=1, exam_frac=0.0, **policy("always"))
        _, _, m = pl.run(tcfg, cfg.steps.eval, sub, meta0, hp)
        pl.log_eval("eval_sanity", m, lam, check="plan_always", domain=d)
        s = pl.eval_summary(m, lam)
        res["ood_premise/id_plan_always/success"] = float(np.nanmean(s["id_plan/success"]))
        res["ood_premise/ood_plan_always/success"] = float(np.nanmean(s["ood_plan/success"]))

        # 3. call-cost sweep
        for cost in sc.costs:
            tcfg = train_config(cfg, (di,), sub_learn=False, meta_learn=True)
            _, meta0 = pl.fresh(tcfg)
            hp = dict(call_cost=float(cost), follow_beta=beta, p_ood=cfg.exp1.p_ood_meta, id_split=0,
                      sub_ood_weight=0.0, **policy("learned"))
            _, _, m = pl.run(tcfg, cfg.steps.meta_train, sub, meta0, hp, label=f"cost_sweep {d} {cost}")
            df = pl.log_training(m, tcfg, float(cost), check="cost_sweep", domain=d, policy=f"cost_{cost}")
            last = df[df["update"] > 0.8 * df["update"].max()]
            res[f"cost_sweep/{cost}/id_calls"] = float(last["id_plan/calls"].mean())
            res[f"cost_sweep/{cost}/ood_calls"] = float(last["ood_plan/calls"].mean())
            # per step too: OOD episodes run longer (they time out), which inflates calls per episode
            res[f"cost_sweep/{cost}/id_calls_per_step"] = float(last["id/charged"].mean())
            res[f"cost_sweep/{cost}/ood_calls_per_step"] = float(last["ood/charged"].mean())
            res[f"cost_sweep/{cost}/id_rate_goal_seen"] = float(last["id/call_rate_goal_seen"].mean())
            res[f"cost_sweep/{cost}/id_rate_goal_unseen"] = float(last["id/call_rate_goal_unseen"].mean())
            res[f"cost_sweep/{cost}/id_success"] = float(last["id_plan/success"].mean())
            res[f"cost_sweep/{cost}/ood_success"] = float(last["ood_plan/success"].mean())
        pl.save_json("sanity_summary.json", summary)
        print(f"[sanity {d}]", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items()}, flush=True)
    pl.finish()
    return summary


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    run_sanity(cfg)


if __name__ == "__main__":
    main()
