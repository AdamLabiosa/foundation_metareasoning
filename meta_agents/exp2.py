"""Exp 2: a teacher meta-agent whose plans get distilled into the sub-agent's model-free behavior.

Per domain in exp2.domains:
  1. pretrain_sub: ID only, the shared recipe (`pretrain.*`), so OOD starts out novel.
  2. train_meta:   an Exp 1 meta-agent (pure meta-reasoner, sub-agent frozen), for the `frozen_meta` condition.
  3. conditions:   from the pretrained sub-agent, it keeps learning on ID + OOD with
                     - the plan-follow bonus (beta),
                     - distillation: alpha * KL(sg[pi(.|o,plan)] || pi(.|o,no plan)) on plan-visible steps,
                     - plan dropout,
                     - exam episodes (exam_frac) with the planner disabled: plan-free competence.
                   The planner is called by:
                     teacher            learned, reward + eta * KL(pi(.|o,plan) || pi(.|o,no plan)) (disagreement)
                     pure_meta          learned, eta = 0
                     frozen_meta        the Exp 1 meta-agent, frozen
                     always / never     heuristics
                     random_matched     random at the teacher's call rate
                     teacher_no_distill the teacher without the distillation loss (alpha = 0)
  4. final eval:   plan-free (all-exam) episodes on held-out ID layouts and OOD.

Primary metric (train_metrics.csv): ood_exam/success against env_steps and against cumulative planner calls.

    uv run python -m meta_agents.exp2 scale=local
"""

from __future__ import annotations

from pathlib import Path

import hydra
import numpy as np
from omegaconf import DictConfig

from meta_agents.common import (
    Pipeline,
    load_or_pretrain_sub,
    load_or_train_meta,
    policy,
    save_params,
    train_config,
)


def run_exp2(cfg: DictConfig) -> Pipeline:
    pl = Pipeline(cfg, Path(cfg.out_dir))
    ck = pl.out / "checkpoints"
    lam = float(cfg.reward.call_cost)
    e2 = cfg.exp2
    conds = list(e2.conditions)

    for d in e2.domains:
        di = pl.dom(d)
        # 1. pretrained sub-agent; 2. the Exp 1-style meta-agent (for frozen_meta)
        sub_d = load_or_pretrain_sub(pl, d, stage="pretrain_sub", condition="-")
        meta_d = None
        if "frozen_meta" in conds:
            meta_d = load_or_train_meta(pl, f"meta_{d}", [d], {d: sub_d}, condition="-")

        # 3. conditions
        base = dict(call_cost=lam, follow_beta=float(e2.follow_beta), p_ood=float(e2.p_ood), id_split=0,
                    exam_frac=float(e2.exam_frac), sub_ood_weight=1.0, distill_alpha=float(e2.distill_alpha))
        teacher_rate = None
        order = [c for c in conds if c != "random_matched"] + (["random_matched"] if "random_matched" in conds else [])
        finals = {}
        for c in order:
            learn_meta = c in ("teacher", "pure_meta", "teacher_no_distill")
            tcfg = train_config(cfg, (di,), sub_learn=True, meta_learn=learn_meta, compute_noplan=True,
                                plan_dropout=float(e2.plan_dropout))
            _, meta0 = pl.fresh(tcfg)
            hp = dict(base)
            if c == "teacher":
                hp.update(teach_eta=float(e2.teach_eta), **policy("learned"))
            elif c == "teacher_no_distill":
                hp.update(teach_eta=float(e2.teach_eta), distill_alpha=0.0, **policy("learned"))
            elif c == "pure_meta":
                hp.update(teach_eta=0.0, **policy("learned"))
            elif c == "frozen_meta":
                meta0 = meta_d
                hp.update(**policy("learned"))
            elif c == "random_matched":
                rate = teacher_rate if teacher_rate is not None else float(cfg.pretrain.call_rate)
                hp.update(**policy("random", rate=rate))
            else:
                hp.update(**policy(c))
            sub_c, meta_c, m = pl.run(tcfg, cfg.steps.exp2, sub_d, meta0, hp, label=f"exp2 {d} {c}")
            df = pl.log_training(m, tcfg, lam, stage="exp2", domain=d, condition=c)
            if c == "teacher":
                teacher_rate = pl.call_decision_rate(m)
                print(f"  teacher call rate (per eligible step): {teacher_rate:.3f}")
            save_params(ck / f"exp2_{d}_{c}_sub.msgpack", sub_c)
            finals[c] = sub_c
            # 4. plan-free exam on held-out ID layouts + OOD
            etcfg = train_config(cfg, (di,), sub_learn=False, meta_learn=False)
            ehp = dict(base, id_split=1, exam_frac=1.0, **policy("never"))
            _, _, em = pl.run(etcfg, cfg.steps.eval, sub_c, meta0, ehp)
            pl.log_eval("eval_exp2", em, lam, domain=d, condition=c)
            s = pl.eval_summary(em, lam)
            print(f"  plan-free exam: id {np.nanmean(s['id_exam/success']):.2f} "
                  f"ood {np.nanmean(s['ood_exam/success']):.2f} | training calls/ep (last 10%): "
                  f"{df[df["update"] > 0.9 * df["update"].max()]["all_plan/calls"].mean():.2f}", flush=True)
    pl.finish()
    return pl


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    run_exp2(cfg)


if __name__ == "__main__":
    main()
