"""Exp 1: zero-shot transfer of a frozen meta-reasoning policy to held-out domains.

The meta-agent trains on `exp1.train_domains` (default: multiroom) and is then frozen and deployed, with no
further learning, on every other domain in `domains`, each with that domain's own pretrained sub-agent. Since the
meta-agent only sees the sub-agent's action probabilities (sorted, so action identity cannot leak) and two
plan-status bits, the same policy can run anywhere.

Stages (one process, all seeds of each stage at once):
  1. pretrain_sub   per domain: the sub-agent learns ID tasks only, with random planner calls plus plan-free
                    practice (exam episodes, distillation, plan dropout; `pretrain.*`).
  2. meta_src       the meta-agent, trained on the training domain(s) (sub-agents frozen) on an ID/OOD mix.
  3. meta_<d>       reference: a meta-agent trained in-domain on each held-out domain (exp1.in_domain_meta).
                    Defines "1" of the normalized score and gives the from-scratch learning curve.
  4. tune_entropy   the best entropy-threshold caller on the training domain(s) (the zero-shot heuristic
                    baseline), and on each held-out domain (an in-domain-tuned heuristic, for reference).
  5. eval           per domain (held-out ID layouts + OOD) with its sub-agent: the zero-shot meta-agent, the
                    in-domain meta-agent, never, always, periodic, entropy (source-tuned and in-domain-tuned),
                    random at the zero-shot meta-agent's call rate.
  6. finetune       optional (exp1.finetune): the transferred meta-agent keeps learning on each held-out domain;
                    compare its curve with meta_<d>'s from-scratch curve (sample efficiency).
  7. fresh_learner  optional (exp1.fresh_learner): a new sub-agent learns a held-out domain while the frozen
                    transferred meta-agent calls the planner.

Outputs in out_dir: train_metrics.csv (every stage's curves), eval_exp1.csv (+ _hist.csv: P(call | entropy)),
entropy_taus.json, checkpoints/.

    uv run python -m meta_agents.exp1 scale=local
    uv run python -m meta_agents.exp1 scale=cpu 'exp1.train_domains=[maze]' out_dir=outputs/x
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
    stack_groups,
    train_config,
)


def run_exp1(cfg: DictConfig) -> Pipeline:
    pl = Pipeline(cfg, Path(cfg.out_dir))
    lam, beta = float(cfg.reward.call_cost), float(cfg.reward.follow_beta)
    e1 = cfg.exp1
    train_doms = list(e1.train_domains)
    test_doms = [d for d in pl.domains if d not in train_doms]
    assert train_doms and all(d in pl.domains for d in train_doms), "exp1.train_domains must be in domains"
    base_hp = dict(call_cost=lam, follow_beta=beta)
    print(f"[exp1] meta-agent trains on {train_doms}; zero-shot targets {test_doms}", flush=True)

    # 1. sub-agents, one per domain (ID only)
    subs = {d: load_or_pretrain_sub(pl, d, stage="pretrain_sub", source=d, policy="random") for d in pl.domains}

    # 2-3. meta-agents
    meta_src = load_or_train_meta(pl, "meta_src", train_doms, subs, source="+".join(train_doms), policy="learned")
    metas_in = {}
    if e1.in_domain_meta:
        for d in test_doms:
            metas_in[d] = load_or_train_meta(pl, f"meta_{d}", [d], subs, source=d, policy="learned")
    if len(train_doms) == 1:
        metas_in[train_doms[0]] = meta_src

    def evaluate(domains, meta, pol, id_split=1, **tags):
        tcfg = train_config(cfg, [pl.dom(d) for d in domains], sub_learn=False, meta_learn=False)
        hp = dict(base_hp, p_ood=e1.p_ood_eval, id_split=id_split, **pol)
        _, _, m = pl.run(tcfg, cfg.steps.eval, stack_groups([subs[d] for d in domains]), meta, hp)
        if tags:
            pl.log_eval("eval_exp1", m, lam, target="+".join(domains), **tags)
        return m

    # 4. entropy thresholds: tuned on the training domain(s), and in-domain on each target (reference)
    def tune(domains):
        scores = []
        for tau in e1.entropy_taus:
            m = evaluate(domains, meta_src, policy("entropy", tau=tau), id_split=0)
            v = np.asarray(pl.eval_summary(m, lam)["all_plan/cost_adj_return"])
            scores.append(float(v[np.isfinite(v)].mean()) if np.isfinite(v).any() else np.nan)
        scores = np.nan_to_num(np.asarray(scores), nan=-np.inf)
        tau = float(e1.entropy_taus[int(np.argmax(scores))])
        print(f"[tune_entropy {'+'.join(domains)}] tau={tau} scores={np.round(scores, 3).tolist()}", flush=True)
        return tau

    taus = {"source": tune(train_doms)}
    for d in test_doms:
        taus[d] = tune([d])
    pl.save_json("entropy_taus.json", taus)

    # 5. evaluation: held-out domains first, then the training domain(s) themselves
    for t in test_doms + train_doms:
        held_out = t in test_doms
        print(f"[eval {t}{'' if held_out else ' (training domain)'}]", flush=True)
        m_zs = evaluate([t], meta_src, policy("learned"), policy="learned", source="+".join(train_doms),
                        kind="zero_shot" if held_out else "in_domain")
        if held_out and t in metas_in:
            evaluate([t], metas_in[t], policy("learned"), policy="learned", source=t, kind="in_domain")
        evaluate([t], meta_src, policy("never"), policy="never", source="-", kind="baseline")
        evaluate([t], meta_src, policy("always"), policy="always", source="-", kind="baseline")
        for k in e1.periodic_ks:
            evaluate([t], meta_src, policy("periodic", k=k), policy=f"periodic_{k}", source="-", kind="baseline")
        evaluate([t], meta_src, policy("entropy", tau=taus["source"]), policy=f"entropy_{taus['source']}",
                 source="+".join(train_doms), kind="heuristic_source")
        if held_out:
            evaluate([t], meta_src, policy("entropy", tau=taus[t]), policy=f"entropy_{taus[t]}", source=t,
                     kind="heuristic_in_domain")
        rate = pl.call_decision_rate(m_zs)
        evaluate([t], meta_src, policy("random", rate=rate), policy=f"random_{rate:.3f}", source="-",
                 kind="baseline_matched")

    # 6. finetune the transferred meta-agent on each held-out domain (sample efficiency vs meta_<d> from scratch)
    if e1.finetune:
        for d in test_doms:
            load_or_train_meta(pl, f"meta_finetune_{d}", [d], subs, steps=cfg.steps.finetune, meta_init=meta_src,
                               stage="finetune_meta", source="+".join(train_doms), policy="learned")

    # 7. fresh learner: a new sub-agent on a held-out domain, the planner called by the frozen meta-agent
    if e1.fresh_learner:
        for t in test_doms:
            tcfg = train_config(cfg, (pl.dom(t),), sub_learn=True, meta_learn=False)
            conditions = {
                "zero_shot_meta": (meta_src, policy("learned")),
                "never": (meta_src, policy("never")),
                "always": (meta_src, policy("always")),
                "entropy_source": (meta_src, policy("entropy", tau=taus["source"])),
            }
            if t in metas_in:
                conditions["in_domain_meta"] = (metas_in[t], policy("learned"))
            for name, (meta, pol) in conditions.items():
                sub0, _ = pl.fresh(tcfg)
                hp = dict(base_hp, p_ood=e1.p_ood_meta, id_split=0, sub_ood_weight=0.0, **pol)
                _, _, m = pl.run(tcfg, cfg.steps.fresh_sub, sub0, meta, hp, label=f"fresh_learner {t} {name}")
                pl.log_training(m, tcfg, lam, stage="fresh_learner", domain=t, source=name, policy=name)
    pl.finish()
    return pl


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    run_exp1(cfg)


if __name__ == "__main__":
    main()
