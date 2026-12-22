"""Figures from run directories (local outputs or fetched CHTC results).

    uv run python scripts/plot.py <dir> [<dir> ...]      # searched recursively for run dirs
Writes PNGs into <first dir>/figures/ and prints the key tables.

Exp 1 (eval_exp1.csv):  zero-shot score per held-out domain (never = 0, in-domain meta = 1) vs the baselines;
                        calls on ID vs OOD episodes and with the goal in / out of view; P(call | entropy);
                        finetune-vs-scratch curves; success vs calls (a call-cost grid of runs traces a Pareto
                        front); fresh-learner curves.
Exp 2 (train_metrics.csv, stage=exp2): plan-free OOD exam success vs env steps and vs cumulative planner calls;
                        calls/episode over training; final plan-free exam (eval_exp2.csv).
Sanity:                 plan-value curves and the call-cost sweep.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

COLORS = plt.rcParams["axes.prop_cycle"].by_key()["color"]


def load(dirs: list[Path], name: str) -> pd.DataFrame:
    frames = []
    for d in dirs:
        for f in sorted(d.rglob(name)):
            df = pd.read_csv(f)
            cfg_path = f.parent / "config.yaml"
            run = str(f.parent.relative_to(d)) if f.parent != d else f.parent.name
            df["run"] = run
            if cfg_path.exists():
                cfg = yaml.safe_load(cfg_path.read_text())
                df["call_cost"] = cfg["reward"]["call_cost"]
                df["plan_delay"] = cfg["env"]["plan_delay"]
            frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def smooth(y, k=5):
    y = np.asarray(y, float)
    if len(y) < k:
        return y
    return pd.Series(y).rolling(k, min_periods=1).mean().to_numpy()


def save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out / name, dpi=130)
    plt.close(fig)
    print(f"  wrote {out / name}")


# ------------------------------------------------------------------------------------------------- Exp 1
SCORE = "all_plan/cost_adj_return"
EXP1_POLICIES = (  # label, row selector on the per-target table
    ("zero-shot meta", lambda q: (q.policy == "learned") & (q.kind == "zero_shot")),
    ("in-domain meta", lambda q: (q.policy == "learned") & (q.kind == "in_domain")),
    ("entropy τ (source)", lambda q: q.kind == "heuristic_source"),
    ("entropy τ (in-domain)", lambda q: q.kind == "heuristic_in_domain"),
    ("random (matched)", lambda q: q.kind == "baseline_matched"),
    ("periodic (best)", lambda q: q.policy.str.startswith("periodic")),
    ("always", lambda q: q.policy == "always"),
)


def exp1(ev: pd.DataFrame, hist: pd.DataFrame, tm: pd.DataFrame, out: Path):
    for run, e in ev.groupby("run"):
        tag = run.replace("/", "_")
        g = e.groupby(["target", "policy", "source", "kind"], as_index=False).mean(numeric_only=True)
        held_out = list(dict.fromkeys(g[g.kind == "zero_shot"].target))
        if not held_out:
            continue

        def row(t, sel, col):
            q = g[g.target == t]
            r = q[sel(q)]
            if not len(r):
                return np.nan
            if sel is EXP1_POLICIES[5][1] and r[SCORE].notna().any():  # periodic: the best k
                r = r.loc[[r[SCORE].idxmax()]]
            return r[col].mean()

        # normalized zero-shot score per held-out domain: never = 0, in-domain meta = 1
        fig, ax = plt.subplots(figsize=(2.2 * len(held_out) + 2, 3.8))
        width = 0.8 / len(EXP1_POLICIES)
        print(f"\n[exp1 {run}] normalized cost-adjusted return (never = 0, in-domain meta = 1)")
        for i, (label, sel) in enumerate(EXP1_POLICIES):
            vals = []
            for t in held_out:
                never = row(t, lambda q: q.policy == "never", SCORE)
                ind = row(t, EXP1_POLICIES[1][1], SCORE)
                v = row(t, sel, SCORE)
                vals.append((v - never) / (ind - never) if abs(ind - never) > 1e-6 else np.nan)
            ax.bar(np.arange(len(held_out)) + (i - len(EXP1_POLICIES) / 2 + 0.5) * width, vals, width,
                   label=label, color=COLORS[i % len(COLORS)])
            print(f"  {label:24s} " + "  ".join(f"{t}={v:+.2f}" for t, v in zip(held_out, vals)))
        ax.axhline(0, color="k", lw=0.8)
        ax.axhline(1, color="k", lw=0.8, ls="--")
        ax.set_xticks(range(len(held_out)), held_out)
        ax.set_ylabel("normalized cost-adjusted return")
        src = g[g.kind == "zero_shot"].source.iloc[0]
        ax.set_title(f"Zero-shot transfer of the meta-agent trained on {src}")
        ax.legend(fontsize=7, ncol=2)
        save(fig, out, f"exp1_zero_shot_{tag}.png")

        # calls on ID vs OOD episodes, and call timing (goal in view vs not), per held-out domain
        main = EXP1_POLICIES[:5]
        fig, axes = plt.subplots(2, len(held_out), figsize=(4 * len(held_out), 6.4), squeeze=False)
        print(f"\n[exp1 {run}] calls/step ID | OOD, P(call) goal seen | unseen, success ID | OOD")
        for j, t in enumerate(held_out):
            x = np.arange(len(main))
            for k, (split, col) in enumerate((("id", COLORS[0]), ("ood", COLORS[1]))):
                axes[0][j].bar(x + (k - 0.5) * 0.4, [row(t, sel, f"{split}/charged") for _, sel in main], 0.4,
                               color=col, label=f"{split.upper()} episodes")
                v = "goal_seen" if k == 0 else "goal_unseen"
                rate = [np.nanmean([row(t, sel, f"{s}/call_rate_{v}") for s in ("id", "ood")]) for _, sel in main]
                axes[1][j].bar(x + (k - 0.5) * 0.4, rate, 0.4, color=COLORS[2 + k],
                               label="goal in view" if k == 0 else "goal out of view")
            for a in axes[:, j]:
                a.set_xticks(x, [m[0] for m in main], rotation=35, ha="right", fontsize=7)
            axes[0][j].set_title(t)
            axes[0][j].set_ylabel("calls / step")
            axes[1][j].set_ylabel("P(call | no request in flight)")
            for label, sel in main:
                print(f"  {t:9s} {label:24s} {row(t, sel, 'id/charged'):.3f} | {row(t, sel, 'ood/charged'):.3f}   "
                      f"{row(t, sel, 'id/call_rate_goal_seen'):.3f} | {row(t, sel, 'id/call_rate_goal_unseen'):.3f}   "
                      f"{row(t, sel, 'id_plan/success'):.2f} | {row(t, sel, 'ood_plan/success'):.2f}")
        axes[0][0].legend(fontsize=7)
        axes[1][0].legend(fontsize=7)
        save(fig, out, f"exp1_calls_{tag}.png")

        # P(call | entropy): zero-shot vs in-domain meta
        h = hist[(hist.run == run) & (hist.policy == "learned")] if len(hist) else pd.DataFrame()
        if len(h):
            fig, axes = plt.subplots(1, len(held_out), figsize=(4 * len(held_out), 3.2), squeeze=False)
            for ax, t in zip(axes[0], held_out):
                for kind, ls in (("zero_shot", "-"), ("in_domain", "--")):
                    for split, col in (("id", COLORS[0]), ("ood", COLORS[1])):
                        q = h[(h.target == t) & (h.kind == kind) & (h.split == split)]
                        if not len(q):
                            continue
                        q = q.groupby("bin", as_index=False)[["steps", "calls"]].sum(numeric_only=True)
                        p = np.where(q.steps > 20, q.calls / q.steps.clip(lower=1), np.nan)
                        ax.plot(q["bin"] / 10 + 0.05, p, ls, color=col, label=f"{kind} {split}")
                ax.set(title=t, xlabel="sub-agent action entropy (normalized)", ylabel="P(call | none in flight)")
            axes[0][0].legend(fontsize=7)
            save(fig, out, f"exp1_call_vs_entropy_{tag}.png")

        # sample efficiency: finetuning the transferred meta-agent vs training from scratch in-domain
        ft = tm[(tm.run == run) & tm.get("stage", pd.Series(dtype=str)).isin(["finetune_meta", "train_meta"])] \
            if len(tm) else pd.DataFrame()
        if len(ft) and (ft.stage == "finetune_meta").any():
            fig, axes = plt.subplots(1, len(held_out), figsize=(4 * len(held_out), 3.3), squeeze=False)
            for ax, t in zip(axes[0], held_out):
                for c_i, (stage, label) in enumerate((("train_meta", "from scratch"),
                                                      ("finetune_meta", "from the transferred meta-agent"))):
                    q = ft[(ft.stage == stage) & (ft.domain == t)]
                    if len(q):
                        c = q.groupby("env_steps").mean(numeric_only=True)
                        ax.plot(c.index, smooth(c[SCORE]), color=COLORS[c_i], label=label)
                ax.axhline(row(t, EXP1_POLICIES[0][1], SCORE), color=COLORS[2], ls=":", label="zero-shot (eval)")
                ax.axhline(row(t, lambda q: q.policy == "never", SCORE), color="k", ls=":", lw=0.8, label="never")
                ax.set(title=t, xlabel="target env steps", ylabel="cost-adjusted return")
            axes[0][0].legend(fontsize=7)
            save(fig, out, f"exp1_finetune_{tag}.png")

    # Pareto across runs (call-cost grid): success vs calls/episode, per target
    g = ev.groupby(["run", "target", "policy", "kind"], as_index=False).mean(numeric_only=True)
    targets = list(dict.fromkeys(g.target))
    fig, axes = plt.subplots(1, len(targets), figsize=(4 * len(targets), 3.6), squeeze=False)
    for ax, t in zip(axes[0], targets):
        q = g[g.target == t]
        for c_i, (label, sel) in enumerate((*EXP1_POLICIES[:4], ("periodic", lambda q: q.policy.str.startswith(
                "periodic")), ("random", lambda q: q.policy.str.startswith("random")),
                ("never / always", lambda q: q.policy.isin(["never", "always"])))):
            r = q[sel(q)]
            ax.scatter(r["all_plan/calls"], r["all_plan/success"], s=18, color=COLORS[c_i % len(COLORS)],
                       label=label, alpha=0.8)
        ax.set(title=t, xlabel="planner calls / episode", ylabel="success (ID + OOD)")
    axes[0][0].legend(fontsize=7)
    save(fig, out, "exp1_pareto.png")

    # fresh learner
    f = tm[tm.get("stage", pd.Series(dtype=str)) == "fresh_learner"] if len(tm) else pd.DataFrame()
    for run, fr in f.groupby("run") if len(f) else []:
        doms = list(dict.fromkeys(fr.domain))
        fig, axes = plt.subplots(2, len(doms), figsize=(4 * len(doms), 6), squeeze=False)
        for j, d in enumerate(doms):
            for c_i, (cond, q) in enumerate(fr[fr.domain == d].groupby("policy")):
                c = q.groupby("env_steps").mean(numeric_only=True)
                axes[0][j].plot(c.index, smooth(c["all_plan/success"]), color=COLORS[c_i], label=cond)
                axes[1][j].plot(c.index, smooth(c["all_plan/calls"]), color=COLORS[c_i], label=cond)
            axes[0][j].set_title(f"{d}: new sub-agent")
            axes[0][j].set_ylabel("success (ID + OOD)")
            axes[1][j].set_ylabel("calls / episode")
            axes[1][j].set_xlabel("env steps")
        axes[0][0].legend(fontsize=7)
        save(fig, out, f"exp1_fresh_learner_{run.replace('/', '_')}.png")


# ------------------------------------------------------------------------------------------------- Exp 2
def exp2(tm: pd.DataFrame, ev2: pd.DataFrame, out: Path):
    e = tm[tm.stage == "exp2"]
    for (run, d), q in e.groupby(["run", "domain"]):
        tag = f"{run.replace('/', '_')}_{d}"
        fig, axes = plt.subplots(1, 4, figsize=(18, 3.8))
        for c_i, (cond, r) in enumerate(q.groupby("condition")):
            c = r.groupby("env_steps").mean(numeric_only=True)
            col = COLORS[c_i % len(COLORS)]
            axes[0].plot(c.index, smooth(c["ood_exam/success"]), color=col, label=cond)
            calls = (c["id/calls_total"].fillna(0) + c["ood/calls_total"].fillna(0)).cumsum()
            axes[1].plot(calls, smooth(c["ood_exam/success"]), color=col, label=cond)
            axes[2].plot(c.index, smooth(c["ood_plan/calls"]), color=col, label=cond)
            axes[3].plot(c.index, smooth(c["id_exam/success"]), color=col, label=cond)
        axes[0].set(title=f"{d}: plan-free OOD success (exam)", xlabel="env steps", ylabel="success")
        axes[1].set(title="teaching efficiency", xlabel="cumulative planner calls", ylabel="plan-free OOD success")
        axes[1].set_xscale("symlog")
        axes[2].set(title="calls / OOD episode (non-exam)", xlabel="env steps")
        axes[3].set(title="plan-free ID success (exam)", xlabel="env steps")
        axes[0].legend(fontsize=7)
        save(fig, out, f"exp2_{tag}.png")
    if len(ev2):
        g = ev2.groupby(["run", "domain", "condition"], as_index=False).mean(numeric_only=True)
        print("\n[exp2] final plan-free exam success (held-out ID | OOD)")
        for _, r in g.iterrows():
            print(f"  {r['run']:40s} {r['domain']:8s} {r['condition']:20s} {r['id_exam/success']:.2f} | "
                  f"{r['ood_exam/success']:.2f}")


# ------------------------------------------------------------------------------------------------- sanity
def sanity(tm: pd.DataFrame, out: Path):
    pv = tm[tm.check == "plan_value"]
    for run, q in pv.groupby("run"):
        doms = list(dict.fromkeys(q.domain))
        fig, axes = plt.subplots(1, len(doms), figsize=(4 * len(doms), 3.3), squeeze=False)
        for ax, d in zip(axes[0], doms):
            for c_i, (pol, r) in enumerate(q[q.domain == d].groupby("policy")):
                c = r.groupby("env_steps").mean(numeric_only=True)
                ax.plot(c.index, smooth(c["id_plan/success"]), color=COLORS[c_i], label=f"planner {pol}")
            ax.set(title=f"{d}: sub-agent learning (ID)", xlabel="env steps", ylabel="success")
        axes[0][0].legend(fontsize=8)
        save(fig, out, f"sanity_plan_value_{run.replace('/', '_')}.png")
    cs = tm[tm.check == "cost_sweep"]
    for run, q in cs.groupby("run"):
        doms = list(dict.fromkeys(q.domain))
        fig, axes = plt.subplots(1, len(doms), figsize=(4 * len(doms), 3.3), squeeze=False)
        for ax, d in zip(axes[0], doms):
            for c_i, (pol, r) in enumerate(q[q.domain == d].groupby("policy")):
                c = r.groupby("env_steps").mean(numeric_only=True)
                ax.plot(c.index, smooth(c["id_plan/calls"]), color=COLORS[c_i], label=f"{pol} ID")
                ax.plot(c.index, smooth(c["ood_plan/calls"]), "--", color=COLORS[c_i], label=f"{pol} OOD")
            ax.set(title=f"{d}: meta-agent calls", xlabel="env steps", ylabel="calls / episode")
        axes[0][0].legend(fontsize=7)
        save(fig, out, f"sanity_cost_sweep_{run.replace('/', '_')}.png")


def main():
    dirs = [Path(a) for a in sys.argv[1:]] or [Path("outputs")]
    out = dirs[0] / "figures"
    tm = load(dirs, "train_metrics.csv")
    ev = load(dirs, "eval_exp1.csv")
    hist = load(dirs, "eval_exp1_hist.csv")
    ev2 = load(dirs, "eval_exp2.csv")
    if len(ev):
        exp1(ev, hist, tm, out)
    if len(tm) and "stage" in tm and (tm.stage == "exp2").any():
        exp2(tm, ev2, out)
    if len(tm) and "check" in tm:
        sanity(tm, out)


if __name__ == "__main__":
    main()
