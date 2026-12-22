"""Shared pipeline pieces: config -> TrainConfig, banks, running a stage, checkpoints, CSV logging."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from flax import serialization
from omegaconf import DictConfig, OmegaConf

from meta_agents.agents import heuristics as H
from meta_agents.agents.ppo import PPOConfig
from meta_agents.envs import meta_env as M
from meta_agents.envs.gridworld import bank_to_jax
from meta_agents.envs.layouts import make_banks
from meta_agents.train import (
    HIST_BINS,
    TrainConfig,
    aggregate,
    init_params,
    make_hparams,
    make_runner,
    summarize,
)


def train_config(cfg: DictConfig, group_domains, **kw) -> TrainConfig:
    a = cfg.agent
    return TrainConfig(
        num_envs=int(cfg.num_envs),
        num_steps=int(cfg.num_steps),
        group_domains=tuple(int(d) for d in group_domains),
        sub_hidden=int(a.sub_hidden),
        meta_hidden=int(a.meta_hidden),
        init_call_logit=float(a.init_call_logit),
        meta_features=str(a.meta_features),
        sub_ppo=PPOConfig(**OmegaConf.to_container(a.sub_ppo)),
        meta_ppo=PPOConfig(**OmegaConf.to_container(a.meta_ppo)),
        env=M.EnvConfig(**OmegaConf.to_container(cfg.env)),
        **kw,
    )


def build_bank(cfg: DictConfig):
    t = time.time()
    sizes = {"id_train": int(cfg.bank.id_train), "id_test": int(cfg.bank.id_test), "ood": int(cfg.bank.ood)}
    b = make_banks(tuple(cfg.domains), sizes, int(cfg.bank.seed))
    print(f"bank: {len(b['grid'])} layouts over {list(cfg.domains)} in {time.time() - t:.1f}s", flush=True)
    return bank_to_jax(b)


def save_params(path: Path, tree) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(serialization.msgpack_serialize(jax.device_get(tree)))


def load_params(path: Path):
    return jax.tree.map(jnp.asarray, serialization.msgpack_restore(Path(path).read_bytes()))


def slice_group(sub, g: int):
    """[S,G,...] -> [S,1,...] (group g)."""
    return jax.tree.map(lambda x: x[:, g : g + 1], sub)


def stack_groups(subs):
    """list of [S,1,...] -> [S,G,...]."""
    return jax.tree.map(lambda *xs: jnp.concatenate(xs, axis=1), *subs)


@dataclass
class Pipeline:
    cfg: DictConfig
    out: Path
    bank: object = None
    tables: dict = field(default_factory=dict)
    _rng: jax.Array = None
    _wandb: object = None

    def __post_init__(self):
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "config.yaml").write_text(OmegaConf.to_yaml(self.cfg, resolve=True))
        self.bank = build_bank(self.cfg)
        self._rng = jax.random.PRNGKey(int(self.cfg.seed))
        self.domains = list(self.cfg.domains)
        if self.cfg.wandb.enabled:
            import wandb

            self._wandb = wandb.init(
                project=self.cfg.wandb.project, entity=self.cfg.wandb.entity, group=self.cfg.wandb.group,
                name=self.out.name, config=OmegaConf.to_container(self.cfg, resolve=True), dir=str(self.out),
            )

    def rng(self):
        self._rng, k = jax.random.split(self._rng)
        return k

    def dom(self, name: str) -> int:
        return self.domains.index(name)

    def num_updates(self, steps: int, tcfg: TrainConfig) -> int:
        return max(1, int(steps) // tcfg.steps_per_update())

    def fresh(self, tcfg: TrainConfig):
        return init_params(self.rng(), tcfg, int(self.cfg.num_seeds))

    def run(self, tcfg: TrainConfig, steps: int, sub, meta, hp_kw: dict, label: str = ""):
        """One stage over all seeds. Returns (sub, meta, raw metrics [S,U,...])."""
        n = self.num_updates(steps, tcfg)
        runner = make_runner(tcfg, n, self.cfg.runner_mode)
        hp = make_hparams(**hp_kw)
        rngs = jax.random.split(self.rng(), int(self.cfg.num_seeds))
        t = time.time()
        sub, meta, metrics = runner(rngs, sub, meta, hp, self.bank, log_every=int(self.cfg.log_every))
        jax.block_until_ready(metrics)
        dt = time.time() - t
        sps = n * tcfg.steps_per_update() * int(self.cfg.num_seeds) / dt
        if label:
            print(f"[{label}] {n} updates x {tcfg.steps_per_update()} steps x {self.cfg.num_seeds} seeds "
                  f"in {dt:.0f}s ({sps:,.0f} steps/s)", flush=True)
        return sub, meta, jax.device_get(metrics)

    # ---------------------------------------------------------------------------------------------- logging
    def log_training(self, metrics, tcfg: TrainConfig, call_cost: float, **tags) -> pd.DataFrame:
        """Per-update training curves (one row per seed x update), appended to train_metrics.csv."""
        scalars = {k: v for k, v in metrics.items() if not k.startswith("hist")}
        s = summarize(scalars, call_cost)
        S, U = np.asarray(next(iter(s.values()))).shape[:2]
        recs = []
        for i in range(S):
            for u in range(U):
                r = {**tags, "seed": i, "update": u + 1, "env_steps": (u + 1) * tcfg.steps_per_update()}
                r.update({k: float(np.asarray(v)[i, u]) for k, v in s.items()})
                recs.append(r)
        df = pd.DataFrame(recs)
        self._append("train_metrics.csv", df)
        if self._wandb is not None:
            prefix = "/".join(str(v) for v in tags.values())
            for u in range(U):
                row = df[(df.seed == 0) & (df.update == u + 1)].iloc[0]
                self._wandb.log({f"{prefix}/{k}": row[k] for k in s if np.isfinite(row[k])})
        return df

    def eval_summary(self, metrics, call_cost: float) -> dict:
        """Aggregate an eval run's updates: dict of arrays with a leading seed axis."""
        agg = aggregate({k: v for k, v in metrics.items() if not k.startswith("hist")}, axis=1)
        return summarize(agg, call_cost)

    def log_eval(self, name: str, metrics, call_cost: float, **tags) -> pd.DataFrame:
        s = self.eval_summary(metrics, call_cost)
        S = len(np.asarray(s["id_plan/episodes"]))
        recs = []
        for i in range(S):
            r = {**tags, "seed": i}
            r.update({k: float(np.asarray(v)[i]) for k, v in s.items() if not k.startswith(("sub/", "meta/"))})
            recs.append(r)
        df = pd.DataFrame(recs)
        self._append(f"{name}.csv", df)
        # P(call | entropy) histograms, summed over updates and seeds
        hrecs = []
        for split in ("all", "id", "ood"):
            key = "hist" if split == "all" else f"hist_{split}"
            steps = np.asarray(metrics[f"{key}/steps"]).sum(axis=(0, 1))
            calls = np.asarray(metrics[f"{key}/calls"]).sum(axis=(0, 1))
            for b in range(HIST_BINS):
                hrecs.append({**tags, "split": split, "bin": b, "entropy_lo": b / HIST_BINS,
                              "steps": float(steps[b]), "calls": float(calls[b])})
        self._append(f"{name}_hist.csv", pd.DataFrame(hrecs))
        return df

    def _append(self, name: str, df: pd.DataFrame) -> None:
        """Stages log different columns: keep each table whole and rewrite it with the union of columns."""
        self.tables.setdefault(name, []).append(df)
        pd.concat(self.tables[name], ignore_index=True).to_csv(self.out / name, index=False)

    def call_decision_rate(self, metrics) -> float:
        """P(call | eligible step) of a policy, averaged over seeds (to match a random caller to it)."""
        steps = np.asarray(metrics["hist/steps"]).sum()
        calls = np.asarray(metrics["hist/calls"]).sum()
        return float(calls / max(steps, 1.0))

    def save_json(self, name: str, obj) -> None:
        (self.out / name).write_text(json.dumps(obj, indent=2))

    def finish(self):
        if self._wandb is not None:
            self._wandb.finish()
        print(f"done: {self.out}", flush=True)


def pretrain_sub(pl: Pipeline, domain: str, label: str = "pretrain_sub", **tags):
    """The sub-agent's ID-only pretraining recipe (`pretrain.*`), shared by Exp 1, Exp 2 and the sanity checks."""
    cfg, e1 = pl.cfg, pl.cfg.pretrain
    alpha = float(e1.distill_alpha)
    tcfg = train_config(cfg, (pl.dom(domain),), sub_learn=True, meta_learn=False, compute_noplan=alpha > 0,
                        plan_dropout=float(e1.plan_dropout))
    sub0, meta0 = pl.fresh(tcfg)
    hp = dict(call_cost=float(cfg.reward.call_cost), follow_beta=float(cfg.reward.follow_beta), p_ood=0.0,
              id_split=0, exam_frac=float(e1.exam_frac), distill_alpha=alpha,
              **policy("random", rate=e1.call_rate))
    sub, _, m = pl.run(tcfg, cfg.steps.sub_pretrain, sub0, meta0, hp, label=f"{label} {domain}")
    df = pl.log_training(m, tcfg, float(cfg.reward.call_cost), domain=domain, **tags)
    return sub, df


def policy(kind: str, **kw) -> dict:
    return {
        "learned": H.learned,
        "never": H.never,
        "always": H.always,
        "random": lambda: H.random_rate(kw["rate"]),
        "entropy": lambda: H.entropy_threshold(kw["tau"]),
        "periodic": lambda: H.periodic(kw["k"]),
    }[kind]()


def load_or_pretrain_sub(pl: Pipeline, domain: str, **tags):
    """The domain's pretrained sub-agent: from `init_from` if it has one, else pretrained now (and saved)."""
    src = Path(pl.cfg.init_from) / "checkpoints" if pl.cfg.init_from else None
    if src is not None and (src / f"sub_{domain}.msgpack").exists():
        print(f"[pretrain_sub {domain}] loaded from {src}", flush=True)
        return load_params(src / f"sub_{domain}.msgpack")
    sub, _ = pretrain_sub(pl, domain, **tags)
    save_params(pl.out / "checkpoints" / f"sub_{domain}.msgpack", sub)
    return sub


def load_or_train_meta(pl: Pipeline, name: str, domains: list[str], subs: dict, steps=None, meta_init=None,
                       stage: str = "train_meta", **tags):
    """A meta-agent trained (sub-agents frozen, never learning from OOD) on the ID/OOD mix of `domains` at once.

    Loaded from `init_from` when it holds checkpoints/<name>.msgpack. `meta_init` starts from given params.
    """
    cfg = pl.cfg
    src = Path(cfg.init_from) / "checkpoints" if cfg.init_from else None
    if src is not None and meta_init is None and (src / f"{name}.msgpack").exists():
        print(f"[{stage} {name}] loaded from {src}", flush=True)
        return load_params(src / f"{name}.msgpack")
    lam = float(cfg.reward.call_cost)
    tcfg = train_config(cfg, [pl.dom(d) for d in domains], sub_learn=False, meta_learn=True)
    _, meta0 = pl.fresh(tcfg)
    if meta_init is not None:
        meta0 = meta_init
    hp = dict(call_cost=lam, follow_beta=float(cfg.reward.follow_beta), p_ood=float(cfg.exp1.p_ood_meta),
              id_split=0, sub_ood_weight=0.0, **policy("learned"))
    sub_g = stack_groups([subs[d] for d in domains])
    _, meta, m = pl.run(tcfg, steps or cfg.steps.meta_train, sub_g, meta0, hp, label=f"{stage} {name}")
    pl.log_training(m, tcfg, lam, stage=stage, domain="+".join(domains), **tags)
    save_params(pl.out / "checkpoints" / f"{name}.msgpack", meta)
    return meta
