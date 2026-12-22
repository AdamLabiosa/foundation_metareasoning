"""Joint rollout and PPO updates for the sub-agent and the meta-agent (purejaxrl style, both recurrent).

`make_train(tcfg, num_updates)` builds the single-seed program; `make_runner` runs it over a leading seed axis.

Shapes: envs are arranged in G domain groups of E envs ([G,E]). Each group has its own sub-agent (sub params
carry a leading G axis), and every env in the group samples tasks from domain `group_domains[g]`. G > 1 trains
one meta-agent over several domains at once (each with its own frozen sub-agent). The meta-agent is shared
across all G*E envs.

Every step:
  sub forward (GRU) -> probs -> meta obs [sorted probs, entropy, change, in_flight, plan_active]
  -> meta call (learned or heuristic) -> sub samples its action -> env step (planner, follow bonus, auto-reset).
Rewards: sub = r_task + beta * follow
         meta = r_task - lambda * charged_call + eta * KL(pi(.|h,plan) || pi(.|h_noplan)) on plan-visible steps
The plan-free policy pi(.|h_noplan) is the same network run on the same observation stream with the plan inputs
zeroed (its own GRU state). The sub-agent's loss adds alpha * KL(sg[pi(.|plan)] || pi(.|no plan)) on
plan-visible steps (distillation).
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from meta_agents.agents.networks import MetaNet, SubNet, init_meta, init_sub, meta_features
from meta_agents.agents.ppo import PPOConfig, gae, masked_mean, ppo_terms
from meta_agents.envs import meta_env as M
from meta_agents.envs.gridworld import NUM_ACTIONS, VEC_DIM, WIN_CHANNELS, Bank, plan_free_mask

HIST_BINS = 10


@dataclass(frozen=True)
class TrainConfig:
    num_envs: int = 64  # per group
    num_steps: int = 128
    group_domains: tuple[int, ...] = (0,)
    sub_learn: bool = True
    meta_learn: bool = False
    compute_noplan: bool = False  # needed when distill_alpha > 0 or teach_eta > 0
    plan_dropout: float = 0.0
    sub_hidden: int = 128
    meta_hidden: int = 64
    init_call_logit: float = -2.0
    meta_features: str = "sorted"  # sorted | raw (see networks.meta_features)
    sub_ppo: PPOConfig = field(default_factory=PPOConfig)
    meta_ppo: PPOConfig = field(default_factory=lambda: PPOConfig(lr=3e-4))
    env: M.EnvConfig = field(default_factory=M.EnvConfig)

    @property
    def G(self) -> int:
        return len(self.group_domains)

    @property
    def win_shape(self) -> tuple[int, int, int]:
        w = 2 * self.env.view_radius + 1
        return (w, w, WIN_CHANNELS)

    def steps_per_update(self) -> int:
        return self.num_envs * self.num_steps * self.G


class HParams(NamedTuple):
    """Dynamic hyperparameters (traced): changing them never recompiles."""

    call_cost: float = 0.03
    follow_beta: float = 0.02
    teach_eta: float = 0.0
    distill_alpha: float = 0.0
    p_ood: float = 0.0
    id_split: int = 0
    exam_frac: float = 0.0
    sub_ood_weight: float = 1.0  # 0: the sub-agent never learns from OOD episodes
    use_learned: bool = False
    h_always: float = 0.0
    h_rate: float = 0.0
    h_tau: float = 2.0
    h_period: int = 0


def make_hparams(**kw) -> HParams:
    hp = HParams(**kw)
    return HParams(
        *[jnp.asarray(v, dtype=jnp.int32 if isinstance(d, int) and not isinstance(d, bool) else None)
          for v, d in zip(hp, HParams())]
    )


class Transition(NamedTuple):
    win: jax.Array
    vec: jax.Array
    reset: jax.Array  # the env was reset just before this step (GRU states restart)
    action: jax.Array
    sub_logp: jax.Array
    sub_value: jax.Array
    r_sub: jax.Array
    sub_mask: jax.Array
    visible: jax.Array
    meta_obs: jax.Array
    call: jax.Array
    meta_logp: jax.Array
    meta_value: jax.Array
    r_meta: jax.Array
    meta_mask: jax.Array
    done: jax.Array
    # metrics only
    is_ood: jax.Array
    exam: jax.Array
    in_flight: jax.Array
    goal_vis: jax.Array
    ent: jax.Array
    charged: jax.Array
    kl: jax.Array
    follow: jax.Array
    success: jax.Array
    dead: jax.Array
    ep_calls: jax.Array
    ep_return: jax.Array
    ep_len: jax.Array


def make_nets(tcfg: TrainConfig):
    return SubNet(hidden=tcfg.sub_hidden), MetaNet(hidden=tcfg.meta_hidden, init_call_logit=tcfg.init_call_logit)


def init_params(rng, tcfg: TrainConfig, num_seeds: int):
    """Fresh params: sub [S,G,...], meta [S,...]."""
    sub_net, meta_net = make_nets(tcfg)
    ks = jax.random.split(rng, num_seeds * (tcfg.G + 1)).reshape(num_seeds, tcfg.G + 1, -1)
    sub = jax.vmap(jax.vmap(lambda k: init_sub(k, sub_net, tcfg.win_shape, VEC_DIM)))(ks[:, :-1])
    meta = jax.vmap(lambda k: init_meta(k, meta_net))(ks[:, -1])
    return sub, meta


def _optimizer(cfg: PPOConfig):
    return optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm), optax.adam(cfg.lr, eps=1e-5))


def recurrent_ppo(loss_fn, tx, cfg: PPOConfig, params, opt, h0, data, rng):
    """PPO epochs over minibatches of whole env sequences. h0: pytree [B,...]; data: pytree [T,B,...]."""
    B = jax.tree.leaves(h0)[0].shape[0]
    nmb = cfg.num_minibatches

    def epoch(carry, k):
        params, opt = carry
        perm = jax.random.permutation(k, B)
        hs = jax.tree.map(lambda x: x[perm].reshape((nmb, -1, *x.shape[1:])), h0)
        ds = jax.tree.map(
            lambda x: jnp.swapaxes(x[:, perm].reshape((x.shape[0], nmb, -1, *x.shape[2:])), 0, 1), data
        )

        def mb_step(carry, mb):
            params, opt = carry
            (_, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, mb)
            upd, opt = tx.update(grads, opt, params)
            return (optax.apply_updates(params, upd), opt), aux

        (params, opt), aux = jax.lax.scan(mb_step, (params, opt), (hs, ds))
        return (params, opt), aux

    (params, opt), aux = jax.lax.scan(epoch, (params, opt), jax.random.split(rng, cfg.update_epochs))
    return params, opt, jax.tree.map(jnp.mean, aux)


@functools.lru_cache(maxsize=64)
def make_train(tcfg: TrainConfig, num_updates: int):
    sub_net, meta_net = make_nets(tcfg)
    ecfg = tcfg.env
    G, E, T = tcfg.G, tcfg.num_envs, tcfg.num_steps
    N = G * E
    group_domains = jnp.array(tcfg.group_domains, jnp.int32)
    gmask_np, vmask_np = plan_free_mask()
    gmask, vmask = jnp.asarray(gmask_np), jnp.asarray(vmask_np)
    sub_tx, meta_tx = _optimizer(tcfg.sub_ppo), _optimizer(tcfg.meta_ppo)

    def group_slice(tree, g):
        return jax.tree.map(lambda x: x[g], tree)

    def stack(trees):
        return jax.tree.map(lambda *xs: jnp.stack(xs), *trees)

    def sub_step(params, h, win, vec, reset):
        """One step for every group: h [G,E,H], win [G,E,W,W,C] -> (h, logits [G,E,A], value [G,E])."""
        outs = [
            sub_net.apply(group_slice(params, g), h[g], (win[g][None], vec[g][None], reset[g][None]))
            for g in range(G)
        ]
        return (jnp.stack([o[0] for o in outs]), jnp.stack([o[1][0] for o in outs]),
                jnp.stack([o[2][0] for o in outs]))

    def task_params(hp: HParams):
        return M.TaskParams(hp.p_ood, hp.id_split, hp.exam_frac)

    def env_reset(rng, bank, hp):
        ks = jax.random.split(rng, N).reshape(G, E, -1)
        doms = jnp.broadcast_to(group_domains[:, None], (G, E))
        return jax.vmap(jax.vmap(lambda k, d: M.reset(k, bank, d, task_params(hp), ecfg)))(ks, doms)

    def observe(bank, st):
        return jax.vmap(jax.vmap(lambda s: M.observe(bank, s, ecfg)))(st)

    def goal_vis(bank, st):
        return jax.vmap(jax.vmap(lambda s: M.goal_visible(bank, s, ecfg)))(st)

    def build(hp: HParams, bank: Bank):
        def init(rng, sub_params, meta_params):
            rng, k_env = jax.random.split(rng)
            env_state = env_reset(k_env, bank, hp)
            sub_opt = jax.vmap(sub_tx.init)(sub_params)
            meta_opt = meta_tx.init(meta_params)
            sub_h = jnp.zeros((G, E, tcfg.sub_hidden))
            meta_h = jnp.zeros((N, tcfg.meta_hidden))
            prev_probs = jnp.full((G, E, NUM_ACTIONS), 1.0 / NUM_ACTIONS)
            last_done = jnp.ones((G, E), bool)
            return (sub_params, meta_params, sub_opt, meta_opt, env_state, sub_h, sub_h, meta_h, prev_probs,
                    last_done, rng)

        def policy_inputs(st, rng):
            win, vec = observe(bank, st)
            visible = st.active
            if tcfg.plan_dropout > 0:
                drop = jax.random.uniform(rng, (G, E)) < tcfg.plan_dropout
                win = win * jnp.where(drop[..., None, None, None], gmask, 1.0)
                vec = vec * jnp.where(drop[..., None], vmask, 1.0)
                visible = visible & ~drop
            return win, vec, visible

        def env_step(carry, _):
            sub_p, meta_p, env_state, sub_h, sub_h_np, meta_h, prev_probs, last_done, rng = carry
            rng, k_drop, k_call, k_act, k_step, k_h = jax.random.split(rng, 6)
            win, vec, visible = policy_inputs(env_state, k_drop)
            sub_h, logits, value = sub_step(sub_p, sub_h, win, vec, last_done)
            probs = jax.nn.softmax(logits)
            if tcfg.compute_noplan:
                sub_h_np, logits_np, _ = sub_step(sub_p, sub_h_np, win * gmask, vec * vmask, last_done)
                logp = jax.nn.log_softmax(logits)
                kl = (probs * (logp - jax.nn.log_softmax(logits_np))).sum(-1) * visible
            else:
                kl = jnp.zeros((G, E))
            prev = jnp.where(last_done[..., None], probs, prev_probs)
            mobs, ent = meta_features(probs, prev, env_state.pend, env_state.active, tcfg.meta_features)
            meta_h, mlogits, mvalue = meta_net.apply(
                meta_p, meta_h, (mobs.reshape(N, -1)[None], last_done.reshape(N)[None])
            )
            mlogits, mvalue = mlogits[0], mvalue[0]
            learned_call = jax.random.categorical(k_call, mlogits)
            u = jax.random.uniform(k_h, (G, E))
            period = jnp.maximum(hp.h_period, 1)
            h_call = (
                (hp.h_always > 0)
                | (u < hp.h_rate)
                | (ent > hp.h_tau)
                | ((hp.h_period > 0) & (env_state.t % period == 0))
            )
            call = jnp.where(hp.use_learned, learned_call.reshape(G, E), h_call.astype(jnp.int32))
            mlogp = jnp.take_along_axis(jax.nn.log_softmax(mlogits), call.reshape(N, 1), -1)[:, 0]
            action = jax.random.categorical(k_act, logits)
            sub_logp = jnp.take_along_axis(jax.nn.log_softmax(logits), action[..., None], -1)[..., 0]
            gv = goal_vis(bank, env_state)

            ks = jax.random.split(k_step, N).reshape(G, E, -1)
            new_state, info = jax.vmap(
                jax.vmap(lambda k, s, c, a: M.step(k, bank, s, c, a, task_params(hp), ecfg))
            )(ks, env_state, call.astype(bool), action)

            r_sub = info["r_task"] + hp.follow_beta * info["follow"]
            r_meta = info["r_task"] - hp.call_cost * info["charged"] + hp.teach_eta * kl
            tr = Transition(
                win=win.astype(jnp.uint8), vec=vec, reset=last_done, action=action, sub_logp=sub_logp,
                sub_value=value, r_sub=r_sub, sub_mask=jnp.where(env_state.is_ood, hp.sub_ood_weight, 1.0),
                visible=visible.astype(jnp.float32), meta_obs=mobs, call=call,
                meta_logp=mlogp.reshape(G, E), meta_value=mvalue.reshape(G, E), r_meta=r_meta,
                meta_mask=(~env_state.exam).astype(jnp.float32), done=info["done"],
                is_ood=env_state.is_ood, exam=env_state.exam, in_flight=env_state.pend, goal_vis=gv, ent=ent,
                charged=info["charged"], kl=kl, follow=info["follow"], success=info["success"],
                dead=info["dead"], ep_calls=info["ep_calls"], ep_return=info["ep_return"], ep_len=info["ep_len"],
            )
            carry = (sub_p, meta_p, new_state, sub_h, sub_h_np, meta_h, probs, info["done"], rng)
            return carry, tr

        # ------------------------------------------------------------------ sub-agent loss (one group)
        def sub_loss(p, mb):
            (h, h_np), (tr, a, tg) = mb
            win = tr.win.astype(jnp.float32)
            _, logits, value = sub_net.apply(p, h, (win, tr.vec, tr.reset))
            loss, aux = ppo_terms(
                logits, value, tr.action, tr.sub_logp, tr.sub_value, a, tg, tr.sub_mask, tcfg.sub_ppo
            )
            if tcfg.compute_noplan:
                _, logits_np, _ = sub_net.apply(p, h_np, (win * gmask, tr.vec * vmask, tr.reset))
                pt = jax.lax.stop_gradient(jax.nn.softmax(logits))
                kl = (pt * (jnp.log(pt + 1e-8) - jax.nn.log_softmax(logits_np))).sum(-1)
                dl = masked_mean(kl, tr.visible * tr.sub_mask)
                loss = loss + hp.distill_alpha * dl
                aux["distill"] = dl
            else:
                aux["distill"] = jnp.float32(0.0)
            return loss, aux

        def meta_loss(p, mb):
            h, (tr, a, tg) = mb
            _, logits, value = meta_net.apply(p, h, (tr.meta_obs, tr.reset))
            return ppo_terms(logits, value, tr.call, tr.meta_logp, tr.meta_value, a, tg, tr.meta_mask, tcfg.meta_ppo)

        # ------------------------------------------------------------------ one update
        def update_step(runner, _):
            sub_p, meta_p, sub_opt, meta_opt, env_state, sub_h, sub_h_np, meta_h, prev_probs, last_done, rng = runner
            h0_sub, h0_np, h0_meta = sub_h, sub_h_np, meta_h
            carry = (sub_p, meta_p, env_state, sub_h, sub_h_np, meta_h, prev_probs, last_done, rng)
            carry, traj = jax.lax.scan(env_step, carry, None, T)
            _, _, env_state, sub_h, sub_h_np, meta_h, prev_probs, last_done, rng = carry
            rng, k_last, k_sub, k_meta = jax.random.split(rng, 4)
            # bootstrap values (the carries are not advanced)
            win, vec, _ = policy_inputs(env_state, k_last)
            _, logits, last_v_sub = sub_step(sub_p, sub_h, win, vec, last_done)
            probs = jax.nn.softmax(logits)
            prev = jnp.where(last_done[..., None], probs, prev_probs)
            mobs, _ = meta_features(probs, prev, env_state.pend, env_state.active, tcfg.meta_features)
            _, _, last_v_meta = meta_net.apply(meta_p, meta_h, (mobs.reshape(N, -1)[None], last_done.reshape(N)[None]))
            adv_s, tgt_s = gae(
                traj.sub_value, traj.r_sub, traj.done, last_v_sub, tcfg.sub_ppo.gamma, tcfg.sub_ppo.gae_lambda
            )
            flat = lambda x: x.reshape((T, N, *x.shape[3:]))
            adv_m, tgt_m = gae(
                flat(traj.meta_value), flat(traj.r_meta), flat(traj.done), last_v_meta[0],
                tcfg.meta_ppo.gamma, tcfg.meta_ppo.gae_lambda,
            )
            aux = {}
            if tcfg.sub_learn:
                outs = []
                for g, k in enumerate(jax.random.split(k_sub, G)):
                    data = jax.tree.map(lambda x: x[:, g], (traj, adv_s, tgt_s))
                    outs.append(recurrent_ppo(sub_loss, sub_tx, tcfg.sub_ppo, group_slice(sub_p, g),
                                              group_slice(sub_opt, g), (h0_sub[g], h0_np[g]), data, k))
                sub_p = stack([o[0] for o in outs])
                sub_opt = stack([o[1] for o in outs])
                aux.update({f"sub/{k}": v.mean() for k, v in stack([o[2] for o in outs]).items()})
            if tcfg.meta_learn:
                data = (jax.tree.map(flat, traj), adv_m, tgt_m)
                meta_p, meta_opt, maux = recurrent_ppo(meta_loss, meta_tx, tcfg.meta_ppo, meta_p, meta_opt,
                                                       h0_meta, data, k_meta)
                aux.update({f"meta/{k}": v for k, v in maux.items()})
            metrics = {**episode_metrics(traj), **aux}
            runner = (sub_p, meta_p, sub_opt, meta_opt, env_state, sub_h, sub_h_np, meta_h, prev_probs, last_done,
                      rng)
            return runner, metrics

        return init, update_step

    def train(rng, sub_params, meta_params, hp: HParams, bank: Bank):
        init, update_step = build(hp, bank)
        runner = init(rng, sub_params, meta_params)
        runner, metrics = jax.lax.scan(update_step, runner, None, num_updates)
        return runner[0], runner[1], metrics

    def init_fn(rng, sub_params, meta_params, hp: HParams, bank: Bank):
        return build(hp, bank)[0](rng, sub_params, meta_params)

    def update_fn(runner, hp: HParams, bank: Bank):
        return build(hp, bank)[1](runner, None)

    return train, init_fn, update_fn


@functools.lru_cache(maxsize=64)
def make_runner(tcfg: TrainConfig, num_updates: int, mode: str = "auto"):
    """`run(rngs [S,2], sub [S,G,...], meta [S,...], hp, bank, log_every=0) -> (sub, meta, metrics)`, seed axis first.

    mode:
      fused: one program: vmap over seeds, lax.scan over updates (best on a GPU).
      loop:  vmap over seeds, a Python loop over updates of one jitted update step (prints progress; on the CPU
             it is as fast as fused and compiles faster).
      auto:  fused on a GPU, loop on the CPU. "gpu" / "cpu" are accepted for fused / loop.
    """
    mode = {"gpu": "fused", "cpu": "loop"}.get(mode, mode)
    if mode == "auto":
        mode = "loop" if jax.default_backend() == "cpu" else "fused"
    train, init_fn, update_fn = make_train(tcfg, num_updates)
    if mode == "fused":
        vtrain = jax.jit(jax.vmap(train, in_axes=(0, 0, 0, None, None)))

        def run_fused(rngs, sub, meta, hp, bank, log_every=0):
            return vtrain(rngs, sub, meta, hp, bank)

        return run_fused

    init_j = jax.jit(jax.vmap(init_fn, in_axes=(0, 0, 0, None, None)))
    update_j = jax.jit(jax.vmap(update_fn, in_axes=(0, None, None)), donate_argnums=0)

    def run_loop(rngs, sub, meta, hp, bank, log_every=0):
        runner = init_j(rngs, sub, meta, hp, bank)
        ms = []
        for u in range(num_updates):
            runner, m = update_j(runner, hp, bank)
            ms.append(m)
            if log_every and (u + 1) % log_every == 0:
                _log_progress(u + 1, num_updates, m)
        metrics = jax.tree.map(lambda *xs: jnp.stack(xs, axis=1), *ms)
        return runner[0], runner[1], metrics

    return run_loop


def _log_progress(u, n, m):
    m = jax.tree.map(lambda x: np.asarray(x).sum(0), jax.device_get(m))  # summed over seeds

    def r(p):
        e = m[f"{p}/episodes"]
        return f"{m[f'{p}/success_sum'] / e:.2f}" if e > 0 else "  - "

    calls = (m["id/charged_sum"] + m["ood/charged_sum"]) / max(m["id/steps"] + m["ood/steps"], 1)
    print(f"  update {u}/{n}: success id {r('id_plan')} ood {r('ood_plan')} "
          f"| exam id {r('id_exam')} ood {r('ood_exam')} | calls/step {calls:.3f}", flush=True)


def episode_metrics(tr: Transition) -> dict:
    """Sums and counts per update (turned into means on the host: see summarize)."""
    f32 = lambda x: x.astype(jnp.float32)
    out = {}
    elig = f32(~tr.exam & ~tr.in_flight)
    for s_name, s_m in (("id", ~tr.is_ood), ("ood", tr.is_ood)):
        for e_name, e_m in (("plan", ~tr.exam), ("exam", tr.exam)):
            m = f32(tr.done & s_m & e_m)
            p = f"{s_name}_{e_name}"
            out[f"{p}/episodes"] = m.sum()
            out[f"{p}/success_sum"] = (f32(tr.success) * m).sum()
            out[f"{p}/return_sum"] = (tr.ep_return * m).sum()
            out[f"{p}/calls_sum"] = (f32(tr.ep_calls) * m).sum()
            out[f"{p}/length_sum"] = (f32(tr.ep_len) * m).sum()
            out[f"{p}/dead_sum"] = (f32(tr.dead) * m).sum()
        sm = f32(s_m & ~tr.exam)
        out[f"{s_name}/steps"] = sm.sum()
        out[f"{s_name}/entropy_sum"] = (tr.ent * sm).sum()
        out[f"{s_name}/charged_sum"] = (tr.charged * sm).sum()
        out[f"{s_name}/visible_sum"] = (tr.visible * sm).sum()
        out[f"{s_name}/kl_sum"] = (tr.kl * sm).sum()
        out[f"{s_name}/follow_sum"] = (tr.follow * sm).sum()
        # entropy on exam steps (no plan ever): the plan-free uncertainty
        em = f32(s_m & tr.exam)
        out[f"{s_name}/exam_steps"] = em.sum()
        out[f"{s_name}/exam_entropy_sum"] = (tr.ent * em).sum()
        # within-episode timing: calls while the goal is in view (a plan adds little) vs out of view
        for v_name, v_m in (("goal_seen", tr.goal_vis), ("goal_unseen", ~tr.goal_vis)):
            vm = elig * f32(s_m & v_m)
            out[f"{s_name}/{v_name}_steps"] = vm.sum()
            out[f"{s_name}/{v_name}_calls_sum"] = (f32(tr.call) * vm).sum()
    b = jnp.clip((tr.ent * HIST_BINS).astype(jnp.int32), 0, HIST_BINS - 1)
    onehot = jax.nn.one_hot(b, HIST_BINS) * elig[..., None]
    out["hist/steps"] = onehot.reshape(-1, HIST_BINS).sum(0)
    out["hist/calls"] = (onehot * f32(tr.call)[..., None]).reshape(-1, HIST_BINS).sum(0)
    for s_name, s_m in (("id", ~tr.is_ood), ("ood", tr.is_ood)):
        oh = onehot * f32(s_m)[..., None]
        out[f"hist_{s_name}/steps"] = oh.reshape(-1, HIST_BINS).sum(0)
        out[f"hist_{s_name}/calls"] = (oh * f32(tr.call)[..., None]).reshape(-1, HIST_BINS).sum(0)
    return out


def summarize(m: dict, call_cost: float) -> dict:
    """Sums/counts (any leading shape) -> means. Episode means per split x (plan|exam), step means per split."""
    m = {k: np.asarray(v) for k, v in m.items()}
    out = {}
    div = lambda a, b: np.where(b > 0, a / np.maximum(b, 1e-9), np.nan)
    for s in ("id", "ood"):
        for e in ("plan", "exam"):
            p = f"{s}_{e}"
            n = m[f"{p}/episodes"]
            out[f"{p}/episodes"] = n
            for k in ("success", "return", "calls", "length", "dead"):
                out[f"{p}/{k}"] = div(m[f"{p}/{k}_sum"], n)
            out[f"{p}/cost_adj_return"] = out[f"{p}/return"] - call_cost * out[f"{p}/calls"]
        st = m[f"{s}/steps"]
        out[f"{s}/steps"] = st
        out[f"{s}/calls_total"] = m[f"{s}/charged_sum"]
        for k in ("entropy", "charged", "visible", "kl", "follow"):
            out[f"{s}/{k}"] = div(m[f"{s}/{k}_sum"], st)
        out[f"{s}/kl_on_visible"] = div(m[f"{s}/kl_sum"], m[f"{s}/visible_sum"])
        out[f"{s}/exam_entropy"] = div(m[f"{s}/exam_entropy_sum"], m[f"{s}/exam_steps"])
        for v in ("goal_seen", "goal_unseen"):
            out[f"{s}/call_rate_{v}"] = div(m[f"{s}/{v}_calls_sum"], m[f"{s}/{v}_steps"])
    # mixture over splits (plan episodes)
    n = out["id_plan/episodes"] + out["ood_plan/episodes"]
    for k in ("success", "return", "calls", "cost_adj_return"):
        a = np.nan_to_num(out[f"id_plan/{k}"]) * out["id_plan/episodes"]
        b = np.nan_to_num(out[f"ood_plan/{k}"]) * out["ood_plan/episodes"]
        out[f"all_plan/{k}"] = div(a + b, n)
    for k, v in m.items():
        if "/" in k and k.split("/")[0] in ("sub", "meta"):
            out[k] = v
    return out


def aggregate(m: dict, axis) -> dict:
    """Sum the per-update sums/counts over `axis` (e.g. all updates of an eval run)."""
    return {k: np.asarray(v).sum(axis=axis) if not k.startswith(("sub/", "meta/")) else np.asarray(v).mean(axis=axis)
            for k, v in m.items()}
