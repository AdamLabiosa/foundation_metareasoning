"""The gridworld plus the asynchronous planner: what the sub-agent and the meta-agent interact with.

The sub-agent sees a (2R+1)x(2R+1) window around itself (R = `view_radius`) plus a small vector; the planner sees
the whole map, so a plan carries information the sub-agent does not have (where to go beyond its view).

One step, in order:
  1. The meta-agent's call. Accepted (and charged) only if no request is in flight and the episode is not an
     exam (planner disabled). The planner snapshots the state now (`snapshot="call"`) and the plan is held
     pending for `delay` steps.
  2. The sub-agent's move.
  3. Plan following: stepping onto a remaining cell of the active plan earns the follow bonus and advances
     progress. The plan ends when its last cell is reached or its TTL runs out.
  4. The pending countdown: at zero the plan becomes active (recomputed from the current state when
     `snapshot="arrival"`), so with delay D a call at step t shows up in the observation at t+D.
  5. Auto-reset when the episode ended.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp

from meta_agents.envs import planner as P
from meta_agents.envs.gridworld import (
    SIZE,
    Bank,
    crop,
    in_view,
    move,
    objective_field,
    sample_layout,
    window_channels,
)


@dataclass(frozen=True)
class EnvConfig:
    max_steps: int = 150
    milestone_reward: float = 0.1
    shaping: float = 0.0  # coefficient on the decrease in true distance to the objective (off by default)
    view_radius: int = 2  # the sub-agent sees a (2R+1)^2 window
    plan_delay: int = 3  # steps from call to the plan appearing in the observation (>= 1)
    plan_max_len: int = 10  # at most this many actions per plan
    plan_radius: int = 4  # a plan ends at the first cell this far (Chebyshev) from the caller; <= 0: no limit
    snapshot: str = "call"  # "call" (stale plans) | "arrival"
    ttl_slack: int = 4


class EnvState(NamedTuple):
    pos: jax.Array
    has_key: jax.Array
    door_open: jax.Array
    t: jax.Array
    layout: jax.Array
    domain: jax.Array
    is_ood: jax.Array
    exam: jax.Array
    # planner
    pend: jax.Array
    pend_timer: jax.Array
    pend_path: jax.Array
    pend_len: jax.Array
    active: jax.Array
    path: jax.Array
    path_len: jax.Array
    prog: jax.Array
    ttl: jax.Array
    # episode stats
    ep_calls: jax.Array
    ep_return: jax.Array


class TaskParams(NamedTuple):
    """Dynamic (traced) task-distribution parameters: changing them does not recompile."""

    p_ood: jax.Array
    id_split: jax.Array  # 0: id_train, 1: id_test
    exam_frac: jax.Array


def reset(rng, bank: Bank, domain, tp: TaskParams, cfg: EnvConfig) -> EnvState:
    k1, k2 = jax.random.split(rng)
    layout, pos, is_ood = sample_layout(k1, bank, domain, tp.p_ood, tp.id_split)
    exam = jax.random.uniform(k2) < tp.exam_frac
    L = cfg.plan_max_len
    i0 = jnp.int32(0)
    empty = jnp.full((L, 2), -1, jnp.int32)
    f = jnp.bool_(False)
    return EnvState(
        pos=pos, has_key=f, door_open=f, t=i0, layout=layout, domain=jnp.int32(domain), is_ood=is_ood,
        exam=exam, pend=f, pend_timer=i0, pend_path=empty, pend_len=i0, active=f, path=empty, path_len=i0,
        prog=i0, ttl=i0, ep_calls=i0, ep_return=jnp.float32(0.0),
    )


def observe(bank: Bank, s: EnvState, cfg: EnvConfig):
    """Sub-agent observation with the plan: window [W,W,7], vec [11] (see gridworld.VEC_DIM)."""
    R = cfg.view_radius
    ch = window_channels(bank, s.layout, s.pos, s.has_key, s.door_open, R)
    pm = crop(P.plan_map(s.path, s.path_len, s.prog, s.active), s.pos, R, 0.0)
    win = jnp.concatenate([ch, pm[..., None]], axis=-1)
    sugg = P.suggested_action(bank, s.layout, s.path, s.prog, s.pos, s.has_key, s.active)
    off = P.subgoal_offset(s.path, s.path_len, s.pos, s.active)
    vec = jnp.concatenate(
        [
            jnp.stack([s.has_key, s.t / cfg.max_steps, s.pos[0] / SIZE, s.pos[1] / SIZE]).astype(jnp.float32),
            s.active[None].astype(jnp.float32),
            sugg,
            off,
        ]
    )
    return win, vec


def goal_visible(bank: Bank, s: EnvState, cfg: EnvConfig):
    """Whether the goal is inside the sub-agent's window (for analysis only: the meta-agent never sees it)."""
    return in_view(bank.goal[s.layout], s.pos, cfg.view_radius)


def step(rng, bank: Bank, s: EnvState, call, action, tp: TaskParams, cfg: EnvConfig):
    L = cfg.plan_max_len
    # 1. the call
    accept = call & ~s.pend & ~s.exam
    snap_path, snap_len = P.compute_plan(bank, s.layout, s.pos, s.has_key, L, cfg.plan_radius)
    pend = s.pend | accept
    pend_timer = jnp.where(accept, cfg.plan_delay, s.pend_timer)
    pend_path = jnp.where(accept, snap_path, s.pend_path)
    pend_len = jnp.where(accept, snap_len, s.pend_len)

    # 2. the move
    field_before = objective_field(bank, s.layout, s.has_key)
    pos, has_key, door_open, got_key, opened, success, dead = move(
        bank, s.layout, s.pos, s.has_key, s.door_open, action
    )
    t = s.t + 1
    timeout = t >= cfg.max_steps
    done = success | dead | timeout
    r_task = success * (1.0 - 0.9 * t / cfg.max_steps) + cfg.milestone_reward * (
        got_key.astype(jnp.float32) + opened.astype(jnp.float32)
    )
    if cfg.shaping > 0:
        d0 = field_before[s.pos[0], s.pos[1]]
        d1 = objective_field(bank, s.layout, has_key)[pos[0], pos[1]]
        r_task = r_task + cfg.shaping * jnp.where((d0 < 900) & (d1 < 900) & ~got_key, d0 - d1, 0.0)

    # 3. plan following
    hit, prog = P.progress_on(s.path, s.path_len, pos, s.prog)
    follow = hit & s.active
    prog = jnp.where(s.active, prog, s.prog)
    ttl = s.ttl - 1
    active = s.active & (prog < s.path_len) & (ttl > 0)

    # 4. pending plan arrives
    pend_timer = pend_timer - pend.astype(jnp.int32)
    arrive = pend & (pend_timer <= 0)
    if cfg.snapshot == "arrival":
        pend_path, pend_len = P.compute_plan(bank, s.layout, pos, has_key, L, cfg.plan_radius)
    _, prog0 = P.progress_on(pend_path, pend_len, pos, 0)
    path = jnp.where(arrive, pend_path, s.path)
    path_len = jnp.where(arrive, pend_len, s.path_len)
    prog = jnp.where(arrive, prog0, prog)
    ttl = jnp.where(arrive, pend_len + cfg.plan_delay + cfg.ttl_slack, ttl)
    active = jnp.where(arrive, prog0 < pend_len, active)
    pend = pend & ~arrive

    ep_calls = s.ep_calls + accept.astype(jnp.int32)
    ep_return = s.ep_return + r_task
    stepped = EnvState(
        pos=pos, has_key=has_key, door_open=door_open, t=t, layout=s.layout, domain=s.domain,
        is_ood=s.is_ood, exam=s.exam, pend=pend, pend_timer=pend_timer, pend_path=pend_path,
        pend_len=pend_len, active=active, path=path, path_len=path_len, prog=prog, ttl=ttl,
        ep_calls=ep_calls, ep_return=ep_return,
    )
    info = dict(
        r_task=r_task.astype(jnp.float32),
        follow=follow.astype(jnp.float32),
        charged=accept.astype(jnp.float32),
        done=done,
        success=success,
        dead=dead,
        is_ood=s.is_ood,
        exam=s.exam,
        ep_calls=ep_calls,
        ep_return=ep_return,
        ep_len=t,
    )
    # 5. auto-reset
    fresh = reset(rng, bank, s.domain, tp, cfg)
    new = jax.tree.map(lambda a, b: jnp.where(done, a, b), fresh, stepped)
    return new, info
