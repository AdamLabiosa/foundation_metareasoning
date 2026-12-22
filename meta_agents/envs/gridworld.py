"""Unified JAX gridworld: walls, lava, key, locked door, goal, ice. One step function covers every domain.

The dynamics come from the bank's successor table (layouts.successors), so sliding on ice costs one gather. The
layout bank is passed in as a `Bank` pytree of device arrays, never baked into the jitted program as constants.

The sub-agent sees an egocentric (2R+1)x(2R+1) window around itself (outside the grid reads as wall), not the map.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from meta_agents.envs.layouts import DOOR, GOAL, ICE, KEY, LAVA, SIZE, WALL

MOVES = jnp.array([[-1, 0], [0, 1], [1, 0], [0, -1]], dtype=jnp.int32)  # up, right, down, left
NUM_ACTIONS = 4
# Sub-agent observation. Window channels: wall, lava, key, door, goal, ice, plan path.
WIN_CHANNELS = 7
PLAN_CHANNEL = 6
# Vector: has_key, t/T, row/S, col/S | plan_active, suggested action one-hot (4), subgoal offset (2).
VEC_DIM = 11
VEC_PLAN_SLICE = slice(4, 11)


class Bank(NamedTuple):
    grid: jax.Array  # [N,S,S] int8
    start_mask: jax.Array  # [N,S,S] bool
    goal: jax.Array  # [N,2]
    key: jax.Array  # [N,2]
    has_key_task: jax.Array  # [N] bool
    succ: jax.Array  # [N,S*S,4] int16 flat cell index
    dist_key: jax.Array  # [N,S,S] float32
    dist_goal: jax.Array  # [N,S,S] float32
    landmarks: jax.Array  # [N,S,S] bool
    domain: jax.Array  # [N] int32
    split: jax.Array  # [N] int32
    index: jax.Array  # [D,3,max] int32
    count: jax.Array  # [D,3] int32


def bank_to_jax(bank: dict) -> Bank:
    return Bank(**{k: jnp.asarray(bank[k]) for k in Bank._fields})


def plan_free_mask() -> tuple[np.ndarray, np.ndarray]:
    """Multiplicative masks that turn an observation into its plan-free view."""
    g = np.ones(WIN_CHANNELS, np.float32)
    g[PLAN_CHANNEL] = 0.0
    v = np.ones(VEC_DIM, np.float32)
    v[VEC_PLAN_SLICE] = 0.0
    return g, v


def sample_layout(rng, bank: Bank, domain, p_ood, id_split):
    """Picks the episode's layout: OOD with probability p_ood, else from ID split `id_split` (0 train, 1 test)."""
    k1, k2, k3 = jax.random.split(rng, 3)
    is_ood = jax.random.uniform(k1) < p_ood
    split = jnp.where(is_ood, 2, id_split).astype(jnp.int32)
    n = bank.count[domain, split]
    j = jax.random.randint(k2, (), 0, n)
    layout = bank.index[domain, split, j]
    mask = bank.start_mask[layout].reshape(-1)
    cell = jax.random.categorical(k3, jnp.where(mask, 0.0, -jnp.inf))
    pos = jnp.stack([cell // SIZE, cell % SIZE]).astype(jnp.int32)
    return layout, pos, is_ood


def objective_field(bank: Bank, layout, has_key):
    need_key = bank.has_key_task[layout] & ~has_key
    return jnp.where(need_key, bank.dist_key[layout], bank.dist_goal[layout])


def flat(pos):
    return pos[..., 0] * SIZE + pos[..., 1]


def unflat(i):
    i = i.astype(jnp.int32)
    return jnp.stack([i // SIZE, i % SIZE], axis=-1)


def successor_cells(bank: Bank, layout, pos, has_key):
    """[4,2] where each action leads from pos (a shut door blocks: no ice is ever next to a door)."""
    nxt = unflat(bank.succ[layout, flat(pos)])
    cell = bank.grid[layout][nxt[:, 0], nxt[:, 1]]
    shut = (cell == DOOR) & ~has_key
    return jnp.where(shut[:, None], pos[None, :], nxt)


def move(bank: Bank, layout, pos, has_key, door_open, action):
    """One move. Returns the new position, has_key, door_open and event flags."""
    grid = bank.grid[layout]
    new = successor_cells(bank, layout, pos, has_key)[action]
    c = grid[new[0], new[1]]
    got_key = (c == KEY) & ~has_key
    opened = (c == DOOR) & ~door_open & has_key
    success = c == GOAL
    dead = c == LAVA
    return new, has_key | got_key, door_open | opened, got_key, opened, success, dead


def crop(full, pos, radius: int, fill):
    """[S,S,...] -> the (2R+1)x(2R+1) window centred on pos; cells outside the grid read as `fill`."""
    pad = [(radius, radius), (radius, radius)] + [(0, 0)] * (full.ndim - 2)
    padded = jnp.pad(full, pad, constant_values=fill)
    w = 2 * radius + 1
    return jax.lax.dynamic_slice(padded, (pos[0], pos[1]) + (0,) * (full.ndim - 2), (w, w) + full.shape[2:])


def window_channels(bank: Bank, layout, pos, has_key, door_open, radius: int):
    """[W,W,6] float channels around the agent, without the plan channel."""
    grid = crop(bank.grid[layout], pos, radius, WALL)
    return jnp.stack(
        [
            grid == WALL,
            grid == LAVA,
            (grid == KEY) & ~has_key,
            (grid == DOOR) & ~door_open,
            grid == GOAL,
            grid == ICE,
        ],
        axis=-1,
    ).astype(jnp.float32)


def in_view(cell, pos, radius: int):
    return jnp.max(jnp.abs(cell - pos), axis=-1) <= radius
