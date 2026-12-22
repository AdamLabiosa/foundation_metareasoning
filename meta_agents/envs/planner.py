"""Oracle planner, limited to a local subgoal.

The planner knows the whole map and computes a shortest route (greedy descent of the objective's distance field
under the true dynamics: the key while it is still needed, else the goal; with uniform costs this is what A*
returns). It hands over only the first stretch of that route, which ends at the subgoal: the first of
  - a landmark (doorway, junction, lava gap, key, door, goal),
  - the first cell at Chebyshev distance >= `radius` from where the agent stood when it called (radius <= 0: off),
  - `max_len` cells (actions).
So a plan says "head for that cell just past what you can see". Invalid (unused) path slots hold -1.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from meta_agents.envs.gridworld import SIZE, Bank, flat, objective_field, successor_cells


def compute_plan(bank: Bank, layout, pos, has_key, max_len: int, radius: int = 0):
    field = objective_field(bank, layout, has_key)
    lm = bank.landmarks[layout]

    def body(carry, _):
        cur, done = carry
        nbrs = successor_cells(bank, layout, cur, has_key)
        d = field[nbrs[:, 0], nbrs[:, 1]]
        best = jnp.argmin(d)
        can = (~done) & (d[best] < field[cur[0], cur[1]])
        new = jnp.where(can, nbrs[best], cur)
        far = jnp.max(jnp.abs(new - pos)) >= radius if radius > 0 else jnp.bool_(False)
        new_done = done | ~can | lm[new[0], new[1]] | (field[new[0], new[1]] == 0) | far
        return (new, new_done), (new, can)

    (_, _), (cells, valid) = jax.lax.scan(body, (pos, jnp.bool_(False)), None, length=max_len)
    cells = jnp.where(valid[:, None], cells, -1).astype(jnp.int32)
    return cells, valid.sum().astype(jnp.int32)


def progress_on(path, path_len, pos, from_idx):
    """Index k >= from_idx of the path cell equal to pos (hit) and the progress index k+1 after it."""
    k = jnp.arange(path.shape[0])
    on = jnp.all(path == pos[None, :], axis=-1) & (k >= from_idx) & (k < path_len)
    hit = on.any()
    return hit, jnp.where(hit, jnp.argmax(on) + 1, from_idx).astype(jnp.int32)


def suggested_action(bank: Bank, layout, path, prog, pos, has_key, active):
    """One-hot of the first action that leads from pos to the next path cell (zeros if none does)."""
    target = path[jnp.clip(prog, 0, path.shape[0] - 1)]
    match = jnp.all(successor_cells(bank, layout, pos, has_key) == target[None, :], axis=-1)
    first = match & (jnp.cumsum(match) == 1)
    return first.astype(jnp.float32) * active


def subgoal_offset(path, path_len, pos, active):
    """(row, col) offset from pos to the plan's last cell, divided by the grid size."""
    end = path[jnp.clip(path_len - 1, 0, path.shape[0] - 1)]
    return (end - pos).astype(jnp.float32) / SIZE * active


def plan_map(path, path_len, prog, active):
    """[S,S] float map of the remaining path cells."""
    k = jnp.arange(path.shape[0])
    remaining = (k >= prog) & (k < path_len) & active
    idx = jnp.where(remaining, flat(jnp.maximum(path, 0)), SIZE * SIZE)
    return jnp.zeros(SIZE * SIZE + 1, jnp.float32).at[idx].set(1.0)[: SIZE * SIZE].reshape(SIZE, SIZE)
