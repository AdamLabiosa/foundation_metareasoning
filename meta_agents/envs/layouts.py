"""Procedural layout banks for the gridworld domains, generated in numpy.

Every layout is a SIZE x SIZE grid with an outer wall. Each domain has three splits:
  id_train: the family the sub-agent trains on;
  id_test:  held-out layouts from the same family (disjoint layouts);
  ood:      a different generator family (structure the sub-agent never trained on).

Domains (the meta-agent trains on one of them and is tested zero-shot on the rest, see exp1.py):
  multiroom  rooms from a random binary space partition, joined by doorways.  ID 3-4 big rooms; OOD 7-9 small.
  maze       corridors.                       ID perfect maze, goal in a corner; OOD braided (loops), goal inside.
  lava       lava strips with one gap each (touching lava ends the episode).  ID vertical; OOD horizontal / 3.
  keydoor    a locked door opens only after picking up the key.  ID vertical wall; OOD horizontal, key in a pocket.
  ice        ice cells: a move onto ice slides until it leaves the ice or hits something.  ID ice patches; OOD a
             room of ice with scattered rocks (sliding puzzles).

A bank stores, per layout: the cell grid, the valid start cells, goal and key positions, the successor table
`succ[cell, action]` (the dynamics, including sliding; a door counts as passable here and the env blocks it
without the key), two distance fields under those dynamics (to the key with the door shut; to the goal with it
open) and a landmark mask (where the planner's subgoals stop). Nothing procedural runs inside jit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SIZE = 15
EMPTY, WALL, LAVA, KEY, DOOR, GOAL, ICE = 0, 1, 2, 3, 4, 5, 6
INF = 999.0
DOMAINS = ("multiroom", "maze", "lava", "keydoor", "ice")
SPLITS = ("id_train", "id_test", "ood")
MOVES = np.array([[-1, 0], [0, 1], [1, 0], [0, -1]])  # up, right, down, left (row, col)
INTERIOR = [(r, c) for r in range(1, SIZE - 1) for c in range(1, SIZE - 1)]


@dataclass
class Layout:
    grid: np.ndarray  # [S,S] int8
    start_mask: np.ndarray  # [S,S] bool
    goal: tuple[int, int]
    key: tuple[int, int] | None = None
    landmarks: np.ndarray | None = None  # [S,S] bool; goal/key/door added automatically


# ---------------------------------------------------------------------------------------------------------
# Dynamics and distances
# ---------------------------------------------------------------------------------------------------------


def successors(grid: np.ndarray, door_passable: bool = True) -> np.ndarray:
    """[S*S, 4] flat index of where each action leads from each cell.

    A move goes one cell unless that cell is a wall (or a shut door): then the agent stays. Landing on ice keeps
    it sliding in the same direction until it lands on a non-ice cell or the next cell blocks it.
    """
    S = grid.shape[0]
    blocked = grid == WALL
    if not door_passable:
        blocked = blocked | (grid == DOOR)
    ice = grid == ICE
    rr, cc = np.divmod(np.arange(S * S), S)
    out = np.zeros((S * S, 4), np.int16)
    for a, (dr, dc) in enumerate(MOVES):
        r, c = rr.copy(), cc.copy()
        moving = np.ones(S * S, bool)
        for _ in range(S):
            nr, nc = np.clip(r + dr, 0, S - 1), np.clip(c + dc, 0, S - 1)
            ok = moving & ~blocked[nr, nc]
            r, c = np.where(ok, nr, r), np.where(ok, nc, c)
            moving = ok & ice[r, c]
            if not moving.any():
                break
        out[:, a] = r * S + c
    return out


def distance_field(grid: np.ndarray, succ: np.ndarray, target: tuple[int, int], door_passable: bool) -> np.ndarray:
    """Fewest actions from every cell to `target` under `succ`. Walls, lava (and a shut door) are not stood on."""
    S = grid.shape[0]
    standable = (grid != WALL) & (grid != LAVA)
    if not door_passable:
        standable &= grid != DOOR
    standable = standable.reshape(-1)
    dist = np.full(S * S, INF, np.float32)
    dist[target[0] * S + target[1]] = 0.0
    for _ in range(S * S):
        cand = 1.0 + dist[succ].min(axis=1)
        new = np.where(standable, np.minimum(dist, cand), INF)
        new[target[0] * S + target[1]] = 0.0
        if np.array_equal(new, dist):
            break
        dist = new
    return dist.reshape(S, S)


def empty_grid() -> np.ndarray:
    g = np.zeros((SIZE, SIZE), dtype=np.int8)
    g[0, :] = g[-1, :] = g[:, 0] = g[:, -1] = WALL
    return g


def n_open_neighbors(grid: np.ndarray, r: int, c: int) -> int:
    return sum(grid[r + dr, c + dc] != WALL for dr, dc in MOVES)


def _goal_dist(g: np.ndarray, goal) -> np.ndarray:
    return distance_field(g, successors(g), goal, True)


# ---------------------------------------------------------------------------------------------------------
# MultiRoom: binary space partition into rooms; every split wall gets one doorway (so all rooms connect).
# ---------------------------------------------------------------------------------------------------------


def _bsp_rooms(rng, n_splits: int, min_size: int):
    g = empty_grid()
    rooms = [(1, 1, SIZE - 2, SIZE - 2)]  # inclusive interior bounds r0, c0, r1, c1
    doors: list[tuple[int, int]] = []
    for _ in range(n_splits):
        options = []
        for i, (r0, c0, r1, c1) in enumerate(rooms):
            h, w = r1 - r0 + 1, c1 - c0 + 1
            # a wall line must not run into an existing doorway on the room's boundary
            rows = [r for r in range(r0 + min_size, r1 - min_size + 1)
                    if (r, c0 - 1) not in doors and (r, c1 + 1) not in doors]
            cols = [c for c in range(c0 + min_size, c1 - min_size + 1)
                    if (r0 - 1, c) not in doors and (r1 + 1, c) not in doors]
            if rows:
                options.append((i, "h", rows, h))
            if cols:
                options.append((i, "v", cols, w))
        if not options:
            break
        weights = np.array([o[3] for o in options], float)
        i, kind, lines, _ = options[int(rng.choice(len(options), p=weights / weights.sum()))]
        r0, c0, r1, c1 = rooms.pop(i)
        line = int(rng.choice(lines))
        if kind == "h":
            g[line, c0 : c1 + 1] = WALL
            door = (line, int(rng.integers(c0, c1 + 1)))
            rooms += [(r0, c0, line - 1, c1), (line + 1, c0, r1, c1)]
        else:
            g[r0 : r1 + 1, line] = WALL
            door = (int(rng.integers(r0, r1 + 1)), line)
            rooms += [(r0, c0, r1, line - 1), (r0, line + 1, r1, c1)]
        g[door] = EMPTY
        doors.append(door)
    return g, doors, rooms


def gen_multiroom(rng, split: str) -> Layout:
    if split == "ood":
        g, doors, rooms = _bsp_rooms(rng, int(rng.integers(6, 9)), min_size=2)
        min_d = 14
    else:
        g, doors, rooms = _bsp_rooms(rng, int(rng.integers(2, 4)), min_size=3)
        min_d = 8
    r0, c0, r1, c1 = rooms[int(rng.integers(len(rooms)))]
    goal = (int(rng.integers(r0, r1 + 1)), int(rng.integers(c0, c1 + 1)))
    d = _goal_dist(g, goal)
    start_mask = (d < INF) & (d >= min_d) & (g == EMPTY)
    lm = np.zeros_like(g, dtype=bool)
    for cell in doors:
        lm[cell] = True
    return Layout(g, start_mask, goal, None, lm)


# ---------------------------------------------------------------------------------------------------------
# Maze: cells at odd coordinates. ID: perfect DFS maze, goal in a corner. OOD: braided (loops), goal inside.
# ---------------------------------------------------------------------------------------------------------


def _dfs_maze(rng) -> np.ndarray:
    g = np.full((SIZE, SIZE), WALL, dtype=np.int8)
    n = (SIZE - 1) // 2
    seen = np.zeros((n, n), dtype=bool)
    stack = [(int(rng.integers(n)), int(rng.integers(n)))]
    seen[stack[0]] = True
    g[2 * stack[0][0] + 1, 2 * stack[0][1] + 1] = EMPTY
    while stack:
        r, c = stack[-1]
        nbrs = [(r + dr, c + dc) for dr, dc in MOVES if 0 <= r + dr < n and 0 <= c + dc < n and not seen[r + dr, c + dc]]
        if not nbrs:
            stack.pop()
            continue
        nr, nc = nbrs[int(rng.integers(len(nbrs)))]
        seen[nr, nc] = True
        g[2 * nr + 1, 2 * nc + 1] = EMPTY
        g[r + nr + 1, c + nc + 1] = EMPTY
        stack.append((nr, nc))
    return g


def gen_maze(rng, split: str) -> Layout:
    g = _dfs_maze(rng)
    m = SIZE - 2
    if split == "ood":
        cand = [(r, c) for r, c in INTERIOR if g[r, c] == WALL and (r % 2) != (c % 2)]
        for cell in cand:
            if rng.random() < 0.35:
                g[cell] = EMPTY
        mid = SIZE // 2 if (SIZE // 2) % 2 == 1 else SIZE // 2 - 1
        inner = [(r, c) for r in (mid - 2, mid, mid + 2) for c in (mid - 2, mid, mid + 2)]
        goal = inner[int(rng.integers(len(inner)))]
    else:
        corners = [(1, 1), (1, m), (m, 1), (m, m)]
        goal = corners[int(rng.integers(4))]
    d = _goal_dist(g, goal)
    start_mask = (g == EMPTY) & (d >= 12) & (d < INF)
    if not start_mask.any():
        start_mask = (g == EMPTY) & (d >= 4) & (d < INF)
    lm = np.zeros_like(g, dtype=bool)
    for r, c in INTERIOR:
        if g[r, c] != WALL and n_open_neighbors(g, r, c) >= 3:
            lm[r, c] = True
    return Layout(g, start_mask, goal, None, lm)


# ---------------------------------------------------------------------------------------------------------
# Lava: strips with one gap each. ID: 1-2 vertical strips (start left, goal right). OOD: 1-3 horizontal strips
# (start top, goal bottom), or 3 vertical strips.
# ---------------------------------------------------------------------------------------------------------


def gen_lava(rng, split: str) -> Layout:
    g = empty_grid()
    if split in ("id_train", "id_test"):
        horizontal, n = False, int(rng.integers(1, 3))
    else:
        horizontal = rng.random() < 0.7
        n = int(rng.integers(1, 4)) if horizontal else 3
    lines = sorted(rng.choice(np.arange(3, SIZE - 3, 2 if n == 3 else 1), size=n, replace=False).tolist())
    gaps = []
    for line in lines:
        gap = int(rng.integers(1, SIZE - 1))
        if horizontal:
            g[line, 1:-1] = LAVA
            g[line, gap] = EMPTY
            gaps.append((line, gap))
        else:
            g[1:-1, line] = LAVA
            g[gap, line] = EMPTY
            gaps.append((gap, line))
    far = list(range(lines[-1] + 1, SIZE - 1))
    goal_a, goal_b = int(rng.choice(far)), int(rng.integers(1, SIZE - 1))
    goal = (goal_a, goal_b) if horizontal else (goal_b, goal_a)
    start_mask = np.zeros_like(g, dtype=bool)
    for a in range(1, lines[0]):
        for b in range(1, SIZE - 1):
            start_mask[(a, b) if horizontal else (b, a)] = True
    lm = np.zeros_like(g, dtype=bool)
    for cell in gaps:
        lm[cell] = True
    return Layout(g, start_mask, goal, None, lm)


# ---------------------------------------------------------------------------------------------------------
# KeyDoor: a wall splits the grid; its door stays locked until the key is picked up.
# ID: vertical wall, key and start on the left. OOD: horizontal wall, the key in a 3-sided pocket of wall.
# ---------------------------------------------------------------------------------------------------------


def gen_keydoor(rng, split: str) -> Layout:
    g = empty_grid()
    line = int(rng.integers(4, SIZE - 4))
    door_pos = int(rng.integers(1, SIZE - 1))
    if split in ("id_train", "id_test"):
        g[:, line] = WALL
        door = (door_pos, line)
        start_side = [(r, c) for r in range(1, SIZE - 1) for c in range(1, line)]
        goal_side = [(r, c) for r in range(1, SIZE - 1) for c in range(line + 1, SIZE - 1)]
    else:
        g[line, :] = WALL
        door = (line, door_pos)
        start_side = [(r, c) for r in range(1, line) for c in range(1, SIZE - 1)]
        goal_side = [(r, c) for r in range(line + 1, SIZE - 1) for c in range(1, SIZE - 1)]
    g[door] = DOOR
    goal = goal_side[int(rng.integers(len(goal_side)))]
    g[goal] = GOAL
    key = start_side[0]
    for _ in range(100):
        key = start_side[int(rng.integers(len(start_side)))]
        if split == "ood":
            r, c = key
            if not (2 <= r <= SIZE - 3 and 2 <= c <= SIZE - 3):
                continue
            trial = g.copy()
            open_side = int(rng.integers(4))
            for k, (dr, dc) in enumerate(MOVES):
                if k != open_side and trial[r + dr, c + dc] == EMPTY:
                    trial[r + dr, c + dc] = WALL
            if trial[door] != DOOR:
                continue
            trial[key] = KEY
            dk = distance_field(trial, successors(trial, False), key, False)
            reachable = sum(dk[cell] < INF for cell in start_side if trial[cell] == EMPTY)
            if reachable < 5 or _goal_dist(trial, goal)[key] >= INF:
                continue
            g = trial
        else:
            g[key] = KEY
        break
    dk = distance_field(g, successors(g, False), key, False)
    start_mask = np.zeros_like(g, dtype=bool)
    for cell in start_side:
        if g[cell] == EMPTY and 3 <= dk[cell] < INF:
            start_mask[cell] = True
    return Layout(g, start_mask, goal, key, np.zeros_like(g, dtype=bool))


# ---------------------------------------------------------------------------------------------------------
# Ice: sliding. ID: one or two rectangular ice patches in an open room, a few rocks. OOD: nearly the whole room
# is ice with scattered rocks to stop against (the shortest route is a sequence of slides).
# ---------------------------------------------------------------------------------------------------------


def gen_ice(rng, split: str) -> Layout:
    for _ in range(200):
        g = empty_grid()
        if split == "ood":
            for r, c in INTERIOR:
                g[r, c] = ICE
            n_rocks = int(rng.integers(8, 14))
            n_dry = int(rng.integers(4, 8))
        else:
            for _p in range(int(rng.integers(1, 3))):
                h, w = int(rng.integers(3, 7)), int(rng.integers(3, 7))
                r0, c0 = int(rng.integers(1, SIZE - 1 - h)), int(rng.integers(1, SIZE - 1 - w))
                g[r0 : r0 + h, c0 : c0 + w] = ICE
            n_rocks, n_dry = int(rng.integers(0, 4)), 0
        cells = list(INTERIOR)
        order = rng.permutation(len(cells))
        for i in order[:n_rocks]:
            g[cells[i]] = WALL
        for i in order[n_rocks : n_rocks + n_dry]:
            g[cells[i]] = EMPTY
        free = [cells[i] for i in order[n_rocks + n_dry :]]
        goal = free[int(rng.integers(len(free)))]
        g[goal] = EMPTY  # the goal cell is dry: sliding stops on it
        d = _goal_dist(g, goal)
        start_mask = (d < INF) & (d >= 8) & ((g == EMPTY) | (g == ICE))
        if start_mask.sum() >= 10:
            return Layout(g, start_mask, goal, None, np.zeros_like(g, dtype=bool))
    raise RuntimeError("ice: no solvable layout")


GENERATORS = {"multiroom": gen_multiroom, "maze": gen_maze, "lava": gen_lava, "keydoor": gen_keydoor,
              "ice": gen_ice}


# ---------------------------------------------------------------------------------------------------------
# Banks
# ---------------------------------------------------------------------------------------------------------


def finalize(lay: Layout) -> dict:
    g = lay.grid.copy()
    g[lay.goal] = GOAL
    has_key = lay.key is not None
    key = lay.key if has_key else (0, 0)
    if has_key:
        g[key] = KEY
    succ = successors(g, door_passable=True)
    dist_goal = distance_field(g, succ, lay.goal, door_passable=True)
    dist_key = distance_field(g, successors(g, False), key, door_passable=False) if has_key else dist_goal.copy()
    lm = np.zeros_like(g, dtype=bool) if lay.landmarks is None else lay.landmarks.copy()
    lm[lay.goal] = True
    if has_key:
        lm[key] = True
        lm |= g == DOOR
    target = dist_key if has_key else dist_goal
    start_mask = lay.start_mask & ((g == EMPTY) | (g == ICE)) & (target < INF) & (target > 0)
    if has_key:
        start_mask &= dist_goal < INF
    return dict(
        grid=g,
        start_mask=start_mask,
        goal=np.array(lay.goal, np.int32),
        key=np.array(key, np.int32),
        has_key_task=np.bool_(has_key),
        succ=succ,
        dist_key=dist_key,
        dist_goal=dist_goal,
        landmarks=lm,
    )


def _signature(d: dict) -> bytes:
    return d["grid"].tobytes() + d["goal"].tobytes()


def make_domain_bank(domain: str, sizes: dict[str, int], seed: int) -> dict[str, dict[str, np.ndarray]]:
    """Returns {split: {field: stacked array}}. id_train / id_test share a family but use disjoint layouts."""
    gen = GENERATORS[domain]
    out = {}
    seen: set[bytes] = set()
    for s_i, split in enumerate(SPLITS):
        rng = np.random.default_rng([seed, DOMAINS.index(domain), s_i])
        items = []
        tries = 0
        while len(items) < sizes[split]:
            tries += 1
            if tries > 50 * sizes[split] + 1000:
                raise RuntimeError(f"{domain}/{split}: could not generate {sizes[split]} distinct layouts")
            d = finalize(gen(rng, split))
            if not d["start_mask"].any():
                continue
            sig = _signature(d)
            if sig in seen:
                continue
            seen.add(sig)
            items.append(d)
        out[split] = {k: np.stack([it[k] for it in items]) for k in items[0]}
    return out


def make_banks(domains, sizes: dict[str, int], seed: int) -> dict:
    """Concatenates every (domain, split) into one flat bank plus an index table for sampling.

    Returns dict with flat arrays (leading dim N), `index` [n_domains, 3, max_count] and `count` [n_domains, 3].
    """
    flat: dict[str, list] = {}
    counts = np.zeros((len(domains), len(SPLITS)), np.int32)
    tables: list[list[np.ndarray]] = []
    offset = 0
    for d_i, dom in enumerate(domains):
        bank = make_domain_bank(dom, sizes, seed)
        row = []
        for s_i, split in enumerate(SPLITS):
            b = bank[split]
            n = len(b["grid"])
            for k, v in b.items():
                flat.setdefault(k, []).append(v)
            flat.setdefault("domain", []).append(np.full(n, d_i, np.int32))
            flat.setdefault("split", []).append(np.full(n, s_i, np.int32))
            counts[d_i, s_i] = n
            row.append(np.arange(offset, offset + n, dtype=np.int32))
            offset += n
        tables.append(row)
    max_n = int(counts.max())
    index = np.zeros((len(domains), len(SPLITS), max_n), np.int32)
    for d_i, row in enumerate(tables):
        for s_i, idx in enumerate(row):
            index[d_i, s_i, : len(idx)] = idx
    out = {k: np.concatenate(v) for k, v in flat.items()}
    out["index"] = index
    out["count"] = counts
    return out


def render_ascii(grid: np.ndarray, pos=None, path=None) -> str:
    chars = {EMPTY: ".", WALL: "#", LAVA: "~", KEY: "k", DOOR: "D", GOAL: "G", ICE: "="}
    rows = []
    path = set(map(tuple, path)) if path is not None else set()
    for r in range(grid.shape[0]):
        line = ""
        for c in range(grid.shape[1]):
            if pos is not None and (r, c) == tuple(pos):
                line += "A"
            elif (r, c) in path:
                line += "*"
            else:
                line += chars[int(grid[r, c])]
        rows.append(line)
    return "\n".join(rows)
