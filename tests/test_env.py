import jax
import jax.numpy as jnp
import numpy as np
import pytest

from meta_agents.envs import meta_env as M
from meta_agents.envs.gridworld import PLAN_CHANNEL, VEC_PLAN_SLICE, bank_to_jax, successor_cells
from meta_agents.envs.layouts import (
    DOMAINS,
    DOOR,
    ICE,
    INF,
    LAVA,
    SIZE,
    SPLITS,
    WALL,
    make_banks,
    make_domain_bank,
)
from meta_agents.envs.planner import compute_plan

SIZES = {"id_train": 48, "id_test": 16, "ood": 16}


@pytest.fixture(scope="module")
def np_bank():
    return make_banks(DOMAINS, SIZES, seed=0)


@pytest.fixture(scope="module")
def bank(np_bank):
    return bank_to_jax(np_bank)


def tp(p_ood=0.5, id_split=0, exam=0.0):
    return M.TaskParams(jnp.float32(p_ood), jnp.int32(id_split), jnp.float32(exam))


@pytest.mark.parametrize("domain", DOMAINS)
def test_layouts_solvable_and_splits_disjoint(domain):
    b = make_domain_bank(domain, SIZES, seed=0)
    sigs = {}
    for split in SPLITS:
        x = b[split]
        for i in range(len(x["grid"])):
            assert x["start_mask"][i].any()
            starts = x["start_mask"][i]
            first = x["dist_key"][i] if x["has_key_task"][i] else x["dist_goal"][i]
            assert (first[starts] < INF).all(), "every start reaches the first objective"
            if x["has_key_task"][i]:
                k = tuple(x["key"][i])
                assert x["dist_goal"][i][k] < INF, "the goal is reachable from the key"
            sigs.setdefault(split, set()).add(x["grid"][i].tobytes() + x["goal"][i].tobytes())
    assert not (sigs["id_train"] & sigs["ood"])
    assert not (sigs["id_test"] & sigs["ood"])
    assert not (sigs["id_train"] & sigs["id_test"])


def test_ice_slides(np_bank, bank):
    d = DOMAINS.index("ice")
    rows = np.where((np_bank["domain"] == d) & (np_bank["split"] == 2))[0]
    grid = np_bank["grid"][rows[0]]
    # find a cell next to ice and check that moving onto the ice slides past the first ice cell
    for r in range(1, SIZE - 1):
        for c in range(1, SIZE - 2):
            if grid[r, c] != WALL and grid[r, c + 1] == ICE and grid[r, c + 2] == ICE:
                nxt = np.asarray(successor_cells(bank, jnp.int32(rows[0]), jnp.array([r, c]), jnp.bool_(False)))
                assert nxt[1][0] == r and nxt[1][1] > c + 1, "slides over the ice"
                end = nxt[1]
                beyond = grid[end[0], end[1] + 1]
                assert grid[tuple(end)] != ICE or beyond == WALL, "stops off the ice or at an obstacle"
                return
    pytest.skip("no ice run in this layout")


def test_planner_paths_valid_and_local(np_bank, bank):
    rng = np.random.default_rng(0)
    L, R = 10, 4
    for _ in range(300):
        layout = int(rng.integers(len(np_bank["grid"])))
        starts = np.argwhere(np_bank["start_mask"][layout])
        pos = starts[rng.integers(len(starts))]
        path, n = compute_plan(bank, jnp.int32(layout), jnp.asarray(pos, jnp.int32), jnp.bool_(False), L, R)
        path, n = np.asarray(path), int(n)
        assert 1 <= n <= L
        assert (path[n:] == -1).all()
        grid = np_bank["grid"][layout]
        field = np_bank["dist_key"][layout] if np_bank["has_key_task"][layout] else np_bank["dist_goal"][layout]
        prev = pos
        for cell in path[:n]:
            succ = np.asarray(successor_cells(bank, jnp.int32(layout), jnp.asarray(prev), jnp.bool_(False)))
            assert (succ == cell).all(-1).any(), "one action per step"
            assert grid[tuple(cell)] not in (WALL, LAVA)
            assert field[tuple(cell)] == field[tuple(prev)] - 1, "a shortest route"
            prev = cell
        end = tuple(path[n - 1])
        far = np.abs(np.asarray(end) - pos).max() >= R
        assert n == L or np_bank["landmarks"][layout][end] or field[end] == 0 or far
        # nothing before the end already met a stopping rule
        for cell in path[: n - 1]:
            assert np.abs(cell - pos).max() < R and not np_bank["landmarks"][layout][tuple(cell)]


def test_plan_arrives_after_delay_and_in_flight_calls_are_free(bank):
    for delay in (1, 3, 6):
        cfg = M.EnvConfig(plan_delay=delay)
        s = M.reset(jax.random.PRNGKey(delay), bank, 0, tp(0.0), cfg)
        key = jax.random.PRNGKey(0)
        s, info = M.step(key, bank, s, jnp.bool_(True), jnp.int32(0), tp(0.0), cfg)
        assert float(info["charged"]) == 1.0
        for _ in range(1, delay):
            assert bool(s.pend) and not bool(s.active)
            s, info = M.step(key, bank, s, jnp.bool_(True), jnp.int32(0), tp(0.0), cfg)
            assert float(info["charged"]) == 0.0, "a call while one is in flight is ignored, not charged"
        assert not bool(s.pend)
        assert bool(s.active) or int(s.path_len) <= int(s.prog), "the plan arrives exactly `delay` steps on"
        win, vec = M.observe(bank, s, cfg)
        assert win.shape == (5, 5, 7) and vec.shape == (11,)
        if bool(s.active):
            assert float(vec[VEC_PLAN_SLICE.start]) == 1.0


def test_window_is_egocentric(np_bank, bank):
    cfg = M.EnvConfig(view_radius=2)
    s = M.reset(jax.random.PRNGKey(5), bank, DOMAINS.index("maze"), tp(0.0), cfg)
    win, _ = M.observe(bank, s, cfg)
    grid = np_bank["grid"][int(s.layout)]
    r, c = np.asarray(s.pos)
    padded = np.pad(grid, 2, constant_values=WALL)
    assert (np.asarray(win[..., 0]) == (padded[r : r + 5, c : c + 5] == WALL)).all()
    assert float(win[..., PLAN_CHANNEL].sum()) == 0.0


def test_follow_bonus_and_exam(bank):
    cfg = M.EnvConfig(plan_delay=1)
    key = jax.random.PRNGKey(0)
    for seed in range(20):
        s = M.reset(jax.random.PRNGKey(seed), bank, 0, tp(0.0), cfg)
        s, _ = M.step(key, bank, s, jnp.bool_(True), jnp.int32(0), tp(0.0), cfg)  # the plan arrives
        if not bool(s.active):
            continue
        _, vec = M.observe(bank, s, cfg)
        sugg = np.asarray(vec[5:9])
        if sugg.sum() == 0:
            continue
        s2, info = M.step(key, bank, s, jnp.bool_(False), jnp.int32(int(np.argmax(sugg))), tp(0.0), cfg)
        assert float(info["follow"]) == 1.0
        assert int(s2.prog) == int(s.prog) + 1
        break
    else:
        pytest.fail("no followable plan found")
    s = M.reset(jax.random.PRNGKey(4), bank, 0, tp(0.0, exam=1.0), cfg)
    assert bool(s.exam)
    s, info = M.step(key, bank, s, jnp.bool_(True), jnp.int32(0), tp(0.0, exam=1.0), cfg)
    assert float(info["charged"]) == 0.0 and not bool(s.pend)


def test_auto_reset_and_ood_sampling(bank, np_bank):
    cfg = M.EnvConfig(max_steps=5)
    step = jax.jit(lambda k, s: M.step(k, bank, s, jnp.bool_(False), jnp.int32(0), tp(1.0), cfg))
    s = M.reset(jax.random.PRNGKey(0), bank, 1, tp(1.0), cfg)
    assert int(np_bank["split"][int(s.layout)]) == 2 and int(np_bank["domain"][int(s.layout)]) == 1
    dones = 0
    for i in range(12):
        s, info = step(jax.random.PRNGKey(i), s)
        dones += int(info["done"])
        if info["done"]:
            assert int(s.t) == 0 and int(s.ep_calls) == 0
    assert dones >= 2


@pytest.mark.parametrize("domain", DOMAINS)
def test_oracle_solves_every_domain(np_bank, bank, domain):
    """Following the true distance fields solves each domain (key, door, slides and all)."""
    d = DOMAINS.index(domain)
    cfg = M.EnvConfig(max_steps=200)
    for seed in range(3):
        s = M.reset(jax.random.PRNGKey(seed), bank, d, tp(0.5), cfg)
        layout = int(s.layout)
        got_door = False
        for _ in range(150):
            has_key = bool(s.has_key)
            need_key = bool(np_bank["has_key_task"][layout]) and not has_key
            field = np_bank["dist_key" if need_key else "dist_goal"][layout]
            nxt = np.asarray(successor_cells(bank, jnp.int32(layout), s.pos, s.has_key))
            a = int(np.argmin([field[tuple(x)] for x in nxt]))
            s, info = M.step(jax.random.PRNGKey(0), bank, s, jnp.bool_(False), jnp.int32(a), tp(0.5), cfg)
            got_door |= bool(s.door_open)
            if info["done"]:
                assert bool(info["success"]) and not bool(info["dead"])
                break
        else:
            pytest.fail("the oracle did not finish")
        if domain == "keydoor":
            assert got_door
            assert (np_bank["grid"][layout] == DOOR).sum() == 1
