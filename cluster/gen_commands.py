"""Writes cluster/commands.txt: one HTCondor job per (experiment, arm, seed group), for cluster/eval.sub.

Every job runs one whole pipeline (python -m meta_agents.<exp>): its stages depend on each other only within the
job, so jobs never wait on each other. Seeds are vmapped inside a job (num_seeds); more seed groups = more jobs.
Each job writes to outputs/chtc/<preset>/<arm>/seed<k>, which eval.sh brings home.

    python cluster/gen_commands.py --small           # every pipeline at tiny scale: proves the image and the code
    python cluster/gen_commands.py --bench           # steps/s at a few num_envs, to size the scale preset
    python cluster/gen_commands.py --sanity          # the premise checks, one job per domain
    python cluster/gen_commands.py --exp1            # Exp 1 zero-shot (train on multiroom): call cost x plan delay
    python cluster/gen_commands.py --exp1_sources    # Exp 1 with each domain in turn as the training domain
    python cluster/gen_commands.py --exp2            # Exp 2: per domain x teaching bonus
    ... --pool gpu                                   # scale=gpu and JAX on CUDA (submit with eval_gpu.sub)

HTCondor passes each queued line as one argument, so "*" separates words (eval.sh splits on it) and no value may
contain a space. Leading KEY=VALUE words are environment for eval.sh.
"""

from __future__ import annotations

import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent

DOMAINS = ["multiroom", "maze", "lava", "keydoor", "ice"]
SEED_GROUPS = [0, 1, 2]  # each group is one job running cfg.num_seeds seeds; add groups for more seeds
WANDB = False  # True: every job logs to wandb (needs a real ~/.wandb_key on the access point, see eval.sub)


def presets(scale: str) -> dict[str, list[tuple[str, list[str]]]]:
    """preset -> [(arm label, [module, overrides...])]."""
    p = {}
    p["small"] = [
        ("exp1", ["exp1", "scale=tiny", "exp1.finetune=true"]),
        ("exp2", ["exp2", "scale=tiny", "exp2.domains=[maze]"]),
        ("sanity", ["sanity", "scale=tiny", "sanity.domains=[multiroom]"]),
        ("bench", ["bench", "scale=tiny", "bench.num_envs=[16]", "bench.updates=2"]),
    ]
    p["bench"] = [("bench", ["bench", f"scale={scale}", "bench.num_envs=[64,128,256,512]", "bench.updates=10"])]
    p["sanity"] = [(f"sanity_{d}", ["sanity", f"scale={scale}", f"sanity.domains=[{d}]"]) for d in DOMAINS]
    p["exp1"] = [
        (f"exp1_cost{cost}_delay{delay}", ["exp1", f"scale={scale}", f"reward.call_cost={cost}",
                                           f"env.plan_delay={delay}"])
        for cost in (0.01, 0.03, 0.1)
        for delay in (1, 3, 6)
    ]
    p["exp1_sources"] = [
        (f"exp1_src_{d}", ["exp1", f"scale={scale}", f"exp1.train_domains=[{d}]", "exp1.in_domain_meta=false"])
        for d in DOMAINS
    ]
    p["exp2"] = [
        (f"exp2_{d}_eta{eta}", ["exp2", f"scale={scale}", f"exp2.domains=[{d}]", f"exp2.teach_eta={eta}"])
        for d in DOMAINS
        for eta in (0.1, 0.5)
    ]
    return p


def job_line(preset: str, label: str, spec: list[str], group: int, pool: str) -> str:
    module, *overrides = spec
    out = f"outputs/chtc/{preset}/{label}/seed{group}"
    words = [f"JAX_PLATFORMS={'cuda' if pool == 'gpu' else 'cpu'}", "python3", "-m", f"meta_agents.{module}",
             *overrides, f"seed={group}", f"out_dir={out}", "log_every=50"]
    if WANDB:
        words += ["wandb.enabled=true", f"wandb.project=rl_meta_agents_{preset}", f"wandb.group={label}"]
    for w in words:
        if " " in w or "*" in w:
            raise ValueError(f"no spaces or '*' allowed in a job word: {w!r}")
    return "*".join(words)


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    for name in presets("cpu"):
        g.add_argument(f"--{name}", action="store_true")
    ap.add_argument("--pool", choices=("cpu", "gpu"), default="cpu")
    args = ap.parse_args()
    ps = presets(args.pool)
    preset = next(name for name in ps if getattr(args, name))
    groups = [0] if preset in ("small", "bench", "sanity") else SEED_GROUPS
    lines = [job_line(preset, label, spec, s, args.pool) for label, spec in ps[preset] for s in groups]
    (HERE / "commands.txt").write_text("\n".join(lines) + "\n")
    (HERE / "commands_clean.txt").write_text("\n".join(line.replace("*", " ") for line in lines) + "\n")
    print(f"{len(lines)} jobs ({preset}, {args.pool} pool) -> cluster/commands.txt")


if __name__ == "__main__":
    main()
