"""Hand-written meta policies, expressed as dynamic hyperparameters of the one compiled trainer.

A heuristic call happens when any enabled rule fires:
  always  (h_always=1): call whenever no request is in flight;
  random  (h_rate>0):   call with probability h_rate per step;
  entropy (h_tau<=1):   call when the sub-agent's normalized action entropy exceeds h_tau;
  periodic(h_period>0): call every h_period steps of the episode.
Since they're all dynamic, evaluating many of them reuses one compiled program.
"""

from __future__ import annotations

OFF = dict(use_learned=False, h_always=0.0, h_rate=0.0, h_tau=2.0, h_period=0)


def learned() -> dict:
    return {**OFF, "use_learned": True}


def never() -> dict:
    return dict(OFF)


def always() -> dict:
    return {**OFF, "h_always": 1.0}


def random_rate(rate: float) -> dict:
    return {**OFF, "h_rate": float(rate)}


def entropy_threshold(tau: float) -> dict:
    return {**OFF, "h_tau": float(tau)}


def periodic(k: int) -> dict:
    return {**OFF, "h_period": int(k)}
