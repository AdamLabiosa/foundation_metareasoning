"""GAE and clipped-PPO losses (purejaxrl conventions), with per-sample loss masks."""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class PPOConfig:
    lr: float = 2.5e-4
    update_epochs: int = 4
    num_minibatches: int = 4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5


def gae(values, rewards, dones, last_val, gamma, lam):
    """values/rewards/dones: [T,...]; dones[t] = the episode ended at transition t."""

    def f(carry, x):
        adv, next_v = carry
        d, v, r = x
        nd = 1.0 - d.astype(jnp.float32)
        delta = r + gamma * next_v * nd - v
        adv = delta + gamma * lam * nd * adv
        return (adv, v), adv

    _, advs = jax.lax.scan(f, (jnp.zeros_like(last_val), last_val), (dones, values, rewards), reverse=True)
    return advs, advs + values


def masked_mean(x, m):
    return (x * m).sum() / jnp.maximum(m.sum(), 1.0)


def normalize_adv(adv, m):
    mu = masked_mean(adv, m)
    sd = jnp.sqrt(masked_mean((adv - mu) ** 2, m))
    return (adv - mu) / (sd + 1e-8)


def ppo_terms(logits, value, action, old_logp, old_value, adv, targets, mask, cfg: PPOConfig):
    """Returns (loss, aux) for one minibatch; every term is a masked mean."""
    logp_all = jax.nn.log_softmax(logits)
    logp = jnp.take_along_axis(logp_all, action[..., None], -1)[..., 0]
    ratio = jnp.exp(logp - old_logp)
    adv = normalize_adv(adv, mask)
    pg = -jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * adv)
    v_clipped = old_value + jnp.clip(value - old_value, -cfg.clip_eps, cfg.clip_eps)
    vloss = 0.5 * jnp.maximum((value - targets) ** 2, (v_clipped - targets) ** 2)
    ent = -(jnp.exp(logp_all) * logp_all).sum(-1)
    pg_l, v_l, ent_l = masked_mean(pg, mask), masked_mean(vloss, mask), masked_mean(ent, mask)
    loss = pg_l + cfg.vf_coef * v_l - cfg.ent_coef * ent_l
    approx_kl = masked_mean((ratio - 1) - (logp - old_logp), mask)
    return loss, dict(pg_loss=pg_l, v_loss=v_l, entropy=ent_l, approx_kl=approx_kl)
