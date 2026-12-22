"""Sub-agent and meta-agent: both GRU actor-critics (purejaxrl ppo_rnn style), all dense layers.

No convolutions anywhere: the sub-agent's input is a small egocentric window, so an MLP encoder is enough, and
dense layers + GRUs run well on XLA's CPU backend (CHTC CPU jobs).
"""

from __future__ import annotations

import functools

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from flax.linen.initializers import constant, orthogonal


class ScannedRNN(nn.Module):
    @functools.partial(
        nn.scan, variable_broadcast="params", in_axes=0, out_axes=0, split_rngs={"params": False}
    )
    @nn.compact
    def __call__(self, carry, x):
        ins, resets = x
        carry = jnp.where(resets[:, None], self.initialize_carry(ins.shape[0], carry.shape[-1]), carry)
        new_carry, y = nn.GRUCell(features=carry.shape[-1])(carry, ins)
        return new_carry, y

    @staticmethod
    def initialize_carry(batch_size, hidden_size):
        return jnp.zeros((batch_size, hidden_size), jnp.float32)


class SubNet(nn.Module):
    """pi(a | history of (window, vec)) and V. Inputs are time-major: win [T,B,W,W,C], vec [T,B,V], resets [T,B]."""

    hidden: int = 128
    num_actions: int = 4

    @nn.compact
    def __call__(self, h, x):
        win, vec, resets = x
        f = jnp.concatenate([win.reshape((*win.shape[:2], -1)), vec], axis=-1)
        e = nn.relu(nn.Dense(self.hidden, kernel_init=orthogonal(np.sqrt(2)))(f))
        e = nn.relu(nn.Dense(self.hidden, kernel_init=orthogonal(np.sqrt(2)))(e))
        h, out = ScannedRNN()(h, (e, resets))
        z = jnp.concatenate([out, e], axis=-1)
        a = nn.relu(nn.Dense(self.hidden, kernel_init=orthogonal(np.sqrt(2)))(z))
        logits = nn.Dense(self.num_actions, kernel_init=orthogonal(0.01), bias_init=constant(0.0))(a)
        v = nn.relu(nn.Dense(self.hidden, kernel_init=orthogonal(np.sqrt(2)))(z))
        v = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(v)
        return h, logits, v.squeeze(-1)


class MetaNet(nn.Module):
    """Call / no-call policy over the stream of the sub-agent's action probabilities (+ plan status bits).

    `init_call_logit` is a fixed offset on the call logit, so the untrained meta-agent calls rarely rather
    than on half of all steps.
    """

    hidden: int = 64
    init_call_logit: float = -2.0

    @nn.compact
    def __call__(self, h, x):
        obs, dones = x  # [T,B,F], [T,B]
        emb = nn.relu(nn.Dense(self.hidden, kernel_init=orthogonal(np.sqrt(2)))(obs))
        h, out = ScannedRNN()(h, (emb, dones))
        a = nn.relu(nn.Dense(self.hidden, kernel_init=orthogonal(2.0))(out))
        logits = nn.Dense(2, kernel_init=orthogonal(0.01), bias_init=constant(0.0))(a)
        logits = logits + jnp.array([0.0, self.init_call_logit])
        v = nn.relu(nn.Dense(self.hidden, kernel_init=orthogonal(2.0))(out))
        v = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(v)
        return h, logits, v.squeeze(-1)


TOP_K = 4
META_OBS_DIM = TOP_K + 4  # probs (top-k), normalized entropy, change since last step, in flight, plan active


def meta_features(probs, prev_probs, in_flight, active, kind: str = "sorted"):
    """The meta-agent's input, computed from the sub-agent's action probabilities only (+ 2 plan-status bits).

    kind="sorted": the probabilities in descending order, so the input does not depend on which action is which
    (a direction prior learned in one domain cannot leak into another, and any action space with >= TOP_K
    actions maps to the same input). kind="raw": in action order (the original design).
    The change term is the total-variation distance to the previous step's probabilities (0 at episode start).
    """
    n = probs.shape[-1]
    ent = -(probs * jnp.log(probs + 1e-8)).sum(-1) / jnp.log(n)
    p = -jnp.sort(-probs, axis=-1)[..., :TOP_K] if kind == "sorted" else probs[..., :TOP_K]
    tv = 0.5 * jnp.abs(probs - prev_probs).sum(-1)
    f32 = lambda x: x[..., None].astype(jnp.float32)
    return jnp.concatenate([p, f32(ent), f32(tv), f32(in_flight), f32(active)], axis=-1), ent


def init_sub(rng, net: SubNet, win_shape, vec_dim):
    h = ScannedRNN.initialize_carry(1, net.hidden)
    x = (jnp.zeros((1, 1, *win_shape)), jnp.zeros((1, 1, vec_dim)), jnp.zeros((1, 1), bool))
    return net.init(rng, h, x)


def init_meta(rng, net: MetaNet, batch: int = 1):
    h = ScannedRNN.initialize_carry(batch, net.hidden)
    x = (jnp.zeros((1, batch, META_OBS_DIM)), jnp.zeros((1, batch), bool))
    return net.init(rng, h, x)


def tree_stack(trees):
    return jax.tree.map(lambda *xs: jnp.stack(xs), *trees)
