"""Tension-flow breakage model: MLP forward/backward, LR rhythm, sampler.

The network maps a synthetic tension vector to one breakage logit per spindle;
``sigmoid(logit)`` is the per-spindle breakage probability handed to the
dispatch console.  Everything here is written so that a resumed run reproduces
continuous execution *bit by bit*: reductions happen in a fixed order on a
single thread, the anneal phase is a pure function of the completed-step count,
and the sample order is a pure function of ``(sampler_seed, epoch)`` plus an
in-epoch cursor.

Importing this module pins numeric libraries to one thread *before* numpy
loads.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import List, Sequence, Tuple

from . import runtime  # noqa: F401  (pins numeric libs to one thread before numpy)
from .config import RunConfig

import numpy as np

DTYPE = np.float32

# ---------------------------------------------------------------------------
# Randomness that is rebuilt, never snapshotted
# ---------------------------------------------------------------------------


def epoch_permutation(seed: int, epoch: int, n: int) -> np.ndarray:
    """Deterministic shuffle for one epoch, indexed by a named seed + epoch.

    Because the permutation is regenerated from ``(seed, epoch)`` the raw RNG
    state never has to be persisted: only the epoch and the in-epoch cursor are
    part of the checkpoint.  This is what keeps shuffle order identical across
    a process restart.
    """
    return np.random.default_rng([int(seed), int(epoch)]).permutation(n)


def build_dataset(cfg: RunConfig) -> Tuple[np.ndarray, np.ndarray]:
    """Synthetic tension stream and per-input breakage target.

    Shapes are ``X: (n_samples, input_dim)`` and ``T: (n_samples, 1)``; the
    single-column target keeps the output/logit shape aligned for the backward
    pass.
    """
    rng = np.random.default_rng(cfg.data_seed)
    x = rng.standard_normal((cfg.n_samples, cfg.input_dim), dtype=DTYPE)
    target = _sigmoid(x[:, :1] * DTYPE(1.2))
    return np.ascontiguousarray(x), np.ascontiguousarray(target)


def build_probes(cfg: RunConfig) -> np.ndarray:
    """The fixed ``n_probes`` spindle tension vectors used for prediction."""
    rng = np.random.default_rng(cfg.probe_seed)
    return np.ascontiguousarray(
        rng.standard_normal((cfg.n_probes, cfg.input_dim), dtype=DTYPE)
    )


# ---------------------------------------------------------------------------
# Parameters and state
# ---------------------------------------------------------------------------


def init_parameters(cfg: RunConfig) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """He-init weights and zero biases from ``cfg.init_seed``."""
    rng = np.random.default_rng(cfg.init_seed)
    weights: List[np.ndarray] = []
    biases: List[np.ndarray] = []
    for i in range(cfg.n_layers):
        fan_in, fan_out = cfg.sizes[i], cfg.sizes[i + 1]
        scale = DTYPE(np.sqrt(2.0 / fan_in))
        w = rng.standard_normal((fan_in, fan_out), dtype=DTYPE) * scale
        weights.append(np.ascontiguousarray(w, dtype=DTYPE))
        biases.append(np.zeros(fan_out, dtype=DTYPE))
    return weights, biases


def zero_momentum(cfg: RunConfig) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    w0, b0 = init_parameters(cfg)  # shapes only
    vw = [np.zeros_like(a) for a in w0]
    vb = [np.zeros_like(a) for a in b0]
    return vw, vb


@dataclass
class TrainState:
    """Complete, self-contained description of a run at a step boundary.

    This is the unit a checkpoint persists.  It contains the network weights,
    the momentum buffers, and the *cursor pair* ``(step, epoch, pos)``:

    * ``step`` is the anneal phase (completed optimisation steps);
    * ``epoch`` selects the sampler permutation;
    * ``pos`` is the in-epoch cursor (may equal ``n_samples`` right after the
      last batch of an epoch).

    Given the config, this state alone reproduces the continuation exactly.
    """

    config: RunConfig
    weights: List[np.ndarray]
    biases: List[np.ndarray]
    v_weights: List[np.ndarray]
    v_biases: List[np.ndarray]
    step: int
    epoch: int
    pos: int

    def copy(self) -> "TrainState":
        return TrainState(
            config=self.config,
            weights=[a.copy() for a in self.weights],
            biases=[a.copy() for a in self.biases],
            v_weights=[a.copy() for a in self.v_weights],
            v_biases=[a.copy() for a in self.v_biases],
            step=self.step,
            epoch=self.epoch,
            pos=self.pos,
        )


def initial_state(cfg: RunConfig) -> TrainState:
    weights, biases = init_parameters(cfg)
    v_weights, v_biases = zero_momentum(cfg)
    return TrainState(cfg, weights, biases, v_weights, v_biases, step=0, epoch=0, pos=0)


# ---------------------------------------------------------------------------
# Numerics
# ---------------------------------------------------------------------------


def _sigmoid(z: np.ndarray) -> np.ndarray:
    # Single, stable formula (no branchy numerically-different paths) so the
    # forward value is identical on every process.
    out = 1.0 / (1.0 + np.exp(-z))
    return out.astype(DTYPE, copy=False)


def learning_rate(step: int, cfg: RunConfig) -> float:
    """Warm-up then cosine anneal, phase driven purely by ``step``.

    ``step`` is the number of completed updates: the LR applied to the update
    that produces step ``s`` is ``learning_rate(s)``.  A resumed run restores
    ``step`` and therefore resumes at the exact anneal phase.
    """
    peak = cfg.peak_lr
    warm = cfg.warmup
    if step < warm:
        return peak * (step + 1) / warm
    progress = (step - warm) / max(1, cfg.steps - warm)
    return peak * 0.5 * (1.0 + float(np.cos(np.pi * progress)))


def _forward(
    weights: Sequence[np.ndarray], biases: Sequence[np.ndarray], x: np.ndarray
) -> Tuple[np.ndarray, Tuple[np.ndarray, ...]]:
    """ReLU MLP forward returning the output logits and a backward cache."""
    acts: List[np.ndarray] = [x]
    pre_acts: List[np.ndarray] = []
    h = x
    n = len(weights)
    for i in range(n - 1):
        z = h @ weights[i] + biases[i]
        pre_acts.append(z)
        h = np.maximum(z, DTYPE(0.0))
        acts.append(h)
    logits = h @ weights[-1] + biases[-1]
    pre_acts.append(logits)
    return logits, (acts, pre_acts)


def _backward(
    weights: Sequence[np.ndarray],
    cache: Tuple[np.ndarray, ...],
    target: np.ndarray,
    clip_norm: float,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Backprop for a single-logit output with a mean-over-batch loss.

    Gradient order and clipping are fixed so the result is reproducible.
    """
    acts, pre_acts = cache
    logits = pre_acts[-1]
    batch = target.shape[0]
    p = _sigmoid(logits)
    delta = (p - target) / DTYPE(batch)

    grad_w: List[np.ndarray] = [None] * len(weights)  # type: ignore[list-item]
    grad_b: List[np.ndarray] = [None] * len(weights)  # type: ignore[list-item]

    last = len(weights) - 1
    grad_w[last] = acts[last].T @ delta
    grad_b[last] = delta.sum(axis=0)

    for i in range(last, 0, -1):
        d_h = delta @ weights[i].T
        d_h = np.where(pre_acts[i - 1] > 0, d_h, DTYPE(0.0))
        grad_w[i - 1] = acts[i - 1].T @ d_h
        grad_b[i - 1] = d_h.sum(axis=0)
        delta = d_h

    # Global-norm clipping in a fixed accumulation order (float64 for the norm
    # only; the applied scale is float32).
    sq = 0.0
    for g in grad_w:
        sq += float(np.sum(g.astype(np.float64) ** 2))
    for g in grad_b:
        sq += float(np.sum(g.astype(np.float64) ** 2))
    norm = float(np.sqrt(sq))
    if norm > clip_norm:
        # Monotone inverse-scale clip: direction preserved, magnitude pinned to
        # clip_norm.  A single float32 scale keeps the result reproducible.
        scale = DTYPE(clip_norm / norm)
        grad_w = [g * scale for g in grad_w]
        grad_b = [g * scale for g in grad_b]
    return grad_w, grad_b


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------


class Trainer:
    """Optimiser loop over a mutable :class:`TrainState`."""

    def __init__(self, state: TrainState):
        self.state = state
        self._x, self._target = build_dataset(state.config)
        self._probes = build_probes(state.config)

    @classmethod
    def fresh(cls, cfg: RunConfig) -> "Trainer":
        return cls(initial_state(cfg))

    @classmethod
    def resume(cls, state: TrainState) -> "Trainer":
        return cls(state)

    @property
    def step(self) -> int:
        return self.state.step

    def _next_indices(self) -> np.ndarray:
        st = self.state
        cfg = st.config
        if st.pos + cfg.batch > cfg.n_samples:
            # Advance to the next epoch; regenerate permutation from names.
            st.epoch += 1
            st.pos = 0
        perm = epoch_permutation(cfg.sampler_seed, st.epoch, cfg.n_samples)
        idx = perm[st.pos : st.pos + cfg.batch]
        st.pos += cfg.batch
        return idx

    def step_once(self) -> None:
        st = self.state
        cfg = st.config
        idx = self._next_indices()
        xb = self._x[idx]
        tb = self._target[idx]

        logits, cache = _forward(st.weights, st.biases, xb)
        grad_w, grad_b = _backward(st.weights, cache, tb, cfg.clip_norm)
        lr = DTYPE(learning_rate(st.step, cfg))
        mom = DTYPE(cfg.momentum)

        for i in range(cfg.n_layers):
            # New arrays (not in-place) so a checkpoint can hold an immutable
            # reference to each buffer without aliasing the live one.
            st.v_weights[i] = mom * st.v_weights[i] + grad_w[i]
            st.v_biases[i] = mom * st.v_biases[i] + grad_b[i]
            st.weights[i] = st.weights[i] - lr * st.v_weights[i]
            st.biases[i] = st.biases[i] - lr * st.v_biases[i]

        st.step += 1

    def run(self, n_steps: int) -> None:
        for _ in range(n_steps):
            self.step_once()

    def predict(self) -> np.ndarray:
        """Probability of breakage for each of the ``n_probes`` spindles."""
        logits, _ = _forward(self.state.weights, self.state.biases, self._probes)
        return _sigmoid(logits).reshape(-1)


def predict_state(state: TrainState) -> np.ndarray:
    """Per-spindle breakage probabilities for a saved state (no Trainer needed)."""
    probes = build_probes(state.config)
    logits, _ = _forward(state.weights, state.biases, probes)
    return _sigmoid(logits).reshape(-1)


def config_digest(cfg: RunConfig) -> bytes:
    """16-byte fingerprint of every field that affects the numbers."""
    fields = "|".join(
        str(f) for f in (
            cfg.sizes,
            cfg.n_samples,
            cfg.batch,
            cfg.steps,
            cfg.warmup,
            cfg.peak_lr,
            cfg.momentum,
            cfg.clip_norm,
            cfg.n_probes,
            cfg.init_seed,
            cfg.data_seed,
            cfg.probe_seed,
            cfg.sampler_seed,
        )
    )
    return hashlib.blake2b(fields.encode("utf-8"), digest_size=16).digest()
