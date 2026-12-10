"""Immutable run configuration for the tension-flow breakage model.

Every source of randomness is named explicitly so that a training run is
fully described by history ``(config, steps_executed)``.  This is what makes
loss-free resume possible: nothing about a run lives in an unnamed global RNG
stream that would have to be serialised separately.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class RunConfig:
    """Configuration for one synthetic tension-flow training run.

    Sizes are ``(input, hidden, hidden, output)``.  The default is the
    acceptance shape: a 512-wide hidden stack that emits one breakage logit
    per spindle, evaluated against ``n_probes`` = 200 spindle probes.
    """

    sizes: Tuple[int, ...] = (32, 512, 512, 1)
    n_samples: int = 256
    batch: int = 32
    steps: int = 40

    # LR rhythm: linear warm-up then cosine annealing, phase driven by `step`.
    warmup: int = 6
    peak_lr: float = 0.05

    # Optimiser: momentum buffer + global-norm clipping.
    momentum: float = 0.9
    clip_norm: float = 1.0

    n_probes: int = 200

    # Named randomness.  Sampler order is regenerated from (seed, epoch), so it
    # never needs to be persisted as raw RNG state.
    init_seed: int = 7
    data_seed: int = 101
    probe_seed: int = 202
    sampler_seed: int = 303

    def __post_init__(self) -> None:
        if len(self.sizes) < 2:
            raise ValueError("sizes must describe at least one layer")
        if self.n_samples % self.batch != 0:
            # A divisible stream keeps the per-epoch cursor exact (no tail
            # batches), which is what lets (epoch, pos) alone capture sampler
            # state.
            raise ValueError("n_samples must be a multiple of batch")
        if not (0 <= self.warmup < self.steps):
            raise ValueError("warmup must be in [0, steps)")

    @property
    def n_layers(self) -> int:
        return len(self.sizes) - 1

    @property
    def input_dim(self) -> int:
        return self.sizes[0]
