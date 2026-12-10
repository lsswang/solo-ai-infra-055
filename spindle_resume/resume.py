"""Loss-free resume engine.

:class:`ResumeEngine` drives a :class:`~spindle_resume.model.Trainer`, saving a
checkpoint at chosen step boundaries and (optionally) simulating a power cut by
dropping the in-memory process state entirely and reloading from disk.  The
goal is a single invariant:

    a run executed as one continuous stretch and the same run executed as
    several checkpoint/resume segments produce *bit-for-bit* identical final
    weights, momentum buffers, and per-spindle predictions.

Reaching that invariant requires saving, in one atomic unit, everything that
influences the next update:

* network weights and biases,
* the momentum buffers,
* the anneal cursor ``step`` (drives the LR phase), and
* the sampler cursor ``(epoch, pos)`` (drives the shuffle order).

Omit any one and the resumed run silently diverges: momentum from zero,
anneal phase reset, or shuffle order restart (see the ablation cases in
``tests/test_resume.py``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from .checkpoint import CheckpointManager, LoadStats, SaveStats
from .config import RunConfig
from .model import TrainState, Trainer, predict_state

import numpy as np


@dataclass
class Segment:
    """One uninterrupted stretch between two on-disk checkpoints."""

    start_step: int
    n_steps: int

    @property
    def end_step(self) -> int:
        return self.start_step + self.n_steps


@dataclass
class RunResult:
    state: TrainState
    predictions: np.ndarray
    saves: List[SaveStats]
    loads: List[LoadStats]

    @property
    def weights(self) -> List[np.ndarray]:
        return self.state.weights

    @property
    def momentum(self) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        return self.state.v_weights, self.state.v_biases


def validate_segments(segments: Sequence[Segment], steps: int) -> None:
    """Segments must tile ``[0, steps)`` exactly, in order."""
    cursor = 0
    for seg in segments:
        if seg.start_step != cursor:
            raise ValueError(
                f"segment starts at {seg.start_step}, expected {cursor}"
            )
        if seg.n_steps <= 0:
            raise ValueError("segment length must be positive")
        cursor += seg.n_steps
    if cursor != steps:
        raise ValueError(f"segments cover {cursor} steps, expected {steps}")


def segment_from_split(total: int, n_segments: int, lengths: Optional[Sequence[int]] = None) -> List[Segment]:
    """Build segments either from explicit lengths or an even split."""
    if lengths is None:
        if total % n_segments != 0:
            raise ValueError(f"{total} not divisible by {n_segments}")
        lengths = [total // n_segments] * n_segments
    if sum(lengths) != total:
        raise ValueError(f"lengths sum to {sum(lengths)}, expected {total}")
    segments = []
    cursor = 0
    for length in lengths:
        segments.append(Segment(cursor, length))
        cursor += length
    return segments


class ResumeEngine:
    """Run training with periodic checkpoints and exact restart semantics.

    Parameters
    ----------
    config:
        Immutable run configuration.
    checkpoint_dir:
        Directory for checkpoint files.
    mode:
        ``"full"`` or ``"incremental"`` checkpoint strategy.
    manager:
        Optional pre-built manager (for custom ``base_every`` etc.).
    """

    def __init__(
        self,
        config: RunConfig,
        checkpoint_dir: str,
        mode: str = "full",
        *,
        base_every: int = 4,
        manager: Optional[CheckpointManager] = None,
    ):
        self.config = config
        self.mode = mode
        self.checkpoint_dir = checkpoint_dir
        self.manager = manager or CheckpointManager(
            checkpoint_dir, config, mode=mode, base_every=base_every
        )

    # ------------------------------------------------------------------
    def _restart_trainer(self) -> Tuple[Trainer, LoadStats]:
        """Reload state from disk and build a *fresh* Trainer around it.

        This is the power-cut path: no live python object survives, so nothing
        that was only held in memory can leak into the continuation.
        """
        state, load_stats = self.manager.load_latest_with_stats()
        return Trainer.resume(state), load_stats

    def run_segmented(
        self,
        segments: Sequence[Segment],
        *,
        simulate_power_loss: bool = True,
    ) -> RunResult:
        """Execute ``segments`` in order with a checkpoint after each.

        If ``simulate_power_loss`` is true, every segment after the first is
        preceded by a full teardown-and-reload (exactly as a power-cut resume
        would behave).  The first segment always starts from a fresh state.
        """
        validate_segments(segments, self.config.steps)
        saves: List[SaveStats] = []
        loads: List[LoadStats] = []

        trainer = Trainer.fresh(self.config)
        for i, seg in enumerate(segments):
            if i > 0 and simulate_power_loss:
                trainer, load_stats = self._restart_trainer()
                loads.append(load_stats)
            trainer.run(seg.n_steps)
            saves.append(self.manager.save(trainer.state))
        return self._finalize(trainer.state, saves, loads)

    def run_continuous(self) -> RunResult:
        """Straight-through run with a single final checkpoint (reference)."""
        trainer = Trainer.fresh(self.config)
        trainer.run(self.config.steps)
        stat = self.manager.save(trainer.state)
        return self._finalize(trainer.state, [stat], [])

    def _finalize(
        self, state: TrainState, saves: List[SaveStats], loads: List[LoadStats]
    ) -> RunResult:
        preds = predict_state(state)
        return RunResult(state, preds, saves, loads)


# -------------------------------------------------------------------
# Convenience functions (no engine object) for tests / the dispatch side
# -------------------------------------------------------------------


def run_continuous(
    config: RunConfig, checkpoint_dir: str, mode: str = "full"
) -> RunResult:
    return ResumeEngine(config, checkpoint_dir, mode=mode).run_continuous()


def run_segmented(
    config: RunConfig,
    checkpoint_dir: str,
    lengths: Sequence[int],
    mode: str = "full",
    *,
    simulate_power_loss: bool = True,
    base_every: int = 4,
) -> RunResult:
    segments = segment_from_split(config.steps, len(lengths), lengths)
    engine = ResumeEngine(
        config, checkpoint_dir, mode=mode, base_every=base_every
    )
    return engine.run_segmented(segments, simulate_power_loss=simulate_power_loss)
