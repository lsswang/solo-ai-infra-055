"""Resume-safe tension-flow breakage training + spinner dispatch console.

Public surface:

* :class:`~spindle_resume.config.RunConfig` -- immutable run description.
* :class:`~spindle_resume.model.TrainState` / ``Trainer`` -- network + optimiser.
* :class:`~spindle_resume.checkpoint.CheckpointManager` -- atomic snapshots.
* :class:`~spindle_resume.resume.ResumeEngine` -- loss-free segmented resume.
* :class:`~spindle_resume.dispatch.DispatchConsole` -- 换锭派工台.
* :func:`~spindle_resume.benchmark.run_benchmark` -- acceptance measurement.
"""

from __future__ import annotations

from .config import RunConfig
from .model import (
    TrainState,
    Trainer,
    initial_state,
    predict_state,
    learning_rate,
)
from .checkpoint import (
    CheckpointManager,
    CheckpointError,
    atomic_write_bytes,
    cleanup_stale_temps,
    decode_full,
    encode_full,
)
from .resume import (
    ResumeEngine,
    RunResult,
    Segment,
    run_continuous,
    run_segmented,
    segment_from_split,
)
from .dispatch import (
    Assignment,
    Decision,
    DispatchConsole,
    Proposal,
    Reason,
    SignedWorkOrder,
    proposal_from_predictions,
)

__all__ = [
    "RunConfig",
    "TrainState",
    "Trainer",
    "initial_state",
    "predict_state",
    "learning_rate",
    "CheckpointManager",
    "CheckpointError",
    "atomic_write_bytes",
    "cleanup_stale_temps",
    "decode_full",
    "encode_full",
    "ResumeEngine",
    "RunResult",
    "Segment",
    "run_continuous",
    "run_segmented",
    "segment_from_split",
    "Assignment",
    "Decision",
    "DispatchConsole",
    "Proposal",
    "Reason",
    "SignedWorkOrder",
    "proposal_from_predictions",
]
