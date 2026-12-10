"""End-to-end acceptance checks for time, memory, and the dispatch hand-off."""

from __future__ import annotations

import numpy as np
import pytest

from spindle_resume import (
    DispatchConsole,
    Decision,
    Reason,
    RunConfig,
    run_continuous,
    run_segmented,
)
from spindle_resume.benchmark import run_benchmark, _peak_rss_mb
from spindle_resume.dispatch import proposal_from_predictions


def test_seven_plus_eight_cycles_bitwise_exact(tmp_path):
    """The '40 steps, 8 checkpoint restarts' case is bitwise-exact."""
    cfg = RunConfig()
    cont = run_continuous(cfg, str(tmp_path / "cont"))
    seg = run_segmented(cfg, str(tmp_path / "seg"), [5] * 8, mode="full")
    assert all(np.array_equal(x, y) for x, y in zip(cont.weights, seg.weights))
    assert all(
        np.array_equal(x, y) for x, y in zip(cont.state.v_weights, seg.state.v_weights)
    )
    assert np.array_equal(cont.predictions, seg.predictions)


def test_benchmark_envelope():
    """Acceptance: total single-core time < 1.2 s and peak RSS < 420 MB."""
    results = run_benchmark(steps=40, cycles=8, n_probes=200)
    assert results["all_exact"] is True
    assert results["under_time_budget"] is True, results["strategies"]
    assert results["under_rss_budget"] is True
    # Report actuals for visibility in -s runs.
    fastest = min(results["strategies"], key=lambda e: e["total_seconds"])
    assert fastest["total_seconds"] < 1.2
    assert results["peak_rss_mb"] < 420.0


def test_engine_predictions_drive_dispatch(tmp_path):
    """The resume engine's 200 probabilities feed the console end to end."""
    cfg = RunConfig()
    result = run_continuous(cfg, str(tmp_path))
    preds = result.predictions
    assert preds.shape == (200,)

    # Pick a threshold below the peak so the console sees a genuine jump.
    threshold = float(np.quantile(preds, 0.75))
    console = DispatchConsole(inventory={"W1": 5, "W2": 5}, stop_locks={"M2": "LOCK"})

    p_w1 = proposal_from_predictions(
        preds, consistency_id="C1", machine_id="M1", workshop_id="W1",
        version="v1", threshold=threshold,
    )
    p_w2 = proposal_from_predictions(
        preds, consistency_id="C2", machine_id="M2", workshop_id="W2",
        version="v1", threshold=threshold,
    )
    r1 = console.dispatch(p_w1)
    r2 = console.dispatch(p_w2)

    assert r1.dispatched is True
    assert r1.order.decision is Decision.DISPATCH_REPLACEMENT
    assert r2.dispatched is False
    assert Reason.MACHINE_STOP_LOCK in r2.order.reasons
    # Inventory moves only for the unlocked workshop.
    assert console.inventory("W1") == 4
    assert console.inventory("W2") == 5
