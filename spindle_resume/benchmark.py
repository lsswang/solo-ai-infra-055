"""Acceptance benchmark: single-core time, peak RSS, and disk/IO breakdown.

The harness measures one continuous 40-step run against the same run split by
eight checkpoint/restart cycles (``resume.session``) -- the "40 步插八回" case
-- on the hidden-512 network, with prediction over 200 spindle probes, and
reports:

* total wall time and whether it is under the 1.2 s budget;
* peak resident memory and whether it is under the 420 MB ceiling;
* separate compute time and disk-write/read time so the cost split is explicit;
* both checkpoint strategies side-by-side (full vs incremental).

Run it::

    python -m spindle_resume.benchmark

The numbers are produced on the current process with the numeric runtime pinned
to one thread, matching the production resume path.
"""

from __future__ import annotations

import argparse
import json
import resource
import tempfile
import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

from . import runtime  # noqa: F401  (pin threads before numpy)
from .config import RunConfig
from .model import TrainState
from .resume import ResumeEngine, segment_from_split, validate_segments

import numpy as np


@dataclass
class TimingBreakdown:
    strategy: str
    total_seconds: float
    compute_seconds: float
    save_seconds: float
    save_bytes: int
    files_written: int
    load_seconds: float
    load_bytes: int
    files_read: int
    deltas_replayed: int
    prediction_equal: bool
    weight_equal: bool
    momentum_equal: bool


def _peak_rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports KiB; macOS reports bytes.  Normalise.
    if usage > 1 << 32:  # heuristically bytes
        return usage / (1024 * 1024)
    return usage / 1024.0


def _state_equal(a, b) -> Tuple[bool, bool, bool]:
    w = all(np.array_equal(x, y) for x, y in zip(a.weights, b.weights)) and all(
        np.array_equal(x, y) for x, y in zip(a.biases, b.biases)
    )
    v = all(np.array_equal(x, y) for x, y in zip(a.v_weights, b.v_weights)) and all(
        np.array_equal(x, y) for x, y in zip(a.v_biases, b.v_biases)
    )
    return w, v, (a.step, a.epoch, a.pos) == (b.step, b.epoch, b.pos)


def _measure_full_vs_incremental(
    cfg: RunConfig, mode: str, cycles: int = 8
) -> Tuple[TimingBreakdown, TrainState, TrainState]:
    """Compare continuous vs ``cycles``-checkpoint-cycles for one strategy."""
    steps_per = cfg.steps // cycles
    lengths = [steps_per] * cycles
    if sum(lengths) != cfg.steps:
        # Distribute the remainder so lengths still tile exactly.
        lengths = [cfg.steps // cycles + (1 if i < cfg.steps % cycles else 0)
                   for i in range(cycles)]

    with tempfile.TemporaryDirectory() as cont_dir, tempfile.TemporaryDirectory() as seg_dir:
        # Continuous reference.
        t0 = time.perf_counter()
        cont_engine = ResumeEngine(cfg, cont_dir, mode=mode, base_every=max(1, cycles))
        cont = cont_engine.run_continuous()
        cont_seconds = time.perf_counter() - t0

        # Segmented with power-loss resume between every stretch.
        segments = segment_from_split(cfg.steps, cycles, lengths)
        validate_segments(segments, cfg.steps)
        seg_engine = ResumeEngine(cfg, seg_dir, mode=mode, base_every=max(1, cycles))
        t0 = time.perf_counter()
        seg = seg_engine.run_segmented(segments, simulate_power_loss=True)
        seg_seconds = time.perf_counter() - t0

        w_eq, v_eq, meta_eq = _state_equal(cont.state, seg.state)
        pred_eq = bool(np.array_equal(cont.predictions, seg.predictions))

        save_seconds = sum(s.seconds for s in seg.saves)
        save_bytes = sum(s.bytes_written for s in seg.saves)
        files_written = sum(s.files_written for s in seg.saves)
        load_seconds = sum(s.seconds for s in seg.loads)
        load_bytes = sum(s.bytes_read for s in seg.loads)
        files_read = sum(s.files_read for s in seg.loads)
        replayed = sum(getattr(s, "deltas_replayed", 0) for s in seg.loads)

        # The segmented wall = compute + saves + loads; attribute compute as the
        # remainder so the disk split is explicit.
        compute_seconds = max(0.0, seg_seconds - save_seconds - load_seconds)

        breakdown = TimingBreakdown(
            strategy=mode,
            total_seconds=seg_seconds,
            compute_seconds=compute_seconds,
            save_seconds=save_seconds,
            save_bytes=save_bytes,
            files_written=files_written,
            load_seconds=load_seconds,
            load_bytes=load_bytes,
            files_read=files_read,
            deltas_replayed=replayed,
            prediction_equal=pred_eq,
            weight_equal=w_eq,
            momentum_equal=v_eq and meta_eq,
        )
        return breakdown, cont.state, seg.state


def run_benchmark(
    steps: int = 40,
    cycles: int = 8,
    sizes: Tuple[int, ...] = (32, 512, 512, 1),
    n_probes: int = 200,
) -> Dict[str, object]:
    cfg = RunConfig(steps=steps, n_probes=n_probes, sizes=sizes)
    # A divisible epoch stream is required; the default config's n_samples/batch
    # already divides (256/32).  If custom sizes change nothing here.

    results: Dict[str, object] = {"config": asdict(cfg), "cycles": cycles}
    entries = []
    for mode in ("full", "incremental"):
        breakdown, cont_state, seg_state = _measure_full_vs_incremental(cfg, mode, cycles)
        entries.append(asdict(breakdown))

    results["strategies"] = entries
    results["peak_rss_mb"] = _peak_rss_mb()
    results["budget_seconds"] = 1.2
    results["rss_budget_mb"] = 420.0

    best = min(entries, key=lambda e: e["total_seconds"])
    results["fastest_strategy"] = best["strategy"]
    results["recommended_strategy"] = _recommend(entries)
    results["under_time_budget"] = best["total_seconds"] <= 1.2
    results["under_rss_budget"] = results["peak_rss_mb"] <= 420.0
    results["all_exact"] = all(
        e["weight_equal"] and e["momentum_equal"] and e["prediction_equal"]
        for e in entries
    )
    return results


def _recommend(entries: List[Dict[str, object]]) -> str:
    """Pick the safest strategy that still fits the 1.2 s budget.

    Full snapshots are the recovery-safe default (single atomic file, no replay
    chain to verify).  Incremental is preferred only when it is genuinely faster
    *and* within budget -- which, for dense float state where XOR deltas are as
    large as the payload, it is not.
    """
    full = next(e for e in entries if e["strategy"] == "full")
    inc = next(e for e in entries if e["strategy"] == "incremental")
    if inc["total_seconds"] < full["total_seconds"] and inc["total_seconds"] <= 1.2:
        return "incremental"
    return "full"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="spindle_resume acceptance benchmark")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--cycles", type=int, default=8)
    parser.add_argument("--probes", type=int, default=200)
    args = parser.parse_args(argv)

    results = run_benchmark(steps=args.steps, cycles=args.cycles, n_probes=args.probes)
    print(json.dumps(results, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
