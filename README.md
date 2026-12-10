# spindle-resume — 棉纺断头预警 · 断点无损续跑

Loss-free, bit-exact checkpoint/resume for a synthetic **tension-flow breakage
model**, wired to a **spinner dispatch console** (换锭派工台). A cotton mill loses
power mid-run; this engine makes a two- or three-way interrupted run produce
*fixed-point-identical* final weights, optimiser buffers, and per-spindle
breakage probabilities — matching one uninterrupted run exactly.

```
python -m pytest            # 33 tests (bit-exactness, ablations, atomicity, dispatch)
python -m spindle_resume.benchmark   # acceptance timing / memory / disk report
```

## Why the old failure ("光抄网络权重") happened

A checkpoint that saves *only* network weights loses three things that steer the
next update, and every one of them silently reshapes the finale:

| Omitted | Effect on resume | Observed divergence |
|---|---|---|
| momentum buffers | restart from zero | **199 / 200** spindles flip (>1e-4) |
| anneal cursor `step` | LR phase resets to warm-up | **200 / 200** spindles flip |
| sampler cursor `(epoch, pos)` | shuffle order restarts | **200 / 200** spindles flip |

The tests assert these divergences (`tests/test_resume.py`), so the fix is
*proven* to matter, not just asserted.

## What a checkpoint must contain

One atomic unit holds everything that influences the next update:

- network **weights** and **biases**,
- **momentum** buffers (per layer),
- the **anneal cursor** `step` (drives the warm-up→cosine LR rhythm),
- the **sampler cursor** `(epoch, pos)` (drives shuffle order).

The raw RNG stream is *not* stored: sample order is regenerated as a pure
function of `(sampler_seed, epoch)` — see `model.epoch_permutation`. That is why
`(epoch, pos)` alone is sufficient and survives a process restart.

## Determinism

`runtime.ensure_single_thread()` pins BLAS/OMP/MKL to one thread *before numpy
imports*, so matrix-multiply reductions happen in the same order every process.
All state is `float32`; the global-norm clip accumulates in `float64` only for the
norm and applies a single `float32` scale. The result: continuous and segmented
runs match **bit for bit**, across separate interpreter processes.

## Checkpoint strategies (the 1.2 s / recovery trade-off)

Both are implemented in `checkpoint.py` and measured in `benchmark.py`.

- **`full` (default, recommended).** Rewrite the whole compact binary snapshot
  every checkpoint via write-temp → `fsync` → `os.replace` → `fsync(dir)`.
  Recovery is a single decode — no replay, nothing to verify but one checksum.
- **`incremental`.** One baseline + per-checkpoint XOR deltas + a manifest
  cursor log (`prev`/`checksum` chain). Conceptually amortises a single write,
  **but** float bit-patterns flip densely under an optimiser step, so XOR deltas
  are ≈ full size (`save_bytes` above is indistinguishable) **and** replay +
  chain verification add cost. Measured on this workload it is *slower*
  (0.18 s vs 0.11 s), so the benchmark recommends `full`.

The report does not assume the trade-off — it prints compute/save/load split,
bytes written/read, and delta replay count so the choice is justified by data.

### Acceptance envelope (measured, single core, 40 steps, 8 restart cycles, 200 probes)

| | total | peak RSS | weights/momentum/probs exact |
|---|---|---|---|
| **full** | **0.11 s** (budget 1.2 s) | **~71 MB** (ceiling 420 MB) | ✅ / ✅ / ✅ |
| incremental | 0.18 s | ~71 MB | ✅ / ✅ / ✅ |

Headroom is roughly 10× on time and 6× on memory; the 200-probe prediction is a
0.001 s forward pass and the 2.2 MB snapshot fits comfortably in RAM.

## Atomicity / power-cut safety

- Temp file is uniquely named per write; on any error it is unlinked, so a torn
  half-file never becomes `latest.spin`.
- `os.replace` is atomic on POSIX; the destination is either the previous
  complete file or the new complete one.
- Every file carries a BLAKE2b body checksum; a truncated or bit-flipped file
  is **rejected**, never loaded (`test_torn_file_is_rejected`,
  `test_checksum_rejects_single_bit_flip`).
- A config fingerprint (all numeric fields) is baked into the header; loading
  with a different `RunConfig` raises.
- Incremental chains verify `parent == chain-head` at every hop and compare
  cursors against the manifest, so a missing/misordered delta is detected.

## Dispatch console (换锭派工台)

`dispatch.py` consumes the 200 per-spindle probabilities and decides per
fine-spinning machine, consulting spare-spindle inventory and machine stop-lock
tickets:

| Situation | Outcome |
|---|---|
| peak prob ≥ threshold, unlocked, spares > 0 | **派工换锭** (observation → replacement, one spindle consumed) |
| peak prob ≥ threshold, machine lock present | **暂搁** (`machine_stop_lock`) |
| peak prob ≥ threshold, no spare in workshop | **暂搁** (`no_spare_spindle`) |
| no jump | keep **巡检观察**; optional hold hangs a lock / clears stock, then **暂搁** |
| proposal version older than registered | **暂搁** (`unsynchronised_old_version`), no state touched |
| neighbouring workshop locked/empty | **unaffected** — each proposal sees only its own workshop |

Signed orders are sealed and archived; `query(order_id)` returns the original
probabilities and comment **verbatim** — never recomputed.

## Layout

```
spindle_resume/
  config.py      RunConfig (immutable, fingerprinted)
  runtime.py     single-thread pin (import-time)
  model.py       MLP fwd/bwd, LR rhythm, sampler, TrainState
  checkpoint.py  atomic full + incremental base/delta, checksums, locking
  resume.py      ResumeEngine (continuous vs segmented power-loss resume)
  benchmark.py   acceptance timing / RSS / disk report
  dispatch.py    换锭派工台 decision engine + sealed order archive
tests/           bit-exactness · ablations · atomicity · dispatch · acceptance
```
