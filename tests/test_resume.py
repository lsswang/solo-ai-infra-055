"""Tests: loss-free resume across splits, ablation failure modes, atomicity."""

from __future__ import annotations

import os

import numpy as np
import pytest

from spindle_resume import (
    CheckpointError,
    CheckpointManager,
    RunConfig,
    Trainer,
    encode_full,
    predict_state,
    run_continuous,
    run_segmented,
)
from spindle_resume.checkpoint import (
    decode_full,
    _DIGEST_BYTES,
)


@pytest.fixture(scope="module")
def cfg():
    return RunConfig()


@pytest.fixture(scope="module")
def reference(cfg, tmp_path_factory):
    d = tmp_path_factory.mktemp("continuous")
    return run_continuous(cfg, str(d))


def _assert_state_equal(a, b, label=""):
    assert all(np.array_equal(x, y) for x, y in zip(a.weights, b.weights)), f"{label} weights"
    assert all(np.array_equal(x, y) for x, y in zip(a.biases, b.biases)), f"{label} biases"
    assert all(
        np.array_equal(x, y) for x, y in zip(a.v_weights, b.v_weights)
    ), f"{label} momentum (weights)"
    assert all(
        np.array_equal(x, y) for x, y in zip(a.v_biases, b.v_biases)
    ), f"{label} momentum (biases)"
    assert (a.step, a.epoch, a.pos) == (b.step, b.epoch, b.pos), f"{label} cursors"


@pytest.mark.parametrize("lengths", [(17, 23), (9, 14, 17), (20, 20), (1, 39)])
def test_two_and_three_segment_resume_is_bitwise_identical(cfg, reference, tmp_path, lengths):
    for mode in ("full", "incremental"):
        d = tmp_path / f"seg_{mode}_{'_'.join(map(str, lengths))}"
        result = run_segmented(cfg, str(d), list(lengths), mode=mode, base_every=4)
        _assert_state_equal(reference.state, result.state, label=f"{mode} {lengths}")
        assert np.array_equal(reference.predictions, result.predictions)
        assert result.predictions.shape == (cfg.n_probes,)


def test_split_into_three_thirds_matches_continuous(cfg, reference, tmp_path):
    result = run_segmented(cfg, str(tmp_path), [13, 13, 14])
    _assert_state_equal(reference.state, result.state)
    assert np.array_equal(reference.predictions, result.predictions)


def test_momentum_omission_flips_spindles(cfg, reference, tmp_path):
    """A restart that zeroes momentum must diverge on nearly every spindle."""
    d = tmp_path / "seg1"
    eng = CheckpointManager(str(d), cfg, mode="full")
    tr = Trainer.fresh(cfg)
    tr.run(17)
    eng.save(tr.state)

    state = eng.load_latest()
    state.v_weights = [np.zeros_like(a) for a in state.v_weights]
    state.v_biases = [np.zeros_like(a) for a in state.v_biases]
    resumed = Trainer.resume(state)
    resumed.run(23)
    flipped = int((np.abs(predict_state(resumed.state) - reference.predictions) > 1e-4).sum())
    assert flipped >= 190  # ~199/200 observed


def test_anneal_cursor_omission_flips_spindles(cfg, reference, tmp_path):
    d = tmp_path / "seg1"
    eng = CheckpointManager(str(d), cfg, mode="full")
    tr = Trainer.fresh(cfg)
    tr.run(17)
    eng.save(tr.state)
    state = eng.load_latest()
    state.step = 0  # anneal phase reset
    resumed = Trainer.resume(state)
    resumed.run(23)
    flipped = int((np.abs(predict_state(resumed.state) - reference.predictions) > 1e-4).sum())
    assert flipped >= 190  # ~200/200 observed


def test_sampler_cursor_omission_flips_spindles(cfg, reference, tmp_path):
    d = tmp_path / "seg1"
    eng = CheckpointManager(str(d), cfg, mode="full")
    tr = Trainer.fresh(cfg)
    tr.run(17)
    eng.save(tr.state)
    state = eng.load_latest()
    state.epoch = 0
    state.pos = 0  # shuffle order restarts
    resumed = Trainer.resume(state)
    resumed.run(23)
    flipped = int((np.abs(predict_state(resumed.state) - reference.predictions) > 1e-4).sum())
    assert flipped >= 150  # ~200/200 observed; keeps margin for shuffle luck


# ---------------------------------------------------------------------------
# Atomicity / crash behaviour
# ---------------------------------------------------------------------------


def test_torn_file_is_rejected(cfg, tmp_path):
    d = tmp_path / "cp"
    eng = CheckpointManager(str(d), cfg, mode="full")
    tr = Trainer.fresh(cfg)
    tr.run(3)
    eng.save(tr.state)

    path = eng.latest_path
    data = open(path, "rb").read()
    # Truncate mid-payload: header parses but checksum fails.
    torn = data[: len(data) - 100]
    open(path, "wb").write(torn)
    with pytest.raises(CheckpointError):
        eng.load_latest()


def test_checksum_rejects_single_bit_flip(cfg, tmp_path):
    d = tmp_path / "cp"
    eng = CheckpointManager(str(d), cfg, mode="full")
    tr = Trainer.fresh(cfg)
    tr.run(3)
    eng.save(tr.state)
    path = eng.latest_path
    data = bytearray(open(path, "rb").read())
    # Flip a payload bit, leave trailer checksum untouched -> mismatch.
    data[-_DIGEST_BYTES - 5] ^= 0x01
    open(path, "wb").write(bytes(data))
    with pytest.raises(CheckpointError):
        eng.load_latest()


def test_old_complete_file_survives_a_failed_new_write(cfg, tmp_path, monkeypatch):
    """If the atomic write of a new checkpoint fails, the old one stays intact."""
    d = tmp_path / "cp"
    eng = CheckpointManager(str(d), cfg, mode="full")
    tr = Trainer.fresh(cfg)
    tr.run(3)
    eng.save(tr.state)
    good_state = eng.load_latest()

    calls = {"n": 0}
    real_replace = os.replace

    def boom(src, dst):
        calls["n"] += 1
        raise OSError("simulated power cut before rename")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        eng.save(tr.state)
    monkeypatch.setattr(os, "replace", real_replace)

    # Old file still loads to the same numbers, and the failed write left no
    # orphan temp behind (it was cleaned up on the error path).
    reloaded = eng.load_latest()
    _assert_state_equal(good_state, reloaded)
    assert calls["n"] == 1
    orphans = [n for n in os.listdir(str(d)) if ".tmp-" in n]
    assert orphans == []


def test_temp_files_never_masquerade_as_checkpoints(cfg, tmp_path):
    d = tmp_path / "cp"
    eng = CheckpointManager(str(d), cfg, mode="full")
    tr = Trainer.fresh(cfg)
    tr.run(3)
    eng.save(tr.state)
    # Drop an orphan temp with plausible content; loader must ignore it.
    open(os.path.join(str(d), "latest.spin.tmp-orphan"), "wb").write(b"junk")
    assert eng.load_latest().step == 3


def test_config_mismatch_is_rejected(tmp_path):
    from spindle_resume.model import initial_state
    a = RunConfig(init_seed=7)
    b = RunConfig(init_seed=99)
    d = tmp_path / "cp"
    mgr = CheckpointManager(str(d), a, mode="full")
    mgr.save(initial_state(a))
    with pytest.raises(CheckpointError):
        CheckpointManager(str(d), b, mode="full").load_latest()


def test_incremental_chain_detects_missing_delta(cfg, tmp_path):
    d = tmp_path / "cp"
    eng = CheckpointManager(str(d), cfg, mode="incremental", base_every=8)
    tr = Trainer.fresh(cfg)
    # base + 3 deltas
    for n in (5, 5, 5, 5):
        tr.run(n)
        eng.save(tr.state)
    # Remove the middle delta: loader must refuse the broken chain.
    import json
    manifest = json.loads(open(eng._manifest_path).read())
    os.unlink(os.path.join(str(d), manifest["deltas"][1]["name"]))
    with pytest.raises((CheckpointError, FileNotFoundError)):
        eng.load_latest()


def test_incremental_replay_matches_full(cfg, reference, tmp_path):
    d = tmp_path / "inc"
    result = run_segmented(cfg, str(d), [8, 8, 8, 8, 8], mode="incremental", base_every=2)
    _assert_state_equal(reference.state, result.state)
    assert np.array_equal(reference.predictions, result.predictions)


def test_incremental_lineage_survives_a_fresh_manager(cfg, reference, tmp_path):
    """A new manager instance continues an on-disk incremental lineage exactly."""
    d = tmp_path / "inc"
    # First "process": base + deltas through step 15.
    mgr = CheckpointManager(str(d), cfg, mode="incremental", base_every=3)
    tr = Trainer.fresh(cfg)
    for _ in range(3):
        tr.run(5)
        mgr.save(tr.state)
    # Second "process": rebuild manager from disk, continue to the end.
    mgr2 = CheckpointManager(str(d), cfg, mode="incremental", base_every=3)
    tr2 = Trainer.resume(mgr2.load_latest())
    for _ in range(5):
        tr2.run(5)
        mgr2.save(tr2.state)
    final = mgr2.load_latest()
    _assert_state_equal(reference.state, final)
    assert np.array_equal(reference.predictions, predict_state(final))


def test_incremental_reordered_delta_is_rejected(cfg, tmp_path):
    """Swapping delta order in the manifest must break the chain, not replay it."""
    import json
    d = tmp_path / "inc"
    mgr = CheckpointManager(str(d), cfg, mode="incremental", base_every=99)
    tr = Trainer.fresh(cfg)
    for _ in range(3):
        tr.run(5)
        mgr.save(tr.state)
    manifest_path = mgr._manifest_path
    man = json.loads(open(manifest_path).read())
    man["deltas"] = [man["deltas"][1], man["deltas"][0]]
    open(manifest_path, "w").write(json.dumps(man))
    with pytest.raises(CheckpointError):
        mgr.load_latest()


def test_encode_decode_roundtrip(cfg):
    from spindle_resume.model import initial_state
    st = initial_state(cfg)
    data = encode_full(st)
    decoded = decode_full(data, cfg)
    _assert_state_equal(st, decoded.state)
