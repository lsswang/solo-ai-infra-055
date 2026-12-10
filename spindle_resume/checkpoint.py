"""Checkpoint engine: atomic full snapshots and a base+delta alternative.

Two on-disk strategies are provided so the stamina/disk trade-off can be
*measured* rather than assumed:

* ``full``        -- rewrite the entire compact binary snapshot every checkpoint,
  replacing the previous file with one atomic ``os.replace``.  Recovery is a
  straight decode: safest and simplest.
* ``incremental`` -- write one baseline snapshot, then per-checkpoint XOR deltas
  against the previous snapshot, plus a cursor log (a manifest listing every
  delta's cursor, its parent checksum, and its own checksum).  This amortises
  a single write only when state deltas are sparse; the per-save cost is
  reported by :mod:`spindle_resume.benchmark` so the trade-off is explicit.

Both formats are self-validating (BLAKE2b over the body) and are written via
write-temp -> fsync(file) -> ``os.replace`` -> fsync(dir).  A power cut leaves
either the previous complete file or the new complete one; never a torn half
file.  Orphaned temp files are ignored by readers and removable on demand.

Chain integrity (incremental): each delta header records the checksum of its
parent snapshot; the loader walks base -> delta_1 -> ... verifying that each
``prev`` checksum equals the current chain head, so a missing/misordered/torn
delta is detected rather than silently replayed.  A torn write is additionally
caught by the per-file checksum before it is ever chained.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import struct
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .config import RunConfig
from .model import DTYPE, TrainState, config_digest

import numpy as np

# ---------------------------------------------------------------------------
# Binary format constants
# ---------------------------------------------------------------------------

_MAGIC_FULL = b"SPN0"
_MAGIC_DELTA = b"SPN1"
_VERSION = 1
_DIGEST_BYTES = 16
_ZERO_DIGEST = b"\x00" * _DIGEST_BYTES

# magic(4) version(H) kind(H) config_digest(16)
# step(I) epoch(I) pos(I) n_layers(I) payload_len(Q) parent_checksum(16)
_HEADER = struct.Struct("<4sHH16sIII I Q 16s")
_DESC = struct.Struct("<III")  # fan_in, fan_out, bias_len


def _digest(data: bytes) -> bytes:
    return hashlib.blake2b(data, digest_size=_DIGEST_BYTES).digest()


class CheckpointError(RuntimeError):
    """Raised when a checkpoint is corrupt, incompatible, or torn."""


# ---------------------------------------------------------------------------
# Atomic, durable writes
# ---------------------------------------------------------------------------

_TMP_SEQ = itertools.count()


def atomic_write_bytes(path: str, data: bytes) -> None:
    """Write ``data`` to ``path`` atomically and durably.

    A crash at any point leaves ``path`` as the previous complete file or the
    new complete file; the uniquely named temp file is cleaned up on error and
    ignored by readers otherwise.
    """
    directory = os.path.dirname(os.path.abspath(path))
    tmp = f"{path}.tmp-{os.getpid()}-{next(_TMP_SEQ)}"
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    _fsync_dir(directory)


def _fsync_dir(directory: str) -> None:
    try:
        fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def cleanup_stale_temps(directory: str) -> int:
    """Remove orphaned ``*.tmp-*`` files left by cancelled writes."""
    removed = 0
    if not os.path.isdir(directory):
        return 0
    for name in os.listdir(directory):
        if ".tmp-" in name:
            try:
                os.unlink(os.path.join(directory, name))
                removed += 1
            except OSError:
                pass
    return removed


# ---------------------------------------------------------------------------
# Array <-> payload
# ---------------------------------------------------------------------------


def _array_order(state: TrainState) -> List[np.ndarray]:
    """Fixed order: W*, b*, vW*, vB* (one per layer each)."""
    return (
        list(state.weights)
        + list(state.biases)
        + list(state.v_weights)
        + list(state.v_biases)
    )


def payload_from_state(state: TrainState) -> bytes:
    return b"".join(
        np.ascontiguousarray(arr, dtype=DTYPE).tobytes(order="C")
        for arr in _array_order(state)
    )


def payload_bytes(cfg: RunConfig) -> int:
    total = 0
    for i in range(cfg.n_layers):
        fan_in, fan_out = cfg.sizes[i], cfg.sizes[i + 1]
        total += 2 * fan_in * fan_out + 2 * fan_out
    return total * np.dtype(DTYPE).itemsize


def _arrays_from_payload(
    payload: bytes, cfg: RunConfig
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    n = cfg.n_layers
    itemsize = np.dtype(DTYPE).itemsize
    ordered: List[np.ndarray] = []
    offset = 0
    for group in range(4):
        for i in range(n):
            fan_in, fan_out = cfg.sizes[i], cfg.sizes[i + 1]
            count = fan_in * fan_out if group in (0, 2) else fan_out
            nbytes = count * itemsize
            if offset + nbytes > len(payload):
                raise CheckpointError("payload truncated")
            arr = np.frombuffer(payload, dtype=DTYPE, count=count, offset=offset).copy()
            ordered.append(arr.reshape((fan_in, fan_out) if group in (0, 2) else (fan_out,)))
            offset += nbytes
    if offset != len(payload):
        raise CheckpointError(
            f"payload length mismatch: consumed {offset}, expected {len(payload)}"
        )
    return ordered[0:n], ordered[n : 2 * n], ordered[2 * n : 3 * n], ordered[3 * n : 4 * n]


# ---------------------------------------------------------------------------


@dataclass
class DecodedSnapshot:
    state: TrainState
    checksum: bytes
    payload: bytes


def _descriptors(cfg: RunConfig) -> bytes:
    return b"".join(
        _DESC.pack(cfg.sizes[i], cfg.sizes[i + 1], cfg.sizes[i + 1])
        for i in range(cfg.n_layers)
    )


def _parse_common(body: bytes, cfg: RunConfig):
    """Parse and validate a header+descriptors; return (fields, payload)."""
    (
        magic,
        version,
        kind,
        digest,
        step,
        epoch,
        pos,
        n_layers,
        payload_len,
        parent_checksum,
    ) = _HEADER.unpack(body[: _HEADER.size])
    if version != _VERSION:
        raise CheckpointError(f"unsupported version {version}")
    if digest != config_digest(cfg):
        raise CheckpointError("checkpoint written for a different RunConfig")
    if n_layers != cfg.n_layers:
        raise CheckpointError("layer-count mismatch")
    if payload_len != payload_bytes(cfg):
        raise CheckpointError(
            f"payload length {payload_len} != expected {payload_bytes(cfg)}"
        )
    off = _HEADER.size
    for i in range(n_layers):
        fi, fo, bl = _DESC.unpack(body[off : off + _DESC.size])
        if (fi, fo, bl) != (cfg.sizes[i], cfg.sizes[i + 1], cfg.sizes[i + 1]):
            raise CheckpointError("descriptor does not match config")
        off += _DESC.size
    payload = body[off:]
    if len(payload) != payload_len:
        raise CheckpointError("embedded payload length mismatch")
    return (magic, kind, step, epoch, pos, parent_checksum), payload


def _split_checksum(data: bytes) -> Tuple[bytes, bytes]:
    if len(data) < _HEADER.size + _DIGEST_BYTES:
        raise CheckpointError("file too short")
    body, checksum = data[:-_DIGEST_BYTES], data[-_DIGEST_BYTES:]
    if _digest(body) != checksum:
        raise CheckpointError("checksum mismatch (corrupt or torn file)")
    return body, checksum


def _xor_payload(a: bytes, b: bytes) -> bytes:
    """Bit-exact XOR of two equal-length payloads, vectorised through numpy.

    Opaque float bit patterns have no useful structure for a value-space
    compressor, so XOR is the lossless delta; doing it in numpy (rather than a
    python byte loop) keeps replay fast enough for the 1.2 s budget.
    """
    if len(a) != len(b):
        raise CheckpointError("XOR operands differ in length")
    ua = np.frombuffer(a, dtype=np.uint8)
    ub = np.frombuffer(b, dtype=np.uint8)
    return np.bitwise_xor(ua, ub).tobytes()


def encode_full(state: TrainState) -> bytes:
    cfg = state.config
    payload = payload_from_state(state)
    body = (
        _HEADER.pack(
            _MAGIC_FULL,
            _VERSION,
            0,
            config_digest(cfg),
            state.step,
            state.epoch,
            state.pos,
            cfg.n_layers,
            len(payload),
            _ZERO_DIGEST,
        )
        + _descriptors(cfg)
        + payload
    )
    return body + _digest(body)


def decode_full(data: bytes, cfg: RunConfig) -> DecodedSnapshot:
    body, checksum = _split_checksum(data)
    fields, payload = _parse_common(body, cfg)
    magic, kind, step, epoch, pos, _ = fields
    if magic != _MAGIC_FULL or kind != 0:
        raise CheckpointError("not a full snapshot")
    weights, biases, v_weights, v_biases = _arrays_from_payload(payload, cfg)
    state = TrainState(cfg, weights, biases, v_weights, v_biases, step, epoch, pos)
    return DecodedSnapshot(state, checksum, payload)


def encode_delta(
    state: TrainState, parent_payload: bytes, parent_checksum: bytes
) -> bytes:
    cfg = state.config
    cur = payload_from_state(state)
    if len(cur) != len(parent_payload):
        raise CheckpointError("delta parent payload size mismatch")
    xorb = _xor_payload(cur, parent_payload)
    body = (
        _HEADER.pack(
            _MAGIC_DELTA,
            _VERSION,
            1,
            config_digest(cfg),
            state.step,
            state.epoch,
            state.pos,
            cfg.n_layers,
            len(xorb),
            parent_checksum,
        )
        + _descriptors(cfg)
        + xorb
    )
    return body + _digest(body)


def decode_delta(
    data: bytes, cfg: RunConfig
) -> Tuple[int, int, int, bytes, bytes, bytes]:
    """Return ``(step, epoch, pos, checksum, parent_checksum, xor_payload)``."""
    body, checksum = _split_checksum(data)
    fields, payload = _parse_common(body, cfg)
    magic, kind, step, epoch, pos, parent = fields
    if magic != _MAGIC_DELTA or kind != 1:
        raise CheckpointError("not a delta record")
    return step, epoch, pos, checksum, parent, payload


# ---------------------------------------------------------------------------


@dataclass
class SaveStats:
    mode: str
    files_written: int
    bytes_written: int
    seconds: float


@dataclass
class LoadStats:
    mode: str
    files_read: int
    bytes_read: int
    seconds: float
    deltas_replayed: int = 0


# ---------------------------------------------------------------------------
# Manager
# ---------------------------------------------------------------------------


@dataclass
class CheckpointManager:
    """Persists a :class:`TrainState` under ``directory``.

    ``mode`` selects ``"full"`` (default) or ``"incremental"``.  In incremental
    mode a fresh baseline is written every ``base_every`` deltas to bound the
    replay depth required on recovery.
    """

    directory: str
    config: RunConfig
    mode: str = "full"
    base_every: int = 4

    def __post_init__(self) -> None:
        os.makedirs(self.directory, exist_ok=True)
        if self.mode not in ("full", "incremental"):
            raise ValueError(f"unknown checkpoint mode {self.mode!r}")
        if self.base_every < 1:
            raise ValueError("base_every must be >= 1")
        self._parent_payload: Optional[bytes] = None
        self._parent_checksum: Optional[bytes] = None
        self._gen = 0
        self._seq = 0
        self._base_checksum = _ZERO_DIGEST
        self._deltas: List[Dict[str, object]] = []

    # -- paths --
    @property
    def latest_path(self) -> str:
        return os.path.join(self.directory, "latest.spin")

    def _base_path(self, gen: int) -> str:
        return os.path.join(self.directory, f"base_g{gen:03d}.spin")

    def _delta_path(self, gen: int, seq: int) -> str:
        return os.path.join(self.directory, f"delta_g{gen:03d}_{seq:04d}.spin")

    @property
    def _manifest_path(self) -> str:
        return os.path.join(self.directory, "manifest.json")

    # -- save --
    def save(self, state: TrainState) -> SaveStats:
        if state.config != self.config:
            raise CheckpointError("state config does not match manager config")
        if self.mode == "full":
            return self._save_full(state)
        return self._save_incremental(state)

    def _save_full(self, state: TrainState) -> SaveStats:
        data = encode_full(state)
        t0 = time.perf_counter()
        atomic_write_bytes(self.latest_path, data)
        dt = time.perf_counter() - t0
        self._parent_payload = payload_from_state(state)
        self._parent_checksum = _digest(data[:- _DIGEST_BYTES])
        return SaveStats("full", 1, len(data), dt)

    def _save_incremental(self, state: TrainState) -> SaveStats:
        t0 = time.perf_counter()
        files = 0
        nbytes = 0
        need_base = (
            self._parent_payload is None
            or self._parent_checksum is None
            or self._seq >= self.base_every
        )
        if need_base:
            self._gen += 1
            self._seq = 0
            self._deltas = []
            data = encode_full(state)
            atomic_write_bytes(self._base_path(self._gen), data)
            files += 1
            nbytes += len(data)
            self._parent_payload = payload_from_state(state)
            self._parent_checksum = _digest(data[:- _DIGEST_BYTES])
            self._base_checksum = self._parent_checksum
        else:
            assert self._parent_payload is not None and self._parent_checksum is not None
            data = encode_delta(state, self._parent_payload, self._parent_checksum)
            self._seq += 1
            path = self._delta_path(self._gen, self._seq)
            atomic_write_bytes(path, data)
            files += 1
            nbytes += len(data)
            new_checksum = _digest(data[:- _DIGEST_BYTES])
            self._deltas.append(
                {
                    "name": os.path.basename(path),
                    "prev": self._parent_checksum.hex(),
                    "checksum": new_checksum.hex(),
                    "step": state.step,
                    "epoch": state.epoch,
                    "pos": state.pos,
                }
            )
            self._parent_payload = payload_from_state(state)
            self._parent_checksum = new_checksum
        self._write_manifest(state)
        files += 1
        nbytes += os.path.getsize(self._manifest_path)
        return SaveStats("incremental", files, nbytes, time.perf_counter() - t0)

    def _write_manifest(self, state: TrainState) -> None:
        manifest = {
            "version": _VERSION,
            "gen": self._gen,
            "base": os.path.basename(self._base_path(self._gen)),
            "base_checksum": self._base_checksum.hex(),
            "cursor": {"step": state.step, "epoch": state.epoch, "pos": state.pos},
            "deltas": self._deltas,
        }
        atomic_write_bytes(
            self._manifest_path,
            json.dumps(manifest, separators=(",", ":")).encode("utf-8"),
        )

    # -- load --
    def load_latest(self) -> TrainState:
        return self.load_latest_with_stats()[0]

    def load_latest_with_stats(self) -> Tuple[TrainState, LoadStats]:
        if self.mode == "full":
            t0 = time.perf_counter()
            data = self._read(self.latest_path)
            decoded = decode_full(data, self.config)
            self._parent_payload = decoded.payload
            self._parent_checksum = decoded.checksum
            self._seq = 0
            return decoded.state, LoadStats(
                "full", 1, len(data), time.perf_counter() - t0
            )
        return self._load_incremental_with_stats()

    def _read(self, path: str) -> bytes:
        with open(path, "rb") as fh:
            return fh.read()

    def _load_incremental_with_stats(self) -> Tuple[TrainState, LoadStats]:
        t0 = time.perf_counter()
        files = 0
        nbytes = 0
        if not os.path.exists(self._manifest_path):
            raise CheckpointError("no checkpoint manifest found")
        raw = self._read(self._manifest_path)
        files += 1
        nbytes += len(raw)
        manifest = json.loads(raw.decode("utf-8"))
        if manifest.get("version") != _VERSION:
            raise CheckpointError("unsupported manifest version")

        gen = int(manifest["gen"])
        base_path = os.path.join(self.directory, manifest["base"])
        base_data = self._read(base_path)
        files += 1
        nbytes += len(base_data)
        base = decode_full(base_data, self.config)
        if base.checksum.hex() != manifest["base_checksum"]:
            raise CheckpointError("base checksum disagrees with manifest")

        head = base.checksum
        payload = base.payload
        step, epoch, pos = base.state.step, base.state.epoch, base.state.pos
        replayed = 0
        for entry in manifest.get("deltas", []):
            path = os.path.join(self.directory, entry["name"])
            ddata = self._read(path)
            files += 1
            nbytes += len(ddata)
            d_step, d_epoch, d_pos, d_checksum, parent, xor_payload = decode_delta(
                ddata, self.config
            )
            if parent != head:
                raise CheckpointError(
                    f"delta chain broken at {entry['name']}: parent != chain head"
                )
            if (d_step, d_epoch, d_pos) != (entry["step"], entry["epoch"], entry["pos"]):
                raise CheckpointError("delta cursor disagrees with manifest")
            payload = _xor_payload(payload, xor_payload)
            head = d_checksum
            step, epoch, pos = d_step, d_epoch, d_pos
            replayed += 1
        if replayed and head.hex() != manifest["deltas"][-1]["checksum"]:
            raise CheckpointError("chain head disagrees with manifest")

        weights, biases, v_weights, v_biases = _arrays_from_payload(payload, self.config)
        state = TrainState(
            self.config, weights, biases, v_weights, v_biases, step, epoch, pos
        )

        # Re-arm the chain head so a resumed save continues the same lineage.
        self._gen = gen
        self._seq = replayed
        self._deltas = list(manifest.get("deltas", []))
        self._base_checksum = base.checksum
        self._parent_payload = payload
        self._parent_checksum = head
        return state, LoadStats(
            "incremental", files, nbytes, time.perf_counter() - t0, replayed
        )
