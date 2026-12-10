"""Spinner dispatch console (换锭派工台).

Consumes the per-spindle breakage probabilities produced by the resume engine
and turns them into assignment decisions, while consulting the spare-spindle
inventory and the machine stop-lock tickets.  Signed work orders are sealed and
immutable: reloading an old order by its number returns the original
probability and comment *exactly*, never a recomputed value.

Decision model
--------------
For a proposal about one fine-spinning machine (``consistency_id``):

1. **Unsynchronised old version** -- if the proposal's version is older than the
   version already registered for that machine, the proposal is stale and is
   shelved without touching assignment, inventory, or lock state.  This is the
   "未同步旧版" guard: an out-of-date model snapshot can never flip a machine.
2. **Probability jump over threshold** (``max(prob) >= threshold``) --
   * if the machine carries a stop-lock ticket -> shelved (``machine_stop_lock``);
   * else if its workshop has no spare spindle -> shelved (``no_spare_spindle``);
   * else -> assignment switches from *observation* (巡检观察) to *replacement*
     (派工换锭), one spindle is consumed, and the order is signed.
3. **No jump (probability did not cross the threshold)** -- the machine keeps
   observing; the console may hang a stop-lock and/or clear the spare-spindle
   storage slot for that workshop (``hold_action``), and the order is shelved as
   ``no_risk_hold``.

Every request is evaluated against its own workshop's state, so an order shelved
in one workshop cannot block a neighbouring workshop that is unlocked and has
spare spindles from taking its own orders.
"""

from __future__ import annotations

from dataclasses import dataclass
import enum
import hashlib
import json
import math
from typing import Dict, List, Mapping, Optional, Sequence, Tuple


class Decision(str, enum.Enum):
    """Outcome recorded on a signed work order."""

    DISPATCH_REPLACEMENT = "dispatch_replacement"  # 派工换锭
    OBSERVE = "observe"                            # 巡检观察
    SHELVE = "shelve"                              # 暂搁


class Reason(str, enum.Enum):
    PROBABILITY_JUMP = "probability_jump"
    NO_RISK_HOLD = "no_risk_hold"
    MACHINE_STOP_LOCK = "machine_stop_lock"
    NO_SPARE_SPINDLE = "no_spare_spindle"
    UNSYNCHRONISED_OLD_VERSION = "unsynchronised_old_version"
    INVALID_PROPOSAL = "invalid_proposal"


class Assignment(str, enum.Enum):
    OBSERVATION = "observation"      # 巡检观察
    REPLACEMENT = "replacement"      # 派工换锭


@dataclass(frozen=True)
class Proposal:
    """A batch of per-spindle breakage probabilities from one model version."""

    consistency_id: str          # the fine-spinning machine group under test
    machine_id: str              # the physical frame carrying a stop-lock
    workshop_id: str             # the spinning workshop owning the frames
    version: str                 # model/proposal version tag
    probabilities: Tuple[float, ...]
    threshold: float
    hold_action: str = "none"    # "none" | "lock" | "clear_inventory"

    def __post_init__(self) -> None:
        object.__setattr__(self, "probabilities", tuple(float(p) for p in self.probabilities))
        if self.hold_action not in ("none", "lock", "clear_inventory"):
            raise ValueError(f"unknown hold_action {self.hold_action!r}")

    @property
    def peak(self) -> float:
        return max(self.probabilities) if self.probabilities else float("nan")

    def _fingerprint(self) -> str:
        payload = [
            self.consistency_id,
            self.machine_id,
            self.workshop_id,
            self.version,
            list(self.probabilities),
            self.threshold,
        ]
        return hashlib.blake2b(
            json.dumps(payload, separators=(",", ":")).encode(), digest_size=16
        ).hexdigest()


@dataclass(frozen=True)
class SignedWorkOrder:
    """Immutable record of a dispatch decision.

    Sealed at decision time; the stored ``probabilities`` and ``comment`` are
    frozen snapshots and are returned verbatim by :meth:`DispatchConsole.query`.
    """

    order_id: str
    consistency_id: str
    machine_id: str
    workshop_id: str
    version: str
    probabilities: Tuple[float, ...]
    peak_probability: float
    threshold: float
    decision: Decision
    reasons: Tuple[Reason, ...]
    comment: str
    assignment_after: Assignment
    seal: str

    def as_dict(self) -> Dict[str, object]:
        return {
            "order_id": self.order_id,
            "consistency_id": self.consistency_id,
            "machine_id": self.machine_id,
            "workshop_id": self.workshop_id,
            "version": self.version,
            "probabilities": list(self.probabilities),
            "peak_probability": self.peak_probability,
            "threshold": self.threshold,
            "decision": self.decision.value,
            "reasons": [r.value for r in self.reasons],
            "comment": self.comment,
            "assignment_after": self.assignment_after.value,
            "seal": self.seal,
        }


@dataclass
class _MachineState:
    version: Optional[str] = None
    assignment: Assignment = Assignment.OBSERVATION
    lock_ticket: Optional[str] = None


@dataclass
class DispatchResult:
    order: SignedWorkOrder
    dispatched: bool
    machine_id: str
    workshop_id: str


def _seal(fields: Mapping[str, object]) -> str:
    canonical = json.dumps(fields, sort_keys=True, separators=(",", ":"))
    return hashlib.blake2b(canonical.encode(), digest_size=16).hexdigest()


class DispatchConsole:
    """Stateful dispatch console with spare-spindle inventory and stop locks."""

    def __init__(
        self,
        inventory: Optional[Mapping[str, int]] = None,
        stop_locks: Optional[Mapping[str, str]] = None,
    ):
        self._inventory: Dict[str, int] = {k: int(v) for k, v in (inventory or {}).items()}
        self._machines: Dict[str, _MachineState] = {}
        for machine_id, ticket in (stop_locks or {}).items():
            self._machine(machine_id).lock_ticket = ticket
        self._orders: Dict[str, SignedWorkOrder] = {}
        self._order_seq = 0

    # -- introspection --------------------------------------------------
    def inventory(self, workshop_id: str) -> int:
        return self._inventory.get(workshop_id, 0)

    def assignment(self, machine_id: str) -> Assignment:
        return self._machine(machine_id).assignment

    def stop_lock(self, machine_id: str) -> Optional[str]:
        return self._machine(machine_id).lock_ticket

    def registered_version(self, machine_id: str) -> Optional[str]:
        return self._machine(machine_id).version

    # -- external control ----------------------------------------------
    def set_stop_lock(self, machine_id: str, ticket: Optional[str]) -> None:
        self._machine(machine_id).lock_ticket = ticket

    def clear_inventory(self, workshop_id: str) -> int:
        prior = self._inventory.get(workshop_id, 0)
        self._inventory[workshop_id] = 0
        return prior

    def stock(self, workshop_id: str, amount: int) -> None:
        self._inventory[workshop_id] = max(0, int(amount))

    # -- core -----------------------------------------------------------
    def dispatch(self, proposal: Proposal) -> DispatchResult:
        if not self._valid(proposal):
            return self._shelve(
                proposal, (Reason.INVALID_PROPOSAL,), "proposal rejected: invalid probabilities"
            )

        machine = self._machine(proposal.machine_id)

        # 1. Unsynchronised old version: never act, never touch state.
        if (
            machine.version is not None
            and _version_rank(proposal.version) < _version_rank(machine.version)
        ):
            return self._shelve(
                proposal,
                (Reason.UNSYNCHRONISED_OLD_VERSION,),
                f"stale version {proposal.version} < registered {machine.version}; not actioned",
            )

        crossed = proposal.peak >= proposal.threshold

        if crossed:
            # 2a. Stop lock blocks dispatch.
            if machine.lock_ticket is not None:
                return self._shelve(
                    proposal,
                    (Reason.PROBABILITY_JUMP, Reason.MACHINE_STOP_LOCK),
                    f"prob jump {proposal.peak:.6f} but machine locked ({machine.lock_ticket})",
                )
            # 2b. No spare spindle in the workshop blocks dispatch.
            if self._inventory.get(proposal.workshop_id, 0) <= 0:
                return self._shelve(
                    proposal,
                    (Reason.PROBABILITY_JUMP, Reason.NO_SPARE_SPINDLE),
                    f"prob jump {proposal.peak:.6f} but no spare spindle in {proposal.workshop_id}",
                )
            # 2c. Dispatch replacement: observation -> replacement, consume stock.
            machine.version = proposal.version
            machine.assignment = Assignment.REPLACEMENT
            self._inventory[proposal.workshop_id] = self._inventory.get(proposal.workshop_id, 0) - 1
            order = self._sign(
                proposal,
                Decision.DISPATCH_REPLACEMENT,
                (Reason.PROBABILITY_JUMP,),
                f"prob jump to {proposal.peak:.6f} >= {proposal.threshold:.6f}; "
                f"observation -> replacement, spindle consumed",
                Assignment.REPLACEMENT,
            )
            return self._result(proposal, order)

        # 3. No jump: keep observing; optionally apply a hold action; shelve.
        machine.version = proposal.version
        machine.assignment = Assignment.OBSERVATION
        reasons = [Reason.NO_RISK_HOLD]
        notes = [f"peak {proposal.peak:.6f} < {proposal.threshold:.6f}; hold"]
        if proposal.hold_action == "lock":
            machine.lock_ticket = machine.lock_ticket or f"HOLD-{proposal.machine_id}"
            reasons.append(Reason.MACHINE_STOP_LOCK)
            notes.append("stop-lock hung")
        elif proposal.hold_action == "clear_inventory":
            self.clear_inventory(proposal.workshop_id)
            reasons.append(Reason.NO_SPARE_SPINDLE)
            notes.append("spare-spindle slot cleared")
        order = self._sign(
            proposal,
            Decision.SHELVE,
            tuple(reasons),
            "; ".join(notes),
            Assignment.OBSERVATION,
        )
        return self._result(proposal, order)

    def dispatch_batch(self, proposals: Sequence[Proposal]) -> List[DispatchResult]:
        """Process a batch; each proposal sees only its own workshop's state.

        A shelved order in one workshop therefore cannot suppress a neighbouring
        workshop that is unlocked with spare spindles.
        """
        return [self.dispatch(p) for p in proposals]

    # -- order archive --------------------------------------------------
    def query(self, order_id: str) -> SignedWorkOrder:
        """Return the sealed order by number; values are exactly as signed."""
        try:
            return self._orders[order_id]
        except KeyError:
            raise KeyError(f"unknown work order {order_id!r}") from None

    def order_ids(self) -> List[str]:
        return list(self._orders.keys())

    # -- helpers --------------------------------------------------------
    def _machine(self, machine_id: str) -> _MachineState:
        if machine_id not in self._machines:
            self._machines[machine_id] = _MachineState()
        return self._machines[machine_id]

    def _valid(self, proposal: Proposal) -> bool:
        if not proposal.probabilities:
            return False
        return all(
            (math.isfinite(p) and 0.0 <= p <= 1.0) for p in proposal.probabilities
        )

    def _shelve(
        self, proposal: Proposal, reasons: Tuple[Reason, ...], comment: str
    ) -> DispatchResult:
        machine = self._machine(proposal.machine_id)
        order = self._sign(
            proposal, Decision.SHELVE, reasons, comment, machine.assignment
        )
        return DispatchResult(order, dispatched=False, machine_id=proposal.machine_id,
                               workshop_id=proposal.workshop_id)

    def _sign(
        self,
        proposal: Proposal,
        decision: Decision,
        reasons: Tuple[Reason, ...],
        comment: str,
        assignment_after: Assignment,
    ) -> SignedWorkOrder:
        self._order_seq += 1
        order_id = f"WO-{self._order_seq:06d}"
        fields = {
            "order_id": order_id,
            "consistency_id": proposal.consistency_id,
            "machine_id": proposal.machine_id,
            "workshop_id": proposal.workshop_id,
            "version": proposal.version,
            "probabilities": list(proposal.probabilities),
            "peak_probability": proposal.peak,
            "threshold": proposal.threshold,
            "decision": decision.value,
            "reasons": [r.value for r in reasons],
            "comment": comment,
            "assignment_after": assignment_after.value,
            "proposal_fingerprint": proposal._fingerprint(),
        }
        seal = _seal(fields)
        order = SignedWorkOrder(
            order_id=order_id,
            consistency_id=proposal.consistency_id,
            machine_id=proposal.machine_id,
            workshop_id=proposal.workshop_id,
            version=proposal.version,
            probabilities=proposal.probabilities,
            peak_probability=proposal.peak,
            threshold=proposal.threshold,
            decision=decision,
            reasons=reasons,
            comment=comment,
            assignment_after=assignment_after,
            seal=seal,
        )
        self._orders[order_id] = order
        return order

    def _result(self, proposal: Proposal, order: SignedWorkOrder) -> DispatchResult:
        return DispatchResult(
            order,
            dispatched=(order.decision is Decision.DISPATCH_REPLACEMENT),
            machine_id=proposal.machine_id,
            workshop_id=proposal.workshop_id,
        )


def _version_rank(version: str) -> Tuple[int, ...]:
    """Total ordering on version tags.

    Tags like ``v3``/``v10`` compare numerically (so ``v10 > v9``); anything
    non-numeric falls back to a stable lexical rank prefixed by ``-1`` so it
    never collides with the numeric branch.
    """
    stripped = version.strip()
    core = stripped[1:] if stripped[:1] in ("v", "V") else stripped
    if core.isdigit():
        return (int(core),)
    return (-1, 0) + tuple(ord(c) for c in stripped)


def proposal_from_predictions(
    predictions: Sequence[float],
    *,
    consistency_id: str,
    machine_id: str,
    workshop_id: str,
    version: str,
    threshold: float,
    hold_action: str = "none",
) -> Proposal:
    """Build a :class:`Proposal` from the resume engine's per-spindle output."""
    return Proposal(
        consistency_id=consistency_id,
        machine_id=machine_id,
        workshop_id=workshop_id,
        version=version,
        probabilities=tuple(float(p) for p in predictions),
        threshold=float(threshold),
        hold_action=hold_action,
    )
