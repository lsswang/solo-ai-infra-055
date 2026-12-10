"""Tests: spinner dispatch console (换锭派工台) decision matrix and archive."""

from __future__ import annotations

import pytest

from spindle_resume.dispatch import (
    Assignment,
    Decision,
    DispatchConsole,
    Proposal,
    Reason,
    proposal_from_predictions,
)


def _proposal(peak, *, machine="M1", workshop="W1", version="v3", threshold=0.7,
              hold="none", consistency="C1"):
    """Build a proposal whose max probability equals ``peak``."""
    rest = [peak * 0.5] * 9
    return Proposal(
        consistency_id=consistency,
        machine_id=machine,
        workshop_id=workshop,
        version=version,
        probabilities=(peak, *rest),
        threshold=threshold,
        hold_action=hold,
    )


def test_probability_jump_switches_observation_to_replacement():
    console = DispatchConsole(inventory={"W1": 4})
    res = console.dispatch(_proposal(0.85))
    assert res.dispatched is True
    assert res.order.decision is Decision.DISPATCH_REPLACEMENT
    assert Reason.PROBABILITY_JUMP in res.order.reasons
    assert console.assignment("M1") is Assignment.REPLACEMENT
    assert console.inventory("W1") == 3  # one spindle consumed


def test_threshold_is_inclusive():
    console = DispatchConsole(inventory={"W1": 2})
    res = console.dispatch(_proposal(0.70))  # exactly at threshold
    assert res.dispatched is True
    assert res.order.decision is Decision.DISPATCH_REPLACEMENT


def test_no_jump_stays_observing_and_shelved():
    console = DispatchConsole(inventory={"W1": 4})
    res = console.dispatch(_proposal(0.30))
    assert res.dispatched is False
    assert res.order.decision is Decision.SHELVE
    assert Reason.NO_RISK_HOLD in res.order.reasons
    assert console.assignment("M1") is Assignment.OBSERVATION
    assert console.inventory("W1") == 4  # untouched


def test_stop_lock_blocks_dispatch_even_on_jump():
    console = DispatchConsole(inventory={"W1": 4}, stop_locks={"M1": "LOCK-77"})
    res = console.dispatch(_proposal(0.95))
    assert res.dispatched is False
    assert res.order.decision is Decision.SHELVE
    assert Reason.MACHINE_STOP_LOCK in res.order.reasons
    assert console.inventory("W1") == 4  # not consumed
    assert console.assignment("M1") is Assignment.OBSERVATION


def test_no_spare_spindle_blocks_dispatch_on_jump():
    console = DispatchConsole(inventory={"W1": 0})
    res = console.dispatch(_proposal(0.95))
    assert res.dispatched is False
    assert Reason.NO_SPARE_SPINDLE in res.order.reasons
    assert console.assignment("M1") is Assignment.OBSERVATION


def test_hold_action_hangs_lock_when_no_risk():
    console = DispatchConsole(inventory={"W1": 3})
    res = console.dispatch(_proposal(0.10, hold="lock"))
    assert res.order.decision is Decision.SHELVE
    assert Reason.MACHINE_STOP_LOCK in res.order.reasons
    assert console.stop_lock("M1") is not None
    # A later genuine jump is now blocked by the self-hung lock.
    later = console.dispatch(_proposal(0.99))
    assert later.dispatched is False
    assert Reason.MACHINE_STOP_LOCK in later.order.reasons


def test_hold_action_clears_inventory_when_no_risk():
    console = DispatchConsole(inventory={"W1": 3})
    res = console.dispatch(_proposal(0.10, hold="clear_inventory"))
    assert Reason.NO_SPARE_SPINDLE in res.order.reasons
    assert console.inventory("W1") == 0
    # A later jump now finds no spares and is shelved.
    later = console.dispatch(_proposal(0.99))
    assert later.dispatched is False
    assert Reason.NO_SPARE_SPINDLE in later.order.reasons


def test_unsynchronised_old_version_never_acts():
    console = DispatchConsole(inventory={"W1": 4})
    first = console.dispatch(_proposal(0.20, version="v5"))
    assert first.order.decision is Decision.SHELVE
    # A stale proposal claiming a jump must not flip the machine.
    stale = console.dispatch(_proposal(0.99, version="v4"))
    assert stale.dispatched is False
    assert Reason.UNSYNCHRONISED_OLD_VERSION in stale.order.reasons
    assert console.assignment("M1") is Assignment.OBSERVATION
    assert console.inventory("W1") == 4
    # Version advanced -> the jump now proceeds.
    fresh = console.dispatch(_proposal(0.99, version="v6"))
    assert fresh.dispatched is True


def test_neighbour_workshop_unaffected_by_shelved_one():
    console = DispatchConsole(
        inventory={"W1": 0, "W2": 5},
        stop_locks={"M1": "LOCK-1"},
    )
    # W1 is locked and out of spares -> shelved.
    a = console.dispatch(_proposal(0.95, machine="M1", workshop="W1"))
    assert a.dispatched is False
    # W2 (unlocked, spares rich) takes its own order normally.
    b = console.dispatch(_proposal(0.95, machine="M2", workshop="W2"))
    assert b.dispatched is True
    assert console.inventory("W2") == 4
    assert console.inventory("W1") == 0


def test_batch_dispatch_isolates_workshops():
    console = DispatchConsole(inventory={"W1": 1, "W2": 2}, stop_locks={"M1": "L"})
    batch = [
        _proposal(0.9, machine="M1", workshop="W1"),
        _proposal(0.9, machine="M2", workshop="W2"),
        _proposal(0.9, machine="M3", workshop="W2"),
    ]
    results = console.dispatch_batch(batch)
    assert [r.dispatched for r in results] == [False, True, True]
    assert console.inventory("W2") == 0


def test_archived_order_is_immutable_verbatim():
    console = DispatchConsole(inventory={"W1": 4})
    res = console.dispatch(_proposal(0.85))
    order_id = res.order.order_id
    archived = console.query(order_id)
    assert archived.probabilities == res.order.probabilities
    assert archived.peak_probability == res.order.peak_probability
    assert archived.comment == res.order.comment
    assert archived.decision is res.order.decision
    # Re-dispatching with a different probability does not mutate the old order.
    console.dispatch(_proposal(0.01))
    archived_again = console.query(order_id)
    assert archived_again.probabilities == archived.probabilities
    assert archived_again.comment == archived.comment


def test_query_unknown_order_raises():
    console = DispatchConsole()
    with pytest.raises(KeyError):
        console.query("WO-999999")


def test_invalid_probability_rejected():
    console = DispatchConsole(inventory={"W1": 4})
    bad = Proposal("C1", "M1", "W1", "v1", (float("nan"), 0.1), 0.7)
    res = console.dispatch(bad)
    assert res.dispatched is False
    assert Reason.INVALID_PROPOSAL in res.order.reasons


def test_proposal_from_predictions_roundtrip():
    preds = [0.1, 0.85, 0.2]
    p = proposal_from_predictions(
        preds, consistency_id="C1", machine_id="M1", workshop_id="W1",
        version="v3", threshold=0.7,
    )
    assert p.probabilities == (0.1, 0.85, 0.2)
    assert p.peak == 0.85
