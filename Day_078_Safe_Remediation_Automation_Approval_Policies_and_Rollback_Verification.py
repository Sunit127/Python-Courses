"""Day 78: Safe remediation automation, approval policies, and rollback verification.

Day 77 found checkout-v2 near two incidents. That timing leaves the cause
open. For episode 7 an operator proposes a smaller experiment: reduce the
checkout worker's batch size from 40 to 30. Can we safely undo it if the
queue still stalls? Run this file with Python 3.11+ and the standard library.

Teaching notes
--------------
* Preview a bounded change against an immutable snapshot. A second operator
  reviews the exact plan, including the incident and starting revision.
  This lab assumes trusted identities, an active incident and one worker.
* A second writer can change the worker while a probe runs. Compare and
  swap checks the revision at the write itself. Every write advances it,
  even when the value returns to 40. As in Day 40, an old writer loses
  authority. Comparing sizes alone would miss a 40 -> 30 -> 40 round trip.
* Approval covers one attempt and its compensation. Expiry blocks starting
  a new attempt. Once started, a failed check still triggers rollback.
* Read back the configuration AND check service health. A restored batch
  size with a failing checkout probe needs a human. Stop after one rollback.

All writes are simulated in one thread. Each probe models one fresh checkout
on the revision it receives. None represents an unavailable reading. Real adapters need
authenticated decisions, atomic conditional writes and bounded probe times.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Snapshot:
    revision: int
    batch_size: int

    def __post_init__(self) -> None:
        if type(self.revision) is not int or self.revision < 0:
            raise ValueError("Expected a nonnegative revision")
        if type(self.batch_size) is not int or not 1 <= self.batch_size <= 100:
            raise ValueError("Expected a batch size from 1 to 100")


@dataclass(frozen=True)
class Plan:
    episode: int
    requester: str
    before: Snapshot
    target: int

    def __post_init__(self) -> None:
        if type(self.episode) is not int or self.episode < 0:
            raise ValueError("Expected an opening minute")
        if type(self.requester) is not str or not self.requester.strip():
            raise ValueError("Missing requester")
        if type(self.target) is not int or self.target < 1:
            raise ValueError("Expected a positive integer target")
        if not 1 <= self.before.batch_size - self.target <= 10:
            raise ValueError("Reduce the batch size by 1 to 10 items")


@dataclass(frozen=True)
class Approval:
    plan: Plan
    reviewer: str
    issued: int
    expires: int

    def __post_init__(self) -> None:
        if type(self.issued) is not int or type(self.expires) is not int:
            raise ValueError("Use integer minutes")
        if not self.plan.episode <= self.issued < self.expires <= self.issued + 5:
            raise ValueError("Approve after opening for at most five minutes")


class Worker:
    """One in-memory checkout worker. Only write() advances its revision."""

    def __init__(self, initial: Snapshot) -> None:
        self._current = initial

    def read(self) -> Snapshot:
        return self._current

    def write(self, expected: Snapshot, size: int) -> Snapshot | None:
        if self._current != expected:
            return None
        self._current = Snapshot(expected.revision + 1, size)
        return self._current


Probe = Callable[[Snapshot], bool | None]


def verify(worker: Worker, expected: Snapshot, probe: Probe) -> str:
    """Check ownership on both sides of a potentially slow health probe."""
    if worker.read() != expected:
        return "drift"
    try:
        healthy = probe(expected)
    except OSError:  # Includes timeouts and connection failures.
        healthy = None
    if worker.read() != expected:
        return "drift"
    if healthy is True:
        return "healthy"
    if healthy is False:
        return "unhealthy"
    return "unknown"


def remediate(
    worker: Worker, plan: Plan, approval: Approval | None, *, now: int, probe: Probe
) -> tuple[str, ...]:
    """Return the ordered decisions for one attempt. Callers supply the clock."""
    if type(now) is not int or now < 0:
        raise ValueError("Expected a nonnegative integer minute")
    if approval is None or approval.plan != plan:
        return ("unapproved plan",)
    if approval.reviewer not in ("maya", "lee") or approval.reviewer == plan.requester:
        return ("reviewer denied",)
    if not approval.issued <= now < approval.expires:
        return ("outside approval window",)

    applied = worker.write(plan.before, plan.target)
    if applied is None:
        return ("stale plan",)

    status = verify(worker, applied, probe)
    log = (f"applied r{applied.revision}", status)
    if status == "healthy":
        return log + ("change verified",)

    # A concurrent edit invalidates our authority to restore the old value.
    restored = worker.write(applied, plan.before.batch_size)
    if restored is None:
        return log + ("rollback blocked", "escalate")

    recovery = verify(worker, restored, probe)
    log += (f"restored r{restored.revision}", recovery)
    if recovery == "healthy":
        return log + ("rollback verified",)
    return log + ("escalate",)


def demo() -> None:
    plan = Plan(7, "lee", Snapshot(12, 40), 30)
    approval = Approval(plan, "maya", 8, 13)
    print(
        f"Review episode {plan.episode}, r{plan.before.revision}: "
        f"{plan.before.batch_size} -> {plan.target} items"
    )
    for checks in ((True,), (False, True), (None, False)):
        worker = Worker(plan.before)
        readings = iter(checks)
        log = remediate(worker, plan, approval, now=9, probe=lambda _: next(readings))
        print(" -> ".join(log))


def run_self_checks() -> None:
    plan = Plan(7, "lee", Snapshot(12, 40), 30)
    approval = Approval(plan, "maya", 8, 13)
    worker = Worker(plan.before)

    def unexpected(_: Snapshot) -> bool:
        raise AssertionError("A rejected attempt ran the probe")

    for permit, now in (
        (None, 9),
        (replace(approval, reviewer="lee"), 9),
        (replace(approval, reviewer="guest"), 9),
        (replace(approval, plan=replace(plan, target=31)), 9),
        (approval, 7),
        (approval, 13),
    ):
        remediate(worker, plan, permit, now=now, probe=unexpected)
        assert worker.read() == plan.before

    log = remediate(worker, plan, approval, now=8, probe=lambda _: True)
    assert log == ("applied r13", "healthy", "change verified")
    assert worker.read() == Snapshot(13, 30)
    retry = remediate(worker, plan, approval, now=9, probe=unexpected)
    assert retry == ("stale plan",)

    def timeout_then_recover(state: Snapshot) -> bool:
        if state.batch_size == 30:
            raise TimeoutError
        return state.batch_size == 40

    worker = Worker(plan.before)
    log = remediate(worker, plan, approval, now=12, probe=timeout_then_recover)
    assert log == ("applied r13", "unknown", "restored r14", "healthy", "rollback verified")
    assert worker.read() == Snapshot(14, 40)
    assert remediate(worker, plan, approval, now=12, probe=unexpected) == ("stale plan",)

    worker = Worker(plan.before)
    log = remediate(worker, plan, approval, now=9, probe=lambda _: False)
    assert log[-2:] == ("unhealthy", "escalate")
    assert worker.read() == Snapshot(14, 40)

    def operator_edit(state: Snapshot) -> bool:
        worker.write(state, 35)
        return True

    worker = Worker(plan.before)
    log = remediate(worker, plan, approval, now=9, probe=operator_edit)
    assert log == ("applied r13", "drift", "rollback blocked", "escalate")
    assert worker.read() == Snapshot(14, 35)


# Practice and solution guidance
# ------------------------------
# 1. Predict the final revision in each demo. Count successful writes.
#    One write gives r13. Both rollback paths end at r14. Explain why
#    inspecting only batch_size would let a delayed retry run again.
#
# 2. Move now to 13. Expect zero probe calls. Try 12 and make the first
#    probe time out. The approval window controls admission, so the worker
#    can still restore 40 and check recovery.
#
# 3. Inject an operator edit DURING recovery. Return False at r13, then
#    write 35 at r14 and return True. Expect drift, escalation and r15
#    with 35 items. Why would checking the revision only before probing
#    give the operator a misleading success message?
#
# Expert project: survive a crash between applying and verifying.
# Persist the worker and an attempt journal in SQLite. Key the attempt by
# worker and starting revision. In one transaction, conditionally update
# the worker and record the approved plan, reviewer, and applied revision.
# Commit before probing. Resume a pending attempt by reading its revision
# and taking a fresh sample. Escalate on drift. Use another conditional
# transaction for compensation and record "awaiting recovery check".
# Kill the simulation after each commit and reopen it twice. Check that
# each attempt writes at most twice, every verified result has a matching
# observation, and an intervening operator edit always survives replay.


if __name__ == "__main__":
    run_self_checks()
    demo()
