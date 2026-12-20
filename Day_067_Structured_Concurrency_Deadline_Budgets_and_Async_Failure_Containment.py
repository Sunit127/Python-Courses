"""Day 67: Structured concurrency, deadline budgets, and async failure containment.

Day 24 introduced tasks and cancellation. Day 66 measured event-loop delay and
bounded async admission. This lesson focuses on ownership: every child operation
belongs to a visible scope, every scope has one deadline, and every failure policy
states whether sibling work should be cancelled or allowed to finish.

The example uses Python 3.11+ and only the standard library. It performs no network
access and writes no files. Small real-time waits exercise asyncio itself; Events
coordinate lifecycle checks so correctness does not depend on arbitrary sleeps.

Learning goals
--------------
1. Use ``asyncio.TaskGroup`` so child tasks cannot silently outlive their parent.
2. Choose fail-fast or failure-contained semantics at an explicit fault boundary.
3. Inspect related failures with ``ExceptionGroup`` and ``except*``.
4. Propagate cancellation while still completing bounded cleanup in ``finally``.
5. Carry one absolute monotonic deadline through a complete request workflow.
6. Return ordered, typed partial outcomes when independent work is contained.
7. Test sibling cancellation, deadline exhaustion, and caller cancellation.

Teaching notes
--------------
- Structured concurrency makes task lifetime follow program structure. Leaving a
  TaskGroup waits for all children. If one child raises a non-cancellation error,
  the group cancels its siblings, waits for their cleanup, and raises an
  ExceptionGroup. There are no forgotten background tasks inside the scope.
- Fail-fast is right when sibling results are meaningless after one failure: for
  example, parallel validation required before a commit. Failure containment is
  right when items are independent and a partial report is useful. Containment
  converts expected child failures into values inside the child boundary.
- ``except*`` handles matching leaves of an ExceptionGroup. Do not flatten the
  group into one string: preserve error type, operation identity, causal chain,
  and bounded safe diagnostics for investigation.
- ``CancelledError`` is a control-flow signal. Do not convert it into an ordinary
  failed outcome. Use ``finally`` to release resources, then let cancellation
  propagate. TaskGroup relies on cancellation internally, so swallowing it can
  delay shutdown and violate the caller's intent.
- A timeout is implemented with cancellation. ``asyncio.timeout_at`` transforms
  cancellation caused by its own deadline into ``TimeoutError`` outside the
  context. Cancellation requested by the caller must continue outward unchanged.
- Give the whole request one absolute deadline based on the event loop's monotonic
  clock. Passing a fresh five-second timeout to three sequential stages can spend
  fifteen seconds. Passing one expiry lets later stages see only the time left.
- A cooperative deadline is not a process kill. A coroutine that blocks the event
  loop or suppresses cancellation can overrun it. Put untrusted or blocking work in
  an isolated process with a separate hard limit and explicit result protocol.
- Task creation is not admission control. A finite TaskGroup is safe for a bounded
  batch. Large or open-ended streams still need a bounded queue, fixed workers,
  overload policy, and shutdown accounting.
- Fault boundaries should follow ownership and invariants, not arbitrary function
  size. Nested groups can isolate optional enrichments while keeping required
  authorization or persistence work fail-fast.
- Keep observability bounded. Record stable operation names and outcome classes,
  not payloads, credentials, user IDs, raw URLs, or full exception messages.

Practice exercises
------------------
1. Add a child deadline capped by both the request deadline and a per-step budget.
2. Add a concurrency limit without creating every task for an unbounded input.
3. Preserve all leaves from a nested ExceptionGroup as a safe immutable error tree.
4. Add an optional fault domain whose failure cannot cancel required operations.
5. Add bounded cleanup time without accidentally uncancelling the parent request.
6. Run blocking work in a process and distinguish timeout, crash, and bad protocol.

Solutions and an expert mini-project appear after the runnable example.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from enum import Enum
import math


AsyncOperation = Callable[["Step"], Awaitable[str]]


def _clean_identifier(value: str, field: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be text")
    cleaned = " ".join(value.split())
    if not cleaned:
        raise ValueError(f"{field} must not be empty")
    if len(cleaned) > 96:
        raise ValueError(f"{field} must be at most 96 characters")
    return cleaned


def _positive_finite(value: float, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be a number")
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{field} must be finite and positive")
    return number


def _non_negative_finite(value: float, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be a number")
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(f"{field} must be finite and non-negative")
    return number


def _safe_error(error: Exception) -> str:
    """Return bounded diagnostic text suitable for this local example."""
    message = " ".join(str(error).split())
    return (message or "operation failed without a message")[:160]


@dataclass(frozen=True, slots=True)
class Deadline:
    """One absolute expiry on an event loop's monotonic timeline."""

    expires_at: float

    def __post_init__(self) -> None:
        _non_negative_finite(self.expires_at, "expires_at")

    @classmethod
    def after(cls, seconds: float) -> "Deadline":
        duration = _positive_finite(seconds, "seconds")
        return cls(asyncio.get_running_loop().time() + duration)

    def remaining(self) -> float:
        """Return remaining seconds, clamped at zero."""
        return max(0.0, self.expires_at - asyncio.get_running_loop().time())

    def capped(self, seconds: float) -> "Deadline":
        """Return a child deadline that can never outlive this deadline."""
        duration = _positive_finite(seconds, "seconds")
        child_expiry = asyncio.get_running_loop().time() + duration
        return Deadline(min(self.expires_at, child_expiry))

    def require_time(self) -> None:
        if self.remaining() <= 0.0:
            raise TimeoutError("deadline budget is exhausted")


@dataclass(frozen=True, slots=True)
class Step:
    """A sanitized description of one independent async operation."""

    name: str
    delay_seconds: float = 0.0
    should_fail: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _clean_identifier(self.name, "name"))
        object.__setattr__(
            self,
            "delay_seconds",
            _non_negative_finite(self.delay_seconds, "delay_seconds"),
        )
        if not isinstance(self.should_fail, bool):
            raise TypeError("should_fail must be a Boolean")


class StepExecutionError(RuntimeError):
    """A safe fail-fast error that identifies its operation."""

    def __init__(self, step_name: str, error: Exception) -> None:
        self.step_name = _clean_identifier(step_name, "step_name")
        self.error_type = type(error).__name__
        self.safe_message = _safe_error(error)
        super().__init__(
            f"{self.step_name}: {self.error_type}: {self.safe_message}"
        )


class OutcomeStatus(str, Enum):
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    DEADLINE_EXCEEDED = "deadline_exceeded"


@dataclass(frozen=True, slots=True)
class StepOutcome:
    """One ordered, immutable outcome from a contained batch."""

    index: int
    step_name: str
    status: OutcomeStatus
    value: str | None = None
    error_type: str | None = None
    message: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.index, bool) or not isinstance(self.index, int):
            raise TypeError("index must be an integer")
        if self.index < 0:
            raise ValueError("index must be non-negative")
        object.__setattr__(
            self, "step_name", _clean_identifier(self.step_name, "step_name")
        )
        if not isinstance(self.status, OutcomeStatus):
            raise TypeError("status must be OutcomeStatus")

        if self.status is OutcomeStatus.SUCCEEDED:
            if not isinstance(self.value, str):
                raise TypeError("a successful outcome requires a text value")
            if self.error_type is not None or self.message is not None:
                raise ValueError("a successful outcome cannot contain an error")
        else:
            if self.value is not None:
                raise ValueError("an unsuccessful outcome cannot contain a value")
            if not isinstance(self.error_type, str) or not isinstance(
                self.message, str
            ):
                raise TypeError("an unsuccessful outcome requires error details")
            object.__setattr__(
                self,
                "error_type",
                _clean_identifier(self.error_type, "error_type"),
            )
            object.__setattr__(self, "message", self.message[:160])


@dataclass(frozen=True, slots=True)
class ContainedReport:
    """Complete outcomes in input order, including deadline casualties."""

    outcomes: tuple[StepOutcome, ...]
    deadline_exceeded: bool

    def __post_init__(self) -> None:
        if not isinstance(self.deadline_exceeded, bool):
            raise TypeError("deadline_exceeded must be a Boolean")
        expected = tuple(range(len(self.outcomes)))
        actual = tuple(outcome.index for outcome in self.outcomes)
        if actual != expected:
            raise ValueError("outcomes must be contiguous and ordered")
        has_expired_outcome = any(
            outcome.status is OutcomeStatus.DEADLINE_EXCEEDED
            for outcome in self.outcomes
        )
        if has_expired_outcome != self.deadline_exceeded:
            raise ValueError("deadline flag must match deadline outcomes")

    @property
    def succeeded(self) -> int:
        return sum(
            outcome.status is OutcomeStatus.SUCCEEDED for outcome in self.outcomes
        )

    @property
    def failed(self) -> int:
        return sum(
            outcome.status is OutcomeStatus.FAILED for outcome in self.outcomes
        )


def _materialize_steps(steps: Iterable[Step]) -> tuple[Step, ...]:
    materialized = tuple(steps)
    if any(not isinstance(step, Step) for step in materialized):
        raise TypeError("steps must contain Step objects")
    names = tuple(step.name for step in materialized)
    if len(set(names)) != len(names):
        raise ValueError("step names must be unique")
    return materialized


async def simulated_operation(step: Step) -> str:
    """Perform deterministic cooperative work without external side effects."""
    await asyncio.sleep(step.delay_seconds)
    if step.should_fail:
        raise RuntimeError(f"simulated failure in {step.name}")
    return f"value:{step.name}"


async def _run_fail_fast_child(
    index: int,
    step: Step,
    operation: AsyncOperation,
    results: list[str | None],
) -> None:
    try:
        value = await operation(step)
        if not isinstance(value, str):
            raise TypeError("operation must return text")
        results[index] = value
    except asyncio.CancelledError:
        raise
    except Exception as error:
        raise StepExecutionError(step.name, error) from error


async def run_fail_fast(
    steps: Iterable[Step],
    operation: AsyncOperation,
    deadline: Deadline,
) -> tuple[str, ...]:
    """Cancel sibling steps when any required step fails."""
    materialized = _materialize_steps(steps)
    if not callable(operation):
        raise TypeError("operation must be callable")
    if not isinstance(deadline, Deadline):
        raise TypeError("deadline must be Deadline")
    deadline.require_time()
    results: list[str | None] = [None] * len(materialized)

    async with asyncio.timeout_at(deadline.expires_at):
        async with asyncio.TaskGroup() as group:
            for index, step in enumerate(materialized):
                group.create_task(
                    _run_fail_fast_child(index, step, operation, results),
                    name=f"day67-required-{step.name}",
                )

    if any(value is None for value in results):
        raise AssertionError("a successful group must fill every result")
    return tuple(value for value in results if value is not None)


async def _run_contained_child(
    index: int,
    step: Step,
    operation: AsyncOperation,
    outcomes: list[StepOutcome | None],
) -> None:
    try:
        value = await operation(step)
        if not isinstance(value, str):
            raise TypeError("operation must return text")
        outcomes[index] = StepOutcome(
            index, step.name, OutcomeStatus.SUCCEEDED, value=value
        )
    except asyncio.CancelledError:
        raise
    except Exception as error:
        outcomes[index] = StepOutcome(
            index,
            step.name,
            OutcomeStatus.FAILED,
            error_type=type(error).__name__,
            message=_safe_error(error),
        )


async def run_contained(
    steps: Iterable[Step],
    operation: AsyncOperation,
    deadline: Deadline,
) -> ContainedReport:
    """Let independent failures finish as values under one request deadline."""
    materialized = _materialize_steps(steps)
    if not callable(operation):
        raise TypeError("operation must be callable")
    if not isinstance(deadline, Deadline):
        raise TypeError("deadline must be Deadline")
    deadline.require_time()
    outcomes: list[StepOutcome | None] = [None] * len(materialized)
    expired = False

    try:
        async with asyncio.timeout_at(deadline.expires_at):
            async with asyncio.TaskGroup() as group:
                for index, step in enumerate(materialized):
                    group.create_task(
                        _run_contained_child(index, step, operation, outcomes),
                        name=f"day67-contained-{step.name}",
                    )
    except TimeoutError:
        expired = True

    if expired:
        for index, step in enumerate(materialized):
            if outcomes[index] is None:
                outcomes[index] = StepOutcome(
                    index,
                    step.name,
                    OutcomeStatus.DEADLINE_EXCEEDED,
                    error_type="TimeoutError",
                    message="request deadline expired before this step completed",
                )

    if any(outcome is None for outcome in outcomes):
        raise AssertionError("every contained step must reach a terminal outcome")
    complete = tuple(
        outcome for outcome in outcomes if isinstance(outcome, StepOutcome)
    )
    return ContainedReport(complete, deadline_exceeded=expired)


async def run_self_checks() -> None:
    """Verify ownership, failure policy, deadlines, and cancellation semantics."""
    ordered = await run_fail_fast(
        (Step("slow", 0.003), Step("fast", 0.0)),
        simulated_operation,
        Deadline.after(0.2),
    )
    assert ordered == ("value:slow", "value:fast")

    sibling_started = asyncio.Event()
    sibling_cleaned = asyncio.Event()

    async def fail_and_observe_cleanup(step: Step) -> str:
        if step.name == "required-failure":
            await sibling_started.wait()
            raise RuntimeError("required invariant failed")
        sibling_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            sibling_cleaned.set()

    caught_failures: tuple[StepExecutionError, ...] = ()
    try:
        await run_fail_fast(
            (Step("required-failure"), Step("cancelled-sibling")),
            fail_and_observe_cleanup,
            Deadline.after(0.2),
        )
    except* StepExecutionError as group:
        caught_failures = tuple(group.exceptions)
    assert len(caught_failures) == 1
    assert caught_failures[0].step_name == "required-failure"
    assert sibling_cleaned.is_set()

    contained = await run_contained(
        (Step("ok", 0.002), Step("bad", 0.0, should_fail=True)),
        simulated_operation,
        Deadline.after(0.2),
    )
    assert tuple(outcome.status for outcome in contained.outcomes) == (
        OutcomeStatus.SUCCEEDED,
        OutcomeStatus.FAILED,
    )
    assert contained.succeeded == 1
    assert contained.failed == 1
    assert not contained.deadline_exceeded

    never_release = asyncio.Event()

    async def partial_before_deadline(step: Step) -> str:
        if step.name == "quick":
            return "finished-before-deadline"
        await never_release.wait()
        return "unreachable"

    partial = await run_contained(
        (Step("quick"), Step("too-slow")),
        partial_before_deadline,
        Deadline.after(0.01),
    )
    assert partial.outcomes[0].status is OutcomeStatus.SUCCEEDED
    assert partial.outcomes[1].status is OutcomeStatus.DEADLINE_EXCEEDED
    assert partial.deadline_exceeded

    child = Deadline.after(0.2).capped(0.01)
    assert 0.0 < child.remaining() <= 0.011

    cancellation_started = asyncio.Event()
    cancellation_cleaned = asyncio.Event()

    async def cancellable_operation(step: Step) -> str:
        del step
        cancellation_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancellation_cleaned.set()

    parent = asyncio.create_task(
        run_contained(
            (Step("caller-owned"),),
            cancellable_operation,
            Deadline.after(1.0),
        )
    )
    await asyncio.wait_for(cancellation_started.wait(), timeout=0.2)
    parent.cancel()
    try:
        await parent
    except asyncio.CancelledError:
        pass
    else:
        raise AssertionError("caller cancellation must propagate")
    assert parent.cancelled()
    assert cancellation_cleaned.is_set()

    invalid_calls: tuple[Callable[[], object], ...] = (
        lambda: Step(""),
        lambda: Step("bad-delay", -1),
        lambda: Deadline(-1),
        lambda: StepOutcome(0, "x", OutcomeStatus.SUCCEEDED),
        lambda: ContainedReport(
            (
                StepOutcome(
                    0,
                    "x",
                    OutcomeStatus.DEADLINE_EXCEEDED,
                    error_type="TimeoutError",
                    message="expired",
                ),
            ),
            deadline_exceeded=False,
        ),
    )
    for invalid_call in invalid_calls:
        try:
            invalid_call()
        except (TypeError, ValueError):
            pass
        else:
            raise AssertionError("invalid input must raise a specific error")

    try:
        await run_contained(
            (Step("duplicate"), Step("duplicate")),
            simulated_operation,
            Deadline.after(0.2),
        )
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate step names must be rejected")


async def demo() -> None:
    await run_self_checks()

    steps = (
        Step("profile", 0.004),
        Step("recommendations", 0.002, should_fail=True),
        Step("recent-activity", 0.003),
    )
    report = await run_contained(
        steps,
        simulated_operation,
        Deadline.after(0.2),
    )
    for outcome in report.outcomes:
        detail = outcome.value if outcome.value is not None else outcome.error_type
        print(f"{outcome.step_name:20} {outcome.status.value:18} {detail}")
    print(
        f"Summary: {report.succeeded} succeeded, {report.failed} failed, "
        f"deadline_exceeded={report.deadline_exceeded}"
    )
    print("Self-checks passed.")


# Solutions / clear guidance
# --------------------------
# 1. Construct ``step_deadline = request_deadline.capped(step_budget)`` immediately
#    before the child operation and use ``asyncio.timeout_at``. Keep the request
#    deadline authoritative; a child budget can shorten it but never extend it.
# 2. Use a bounded queue and a fixed number of workers inside one owning scope. The
#    producer awaits ``put`` or receives an explicit overload result. Close ingress,
#    account for every accepted item, then stop and await all workers.
# 3. Walk ``BaseExceptionGroup.exceptions`` recursively. Store group labels and safe
#    leaf fields such as operation, exception class, and bounded message. Preserve
#    shape and ordering; never serialize tracebacks, secrets, or arbitrary ``repr``.
# 4. Put optional work in a contained nested TaskGroup that returns typed outcomes.
#    Keep required work in a separate fail-fast group. The parent combines reports
#    only after both scopes have ended, so no child escapes the request lifetime.
# 5. Perform ordinary cleanup in ``finally``. If cleanup itself awaits, give it a
#    small explicit budget and make it idempotent. ``shield`` protects an awaitable
#    from the caller's cancellation but does not keep a strong reference or await it
#    for you; use it only when the ownership and shutdown contract are documented.
# 6. Start a fresh process with a versioned JSON protocol, monotonic wall deadline,
#    output-size cap, and resource limits. Classify a missing response, nonzero exit,
#    timeout, and invalid schema separately. Terminate and reap timed-out children.


# Expert challenge / mini-project
# --------------------------------
# Build a structured async request orchestrator for a production-style backend:
#
# * Define required, optional, and best-effort fault domains. Required operations
#   fail fast; optional groups preserve partial typed outcomes; best-effort telemetry
#   may be dropped but must never become an unowned background task.
# * Accept one ingress deadline and derive every child deadline from it. Reserve a
#   documented completion budget for response encoding and cleanup. Record budget
#   consumed and remaining without using wall-clock time for duration arithmetic.
# * Add bounded global and per-downstream concurrency, queue-age rejection, retry
#   budgets, and idempotency rules. A retry must fit inside the original deadline
#   and must not multiply side effects or hide overload.
# * Represent nested failures as a versioned safe error tree. Preserve operation,
#   attempt, timeout, cancellation source, and causal group while redacting payloads,
#   credentials, URLs, user identifiers, and unbounded third-party messages.
# * Instrument admitted, started, succeeded, failed, timed out, caller-cancelled, and
#   shed operations. Measure queue wait, service time, cleanup time, and end-to-end
#   latency with bounded-cardinality labels and sampled traces.
# * Test simultaneous child failures, failure during sibling cleanup, cancellation
#   at every await point, an already-expired deadline, a child that suppresses
#   cancellation, loop blocking, downstream hangs, process crashes, and shutdown
#   while requests are active. Prove no task, permit, socket, or process leaks.
# * Document which operations may continue after client disconnect, who owns them,
#   how they become durable, and how they are reconciled. Never use ``shield`` as an
#   undocumented way to detach work from the request.
#
# A strong solution makes task ownership, fault domains, deadline inheritance, and
# cancellation observable in the design. It returns partial success only where the
# business contract permits it and always reaches a bounded, auditable terminal state.


if __name__ == "__main__":
    asyncio.run(demo())
