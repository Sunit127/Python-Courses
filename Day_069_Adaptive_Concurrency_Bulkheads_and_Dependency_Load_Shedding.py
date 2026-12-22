"""Day 69: Adaptive concurrency, bulkheads, and dependency load shedding.

Learning goals
--------------
1. Limit concurrent work instead of allowing an unbounded queue to grow.
2. Isolate dependencies and tenants with separate bulkhead compartments.
3. Adapt a dependency limit from measured service latency and failures.
4. Shed overload immediately with an explicit result callers must not retry blindly.
5. Release every permit during success, failure, timeout, bugs, and cancellation.
6. Test overload and recovery with injected policies and async dependencies.

Teaching notes
--------------
- Concurrency limits bound work already in progress. Rate limits bound starts over
  time. Production systems often need both, but they answer different questions.
- A semaphore protects a fixed capacity. An adaptive limit changes at runtime, so
  this lesson owns an in-flight counter instead of mutating asyncio.Semaphore's
  private state.
- A bulkhead gives each dependency or tenant its own compartment. A slow catalog
  service should not consume every permit needed by payments or account recovery.
- A queue moves overload; it does not remove it. A bounded, deadline-aware queue
  may absorb a short burst, but stale work should be rejected before it starts.
- This teaching controller uses additive increase and multiplicative decrease.
  Healthy completions grow capacity cautiously; slow or failed work cuts it fast.
  Real controllers need representative samples, hysteresis, warm-up, and rollout
  guardrails. Never treat a single latency sample as a universal control signal.
- Measure service time with a monotonic clock. Do not mix queue wait into a
  dependency's service-time signal, and do not compare durations with wall time.
- A lower limit may temporarily be below the current in-flight count. Existing
  work keeps its permit; new work is shed until occupancy falls below the limit.
- Overload is not a dependency error. Return a stable overload category so an
  upstream caller can degrade, defer durable work, or apply bounded backoff rather
  than immediately retrying and creating a positive feedback loop.
- Acquire nested bulkheads in one documented order and roll earlier permits back
  if a later compartment refuses admission. Release in reverse order.
- Caller cancellation is not evidence that a dependency is unhealthy. It must
  propagate after cleanup without shrinking or growing the adaptive limit.
- Keep telemetry dimensions bounded: dependency, operation class, and admission
  outcome are useful; request IDs, tenant IDs, raw URLs, and payloads are not.

The runnable example requires Python 3.11+ for ``asyncio.timeout_at``. It uses
only the standard library, performs no network access, and writes no files.

Practice exercises
------------------
1. Add a bounded FIFO wait queue whose entries carry absolute deadlines. Reject
   work that cannot start in time and prove cancelled waiters do not leak slots.
2. Add separately configured read and write bulkheads for one dependency.
3. Add a minimum sample window and cooldown before changing an adaptive limit.
4. Export a versioned admission report with only bounded, safe dimensions.
5. Add a brownout policy that skips optional enrichment before shedding requests.
6. Build a deterministic load test proving recovery does not overshoot capacity.

Solutions and an expert mini-project appear after the runnable example.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
import math
from typing import Protocol


Clock = Callable[[], float]


def _positive_int(value: int, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be an integer")
    if value <= 0:
        raise ValueError(f"{field_name} must be positive")
    return value


def _finite_number(
    value: float,
    field_name: str,
    *,
    minimum: float = 0.0,
    allow_zero: bool = True,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be a number")
    number = float(value)
    if not math.isfinite(number) or number < minimum:
        raise ValueError(f"{field_name} must be finite and >= {minimum}")
    if not allow_zero and number == 0.0:
        raise ValueError(f"{field_name} must be positive")
    return number


def _clean_identifier(value: str, field_name: str, *, limit: int = 96) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be text")
    cleaned = " ".join(value.split())
    if not cleaned:
        raise ValueError(f"{field_name} must not be empty")
    if len(cleaned) > limit:
        raise ValueError(f"{field_name} must be at most {limit} characters")
    return cleaned


@dataclass(frozen=True, slots=True)
class Deadline:
    """One absolute expiry on the event loop's monotonic timeline."""

    expires_at: float

    def __post_init__(self) -> None:
        _finite_number(self.expires_at, "expires_at")

    @classmethod
    def after(cls, seconds: float) -> "Deadline":
        duration = _finite_number(
            seconds, "seconds", minimum=0.0, allow_zero=False
        )
        return cls(asyncio.get_running_loop().time() + duration)

    def remaining(self) -> float:
        return max(0.0, self.expires_at - asyncio.get_running_loop().time())


class Completion(str, Enum):
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    TIMED_OUT = "timed_out"
    CALLER_CANCELLED = "caller_cancelled"


@dataclass(frozen=True, slots=True)
class AdaptivePolicy:
    """Bounds and feedback rules for one dependency compartment."""

    minimum_limit: int = 1
    initial_limit: int = 2
    maximum_limit: int = 16
    additive_step: int = 1
    healthy_samples_to_increase: int = 3
    decrease_ratio: float = 0.7
    queueing_tolerance_seconds: float = 0.010

    def __post_init__(self) -> None:
        minimum = _positive_int(self.minimum_limit, "minimum_limit")
        initial = _positive_int(self.initial_limit, "initial_limit")
        maximum = _positive_int(self.maximum_limit, "maximum_limit")
        _positive_int(self.additive_step, "additive_step")
        _positive_int(
            self.healthy_samples_to_increase, "healthy_samples_to_increase"
        )
        ratio = _finite_number(
            self.decrease_ratio, "decrease_ratio", allow_zero=False
        )
        _finite_number(
            self.queueing_tolerance_seconds, "queueing_tolerance_seconds"
        )
        if not minimum <= initial <= maximum:
            raise ValueError(
                "limits must satisfy minimum_limit <= initial_limit <= maximum_limit"
            )
        if ratio >= 1.0:
            raise ValueError("decrease_ratio must be less than 1")


@dataclass(frozen=True, slots=True)
class AdaptivePermit:
    """Opaque proof that one adaptive slot is owned by a caller."""

    owner: int
    ticket: int
    started_at: float
    limit_at_admission: int


@dataclass(frozen=True, slots=True)
class AdaptiveSnapshot:
    limit: int
    in_flight: int
    baseline_seconds: float | None
    healthy_streak: int


class AdaptiveLimiter:
    """A non-queuing AIMD limiter intended for one asyncio event loop."""

    def __init__(
        self,
        name: str,
        policy: AdaptivePolicy,
        clock: Clock,
    ) -> None:
        self.name = _clean_identifier(name, "name")
        if not isinstance(policy, AdaptivePolicy):
            raise TypeError("policy must be an AdaptivePolicy")
        if not callable(clock):
            raise TypeError("clock must be callable")
        self._policy = policy
        self._clock = clock
        self._owner = id(self)
        self._limit = policy.initial_limit
        self._next_ticket = 1
        self._active: dict[int, float] = {}
        self._baseline: float | None = None
        self._healthy_streak = 0

    @property
    def snapshot(self) -> AdaptiveSnapshot:
        return AdaptiveSnapshot(
            limit=self._limit,
            in_flight=len(self._active),
            baseline_seconds=self._baseline,
            healthy_streak=self._healthy_streak,
        )

    def try_acquire(self) -> AdaptivePermit | None:
        """Return immediately; this limiter never hides overload in a queue."""
        if len(self._active) >= self._limit:
            return None
        started_at = self._clock()
        _finite_number(started_at, "clock value")
        ticket = self._next_ticket
        self._next_ticket += 1
        self._active[ticket] = started_at
        return AdaptivePermit(self._owner, ticket, started_at, self._limit)

    def release(self, permit: AdaptivePermit, completion: Completion) -> float:
        """Release exactly once, update feedback, and return service time."""
        if not isinstance(permit, AdaptivePermit) or permit.owner != self._owner:
            raise ValueError("permit does not belong to this limiter")
        if not isinstance(completion, Completion):
            raise TypeError("completion must be a Completion")
        try:
            started_at = self._active.pop(permit.ticket)
        except KeyError as error:
            raise ValueError("permit is unknown or was already released") from error
        elapsed = max(0.0, self._clock() - started_at)

        if completion is Completion.CALLER_CANCELLED:
            return elapsed
        if completion in {Completion.FAILED, Completion.TIMED_OUT}:
            self._decrease()
            return elapsed

        if self._baseline is None or elapsed < self._baseline:
            self._baseline = elapsed
        assert self._baseline is not None
        healthy_ceiling = (
            self._baseline + self._policy.queueing_tolerance_seconds
        )
        if elapsed <= healthy_ceiling:
            self._healthy_streak += 1
            if (
                self._healthy_streak
                >= self._policy.healthy_samples_to_increase
            ):
                self._limit = min(
                    self._policy.maximum_limit,
                    self._limit + self._policy.additive_step,
                )
                self._healthy_streak = 0
        else:
            self._decrease()
        return elapsed

    def _decrease(self) -> None:
        reduced = math.floor(self._limit * self._policy.decrease_ratio)
        self._limit = max(self._policy.minimum_limit, reduced)
        self._healthy_streak = 0


@dataclass(frozen=True, slots=True)
class FixedPermit:
    owner: int
    ticket: int


class FixedGate:
    """A small fixed-capacity, fail-fast bulkhead compartment."""

    def __init__(self, capacity: int) -> None:
        self.capacity = _positive_int(capacity, "capacity")
        self._owner = id(self)
        self._next_ticket = 1
        self._active: set[int] = set()

    @property
    def in_flight(self) -> int:
        return len(self._active)

    def try_acquire(self) -> FixedPermit | None:
        if len(self._active) >= self.capacity:
            return None
        ticket = self._next_ticket
        self._next_ticket += 1
        self._active.add(ticket)
        return FixedPermit(self._owner, ticket)

    def release(self, permit: FixedPermit) -> None:
        if not isinstance(permit, FixedPermit) or permit.owner != self._owner:
            raise ValueError("permit does not belong to this gate")
        if permit.ticket not in self._active:
            raise ValueError("permit is unknown or was already released")
        self._active.remove(permit.ticket)


class DependencyFailure(RuntimeError):
    """A classified dependency failure safe to expose as a category."""


class AsyncDependency(Protocol):
    async def call(self, operation: str) -> str:
        """Perform one already-admitted dependency operation."""


class CallStatus(str, Enum):
    SUCCEEDED = "succeeded"
    DEPENDENCY_FAILED = "dependency_failed"
    DEADLINE_EXCEEDED = "deadline_exceeded"
    SHED_GLOBAL = "shed_global"
    SHED_TENANT = "shed_tenant"
    SHED_DEPENDENCY = "shed_dependency"


@dataclass(frozen=True, slots=True)
class CallReport:
    """A bounded result that keeps overload distinct from dependency failure."""

    dependency: str
    status: CallStatus
    limit_before: int
    limit_after: int
    service_seconds: float = 0.0
    value: str | None = None

    @property
    def shed(self) -> bool:
        return self.status in {
            CallStatus.SHED_GLOBAL,
            CallStatus.SHED_TENANT,
            CallStatus.SHED_DEPENDENCY,
        }


class DependencyGateway:
    """Acquire global, tenant, then dependency capacity without queueing."""

    def __init__(
        self,
        dependencies: Mapping[str, AsyncDependency],
        policies: Mapping[str, AdaptivePolicy],
        *,
        global_capacity: int,
        tenant_capacities: Mapping[str, int],
        clock: Clock | None = None,
    ) -> None:
        if not dependencies:
            raise ValueError("at least one dependency is required")
        if set(dependencies) != set(policies):
            raise ValueError("dependencies and policies must have identical names")
        if not tenant_capacities:
            raise ValueError("at least one allowed tenant is required")
        self._clock = clock or asyncio.get_running_loop().time
        self._global = FixedGate(global_capacity)
        self._tenants = {
            _clean_identifier(name, "tenant name"): FixedGate(capacity)
            for name, capacity in tenant_capacities.items()
        }
        self._dependencies: dict[str, AsyncDependency] = {}
        self._limiters: dict[str, AdaptiveLimiter] = {}
        for raw_name, dependency in dependencies.items():
            name = _clean_identifier(raw_name, "dependency name")
            if not hasattr(dependency, "call"):
                raise TypeError(f"dependency {name!r} must provide call()")
            self._dependencies[name] = dependency
            self._limiters[name] = AdaptiveLimiter(
                name, policies[raw_name], self._clock
            )

    def snapshot(self, dependency: str) -> AdaptiveSnapshot:
        name = _clean_identifier(dependency, "dependency")
        try:
            return self._limiters[name].snapshot
        except KeyError as error:
            raise ValueError(f"unknown dependency: {name}") from error

    @property
    def global_in_flight(self) -> int:
        return self._global.in_flight

    def tenant_in_flight(self, tenant: str) -> int:
        name = _clean_identifier(tenant, "tenant")
        try:
            return self._tenants[name].in_flight
        except KeyError as error:
            raise ValueError(f"unknown tenant: {name}") from error

    async def call(
        self,
        dependency: str,
        tenant: str,
        operation: str,
        deadline: Deadline,
    ) -> CallReport:
        dependency_name = _clean_identifier(dependency, "dependency")
        tenant_name = _clean_identifier(tenant, "tenant")
        operation_name = _clean_identifier(operation, "operation")
        if not isinstance(deadline, Deadline):
            raise TypeError("deadline must be a Deadline")
        try:
            handler = self._dependencies[dependency_name]
            limiter = self._limiters[dependency_name]
        except KeyError as error:
            raise ValueError(f"unknown dependency: {dependency_name}") from error
        try:
            tenant_gate = self._tenants[tenant_name]
        except KeyError as error:
            raise ValueError(f"unknown tenant: {tenant_name}") from error

        before = limiter.snapshot.limit
        if deadline.remaining() <= 0.0:
            return CallReport(
                dependency_name,
                CallStatus.DEADLINE_EXCEEDED,
                before,
                before,
            )

        global_permit = self._global.try_acquire()
        if global_permit is None:
            return CallReport(
                dependency_name, CallStatus.SHED_GLOBAL, before, before
            )

        tenant_permit = tenant_gate.try_acquire()
        if tenant_permit is None:
            self._global.release(global_permit)
            return CallReport(
                dependency_name, CallStatus.SHED_TENANT, before, before
            )

        dependency_permit = limiter.try_acquire()
        if dependency_permit is None:
            tenant_gate.release(tenant_permit)
            self._global.release(global_permit)
            return CallReport(
                dependency_name, CallStatus.SHED_DEPENDENCY, before, before
            )

        completion: Completion | None = None
        service_seconds = 0.0
        try:
            try:
                async with asyncio.timeout_at(deadline.expires_at):
                    value = await handler.call(operation_name)
            except TimeoutError:
                completion = Completion.TIMED_OUT
                status = CallStatus.DEADLINE_EXCEEDED
                value = None
            except DependencyFailure:
                completion = Completion.FAILED
                status = CallStatus.DEPENDENCY_FAILED
                value = None
            except asyncio.CancelledError:
                completion = Completion.CALLER_CANCELLED
                raise
            except BaseException:
                completion = Completion.CALLER_CANCELLED
                raise
            else:
                completion = Completion.SUCCEEDED
                status = CallStatus.SUCCEEDED
            finally:
                assert completion is not None
                service_seconds = limiter.release(dependency_permit, completion)
        finally:
            tenant_gate.release(tenant_permit)
            self._global.release(global_permit)

        return CallReport(
            dependency=dependency_name,
            status=status,
            limit_before=before,
            limit_after=limiter.snapshot.limit,
            service_seconds=service_seconds,
            value=value,
        )


@dataclass(frozen=True, slots=True)
class ScriptedStep:
    delay_seconds: float = 0.0
    value: str = "ok"
    failure: str | None = None

    def __post_init__(self) -> None:
        _finite_number(self.delay_seconds, "delay_seconds")
        _clean_identifier(self.value, "value")
        if self.failure is not None:
            _clean_identifier(self.failure, "failure", limit=160)


class ScriptedDependency:
    """A deterministic dependency fake with lifecycle evidence."""

    def __init__(self, steps: tuple[ScriptedStep, ...]) -> None:
        if not steps:
            raise ValueError("steps must not be empty")
        if not all(isinstance(step, ScriptedStep) for step in steps):
            raise TypeError("every step must be a ScriptedStep")
        self._steps = steps
        self._index = 0
        self.active = 0
        self.maximum_active = 0
        self.cleaned = 0

    async def call(self, operation: str) -> str:
        _clean_identifier(operation, "operation")
        if self._index >= len(self._steps):
            raise AssertionError("scripted dependency has no step remaining")
        step = self._steps[self._index]
        self._index += 1
        self.active += 1
        self.maximum_active = max(self.maximum_active, self.active)
        try:
            await asyncio.sleep(step.delay_seconds)
            if step.failure is not None:
                raise DependencyFailure(step.failure)
            return step.value
        finally:
            self.active -= 1
            self.cleaned += 1


class BlockingDependency:
    """A controllable fake used to prove isolation and cleanup."""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.active = 0
        self.cleaned = 0

    async def call(self, operation: str) -> str:
        _clean_identifier(operation, "operation")
        self.active += 1
        self.started.set()
        try:
            await self.release.wait()
            return "released"
        finally:
            self.active -= 1
            self.cleaned += 1


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += _finite_number(seconds, "seconds")


def _policy(*, initial: int = 1, maximum: int = 4) -> AdaptivePolicy:
    return AdaptivePolicy(
        minimum_limit=1,
        initial_limit=initial,
        maximum_limit=maximum,
        additive_step=1,
        healthy_samples_to_increase=2,
        decrease_ratio=0.5,
        queueing_tolerance_seconds=0.010,
    )


async def run_self_checks() -> None:
    fake_clock = FakeClock()
    limiter = AdaptiveLimiter("catalog", _policy(initial=2), fake_clock)
    first = limiter.try_acquire()
    second = limiter.try_acquire()
    assert first is not None and second is not None
    assert limiter.try_acquire() is None
    fake_clock.advance(0.010)
    limiter.release(first, Completion.SUCCEEDED)
    fake_clock.advance(0.001)
    limiter.release(second, Completion.SUCCEEDED)
    assert limiter.snapshot.limit == 3
    slow = limiter.try_acquire()
    assert slow is not None
    fake_clock.advance(0.050)
    limiter.release(slow, Completion.SUCCEEDED)
    assert limiter.snapshot.limit == 1
    cancelled = limiter.try_acquire()
    assert cancelled is not None
    previous_limit = limiter.snapshot.limit
    limiter.release(cancelled, Completion.CALLER_CANCELLED)
    assert limiter.snapshot.limit == previous_limit
    try:
        limiter.release(cancelled, Completion.SUCCEEDED)
    except ValueError:
        pass
    else:
        raise AssertionError("a permit must be released exactly once")

    catalog = BlockingDependency()
    payments = ScriptedDependency((ScriptedStep(value="paid"),))
    gateway = DependencyGateway(
        {"catalog": catalog, "payments": payments},
        {"catalog": _policy(), "payments": _policy()},
        global_capacity=4,
        tenant_capacities={"free": 2, "pro": 2},
    )
    held_catalog = asyncio.create_task(
        gateway.call("catalog", "free", "read", Deadline.after(1.0))
    )
    await catalog.started.wait()
    shed_catalog = await gateway.call(
        "catalog", "free", "another-read", Deadline.after(1.0)
    )
    assert shed_catalog.status is CallStatus.SHED_DEPENDENCY
    payment = await gateway.call(
        "payments", "free", "charge", Deadline.after(1.0)
    )
    assert payment.status is CallStatus.SUCCEEDED
    assert payment.value == "paid"
    catalog.release.set()
    assert (await held_catalog).status is CallStatus.SUCCEEDED
    assert catalog.active == 0
    assert gateway.global_in_flight == 0
    assert gateway.tenant_in_flight("free") == 0

    tenant_blocker = BlockingDependency()
    tenant_other = ScriptedDependency((ScriptedStep(value="other"),))
    tenant_gateway = DependencyGateway(
        {"blocker": tenant_blocker, "other": tenant_other},
        {"blocker": _policy(), "other": _policy()},
        global_capacity=3,
        tenant_capacities={"small": 1, "large": 2},
    )
    held_tenant = asyncio.create_task(
        tenant_gateway.call(
            "blocker", "small", "hold", Deadline.after(1.0)
        )
    )
    await tenant_blocker.started.wait()
    tenant_shed = await tenant_gateway.call(
        "other", "small", "work", Deadline.after(1.0)
    )
    assert tenant_shed.status is CallStatus.SHED_TENANT
    other_tenant = await tenant_gateway.call(
        "other", "large", "work", Deadline.after(1.0)
    )
    assert other_tenant.status is CallStatus.SUCCEEDED
    tenant_blocker.release.set()
    await held_tenant

    global_blocker = BlockingDependency()
    global_other = ScriptedDependency((ScriptedStep(value="other"),))
    global_gateway = DependencyGateway(
        {"blocker": global_blocker, "other": global_other},
        {"blocker": _policy(), "other": _policy()},
        global_capacity=1,
        tenant_capacities={"first": 1, "second": 1},
    )
    held_global = asyncio.create_task(
        global_gateway.call(
            "blocker", "first", "hold", Deadline.after(1.0)
        )
    )
    await global_blocker.started.wait()
    globally_shed = await global_gateway.call(
        "other", "second", "work", Deadline.after(1.0)
    )
    assert globally_shed.status is CallStatus.SHED_GLOBAL
    global_blocker.release.set()
    await held_global
    assert global_gateway.global_in_flight == 0

    failing_dependency = ScriptedDependency(
        (ScriptedStep(failure="dependency unavailable"),)
    )
    failing_gateway = DependencyGateway(
        {"failing": failing_dependency},
        {"failing": _policy(initial=2)},
        global_capacity=2,
        tenant_capacities={"pro": 2},
    )
    failed = await failing_gateway.call(
        "failing", "pro", "lookup", Deadline.after(1.0)
    )
    assert failed.status is CallStatus.DEPENDENCY_FAILED
    assert failed.limit_before == 2 and failed.limit_after == 1
    assert failing_dependency.cleaned == 1
    assert failing_gateway.snapshot("failing").in_flight == 0

    timeout_dependency = BlockingDependency()
    timeout_gateway = DependencyGateway(
        {"slow": timeout_dependency},
        {"slow": _policy(initial=2)},
        global_capacity=2,
        tenant_capacities={"pro": 2},
    )
    timed_out = await timeout_gateway.call(
        "slow", "pro", "lookup", Deadline.after(0.003)
    )
    assert timed_out.status is CallStatus.DEADLINE_EXCEEDED
    assert timed_out.limit_after == 1
    assert timeout_dependency.active == 0
    assert timeout_dependency.cleaned == 1
    assert timeout_gateway.snapshot("slow").in_flight == 0
    assert timeout_gateway.global_in_flight == 0

    cancellation_dependency = BlockingDependency()
    cancellation_gateway = DependencyGateway(
        {"slow": cancellation_dependency},
        {"slow": _policy(initial=2)},
        global_capacity=2,
        tenant_capacities={"pro": 2},
    )
    cancelled_task = asyncio.create_task(
        cancellation_gateway.call(
            "slow", "pro", "lookup", Deadline.after(10.0)
        )
    )
    await cancellation_dependency.started.wait()
    limit_before_cancel = cancellation_gateway.snapshot("slow").limit
    cancelled_task.cancel()
    try:
        await cancelled_task
    except asyncio.CancelledError:
        pass
    else:
        raise AssertionError("caller cancellation must propagate")
    assert cancellation_dependency.active == 0
    assert cancellation_dependency.cleaned == 1
    assert cancellation_gateway.snapshot("slow").limit == limit_before_cancel
    assert cancellation_gateway.snapshot("slow").in_flight == 0

    class BuggyDependency:
        async def call(self, operation: str) -> str:
            del operation
            raise AssertionError("unexpected dependency adapter bug")

    buggy_gateway = DependencyGateway(
        {"buggy": BuggyDependency()},
        {"buggy": _policy()},
        global_capacity=1,
        tenant_capacities={"pro": 1},
    )
    try:
        await buggy_gateway.call(
            "buggy", "pro", "work", Deadline.after(1.0)
        )
    except AssertionError as error:
        assert str(error) == "unexpected dependency adapter bug"
    else:
        raise AssertionError("unexpected bugs must propagate")
    assert buggy_gateway.global_in_flight == 0
    assert buggy_gateway.snapshot("buggy").in_flight == 0

    expired = await gateway.call(
        "catalog",
        "free",
        "expired",
        Deadline(asyncio.get_running_loop().time()),
    )
    assert expired.status is CallStatus.DEADLINE_EXCEEDED
    assert not expired.shed

    invalid_factories: tuple[Callable[[], object], ...] = (
        lambda: AdaptivePolicy(initial_limit=0),
        lambda: AdaptivePolicy(
            minimum_limit=2, initial_limit=1, maximum_limit=3
        ),
        lambda: AdaptivePolicy(decrease_ratio=1.0),
        lambda: FixedGate(0),
        lambda: ScriptedDependency(()),
    )
    for invalid_factory in invalid_factories:
        try:
            invalid_factory()
        except (TypeError, ValueError):
            pass
        else:
            raise AssertionError("invalid input must raise a specific error")


async def demo() -> None:
    await run_self_checks()

    dependency = ScriptedDependency(
        (
            ScriptedStep(delay_seconds=0.001, value="first"),
            ScriptedStep(delay_seconds=0.001, value="second"),
            ScriptedStep(delay_seconds=0.030, value="slow"),
        )
    )
    gateway = DependencyGateway(
        {"search": dependency},
        {"search": _policy(initial=2, maximum=4)},
        global_capacity=4,
        tenant_capacities={"demo": 2},
    )
    for number in range(1, 4):
        report = await gateway.call(
            "search", "demo", f"query-{number}", Deadline.after(0.2)
        )
        print(
            f"call={number} status={report.status.value} "
            f"limit={report.limit_before}->{report.limit_after} "
            f"service_ms={report.service_seconds * 1000:.1f}"
        )
    print("Self-checks passed.")


# Solutions / clear guidance
# --------------------------
# 1. Store waiters in one owning scheduler, not one untracked task per request.
#    Remove a cancelled waiter, expire entries against their absolute monotonic
#    deadlines, and grant a released permit to the oldest eligible waiter exactly
#    once. Bound both queue length and maximum age; test cancellation races.
# 2. Give reads and writes separate AdaptiveLimiter instances under the same
#    dependency-wide FixedGate. Acquire dependency-wide capacity first, then the
#    operation-class compartment, and release in reverse order. Writes may need a
#    smaller fixed limit because they consume locks, connections, or replica lag.
# 3. Accumulate compatible samples in a bounded window. Require a minimum count,
#    change at most once per cooldown, and use separate grow and shrink thresholds
#    to avoid oscillation. Reset or warm the controller after a policy deployment.
# 4. Include schema version, bounded dependency and operation class, admission
#    category, configured and observed limits, and safe bucketed timings. Validate
#    exact keys and sizes; exclude tenant IDs, request IDs, URLs, payloads, and
#    arbitrary exception messages.
# 5. Classify response components as required or optional. At a documented pressure
#    threshold, skip optional calls before core work is admitted. Return a typed
#    degraded response and count brownouts separately from failures and shedding.
# 6. Drive arrivals from a deterministic schedule rather than waiting for each
#    completion before generating the next. Inject latency phases, record occupancy
#    and rejection, and assert bounded in-flight work, controlled limit growth,
#    rapid decrease, a cooldown, and stable recovery across repeated runs.


# Expert challenge / mini-project
# --------------------------------
# Build a production-grade admission controller for a multi-tenant async API:
#
# * Combine a global safety ceiling with per-route, per-dependency, and per-tenant
#   bulkheads. Use a bounded tenant allow-list or lifecycle policy so attacker-
#   controlled identifiers cannot create unbounded limiter state.
# * Add a bounded scheduler with FIFO within a priority class, weighted fairness
#   across tenants, absolute deadlines, maximum queue age, and starvation tests.
# * Separate concurrency, rate, retry, and connection-pool budgets. Acquire them in
#   one documented order and prove partial acquisition is rolled back on every path.
# * Calibrate adaptive control from service time, timeout, pool wait, downstream
#   overload signals, and compatible historical windows. Add minimum samples,
#   hysteresis, cooldowns, change caps, cold-start policy, and operator overrides.
# * Brown out optional work before rejecting required work. Define which responses
#   may degrade, make degradation explicit to callers, and never skip authorization,
#   validation, audit, or integrity checks as an overload optimization.
# * Publish Retry-After only when its estimate is meaningful. Ensure clients use
#   bounded jitter and retry budgets so local shedding does not become a retry storm.
# * Instrument admitted, queued, started, shed, degraded, timed out, cancelled,
#   failed, and completed work. Record queue age, service time, occupancy, limits,
#   controller decisions, and pool saturation with bounded-cardinality dimensions.
# * Test burst, sustained overload, one slow dependency, one noisy tenant, priority
#   inversion, cancellation at every await, expired queued work, controller restart,
#   policy rollout, shutdown, and recovery. Prove no permit, waiter, task, or socket
#   leaks and that every accepted request reaches one terminal outcome.
#
# A strong solution treats admission as a control loop rather than a semaphore
# sprinkled around handlers. It bounds memory and amplification, preserves critical
# capacity, makes degraded behavior explicit, and recovers gradually after pressure.


if __name__ == "__main__":
    asyncio.run(demo())
