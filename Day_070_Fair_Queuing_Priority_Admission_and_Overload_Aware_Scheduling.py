"""Day 70: Fair queuing, priority admission, and overload-aware scheduling.

Day 69 rejected excess work immediately. Short queues can still be useful when a
service must absorb a small burst, but a queue needs explicit fairness, priority,
deadlines, and memory bounds. This lesson builds those policies around leases for
scarce async capacity; the admitted caller performs the actual operation.

Learning goals
--------------
1. Bound global and per-tenant waiting work before overload consumes memory.
2. Reserve queue space for critical work without creating an unbounded bypass.
3. Schedule priorities by configured shares so urgent work overtakes but does not
   starve interactive or batch traffic forever.
4. Schedule tenants by configured shares while preserving FIFO order in each lane.
5. Expire stale work before it consumes a permit.
6. Clean up queued and just-granted work during timeout and caller cancellation.
7. Release every capacity lease exactly once and expose bounded scheduler evidence.

Teaching notes
--------------
- Fairness is a policy, not a property of ``asyncio.Semaphore``. A semaphore bounds
  concurrency but does not define which waiter should run next.
- Strict priority can starve lower classes. This example uses a weighted cycle:
  priorities receive configured service opportunities, so critical work overtakes
  other work while every nonzero class eventually receives an opportunity.
- Tenant weights express relative service shares, not guaranteed latency. A weight
  of two gives twice as many turns as a weight of one when both tenants remain busy.
- FIFO is local to a tenant and priority lane. Global FIFO would let one noisy tenant
  place thousands of jobs ahead of everyone else and defeat isolation.
- Admission priority and service priority are separate decisions. Reserved queue
  slots protect critical bursts at admission; weighted scheduling controls dispatch.
- A queue moves work through time but cannot create capacity. Bound total depth,
  per-tenant depth, and maximum queue age. Shed explicitly when any bound is reached.
- Deadlines use the event loop's monotonic clock. Expired requests are removed before
  dispatch, so scarce permits are never spent on work that is already useless.
- Cancellation can race with a grant. The losing path must either remove the waiter
  or release the newly granted lease; otherwise capacity silently leaks.
- This implementation mutates scheduler state only between ``await`` points on one
  event loop. Production code that crosses threads needs explicit synchronization.
- The expanded weighted cycles are intentionally small and validated. Large weights
  should use deficit round robin or virtual finish times instead of large arrays.
- Keep telemetry dimensions bounded. Priority, admission outcome, and an allow-listed
  tenant class are safe; request IDs, arbitrary tenant IDs, and payloads are not.

The runnable example requires Python 3.11+ for ``asyncio.timeout_at``. It uses only
the standard library, performs no network access, and writes no files.

Practice exercises
------------------
1. Add priority aging that promotes a long-waiting batch request by one class while
   preserving a hard cap on how far it may move.
2. Replace expanded tenant cycles with deficit round robin and variable job costs.
3. Add per-tenant in-flight limits as well as per-tenant queue limits.
4. Estimate ``Retry-After`` from bounded queue/service evidence and return it only
   when the estimate is stable enough to be useful.
5. Add a versioned, bounded-cardinality snapshot suitable for metrics export.
6. Build a deterministic overload test with noisy tenants, cancellations, deadline
   expiry, priority inversion attempts, and gradual recovery.

Solutions and an expert mini-project appear after the runnable example.
"""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
import math
from types import MappingProxyType
from typing import Final


MAX_CYCLE_SIZE: Final = 128


def _positive_int(value: int, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be an integer")
    if value <= 0:
        raise ValueError(f"{field} must be positive")
    return value


def _non_negative_int(value: int, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be an integer")
    if value < 0:
        raise ValueError(f"{field} must not be negative")
    return value


def _finite_positive(value: float, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be a number")
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{field} must be finite and positive")
    return number


def _clean_identifier(value: str, field: str, *, limit: int = 96) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be text")
    cleaned = " ".join(value.split())
    if not cleaned:
        raise ValueError(f"{field} must not be empty")
    if len(cleaned) > limit:
        raise ValueError(f"{field} must be at most {limit} characters")
    return cleaned


class Priority(str, Enum):
    CRITICAL = "critical"
    INTERACTIVE = "interactive"
    BATCH = "batch"


class AdmissionStatus(str, Enum):
    ADMITTED = "admitted"
    SHED_QUEUE_FULL = "shed_queue_full"
    SHED_TENANT_LIMIT = "shed_tenant_limit"
    SHED_PRIORITY_RESERVE = "shed_priority_reserve"
    DEADLINE_EXCEEDED = "deadline_exceeded"
    CLOSED = "closed"


@dataclass(frozen=True, slots=True)
class Deadline:
    """An absolute expiry on the event loop's monotonic timeline."""

    expires_at: float

    def __post_init__(self) -> None:
        if isinstance(self.expires_at, bool) or not isinstance(
            self.expires_at, (int, float)
        ):
            raise TypeError("expires_at must be a number")
        value = float(self.expires_at)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError("expires_at must be finite and non-negative")
        object.__setattr__(self, "expires_at", value)

    @classmethod
    def after(cls, seconds: float) -> "Deadline":
        duration = _finite_positive(seconds, "seconds")
        return cls(asyncio.get_running_loop().time() + duration)


def _validated_weights(
    values: Mapping[object, int],
    allowed: tuple[object, ...],
    field: str,
) -> dict[object, int]:
    if not isinstance(values, Mapping):
        raise TypeError(f"{field} must be a mapping")
    if set(values) != set(allowed):
        expected = ", ".join(str(item) for item in allowed)
        raise ValueError(f"{field} must define exactly: {expected}")
    checked: dict[object, int] = {}
    for key in allowed:
        checked[key] = _positive_int(values[key], f"{field}[{key!r}]")
    if sum(checked.values()) > MAX_CYCLE_SIZE:
        raise ValueError(f"{field} expands beyond {MAX_CYCLE_SIZE} turns")
    return checked


@dataclass(frozen=True, slots=True)
class SchedulerPolicy:
    capacity: int
    max_queued: int
    max_queued_per_tenant: int
    reserved_critical_slots: int
    max_queue_age_seconds: float
    tenant_weights: Mapping[str, int]
    priority_weights: Mapping[Priority, int]

    def __post_init__(self) -> None:
        capacity = _positive_int(self.capacity, "capacity")
        maximum = _positive_int(self.max_queued, "max_queued")
        per_tenant = _positive_int(
            self.max_queued_per_tenant, "max_queued_per_tenant"
        )
        reserved = _non_negative_int(
            self.reserved_critical_slots, "reserved_critical_slots"
        )
        maximum_age = _finite_positive(
            self.max_queue_age_seconds, "max_queue_age_seconds"
        )
        if reserved >= maximum:
            raise ValueError("reserved_critical_slots must be less than max_queued")
        if not self.tenant_weights:
            raise ValueError("tenant_weights must not be empty")

        tenants: dict[str, int] = {}
        for raw_tenant, raw_weight in self.tenant_weights.items():
            tenant = _clean_identifier(raw_tenant, "tenant")
            if tenant in tenants:
                raise ValueError(f"duplicate normalized tenant: {tenant}")
            tenants[tenant] = _positive_int(
                raw_weight, f"tenant_weights[{tenant!r}]"
            )
        if sum(tenants.values()) > MAX_CYCLE_SIZE:
            raise ValueError(
                f"tenant_weights expands beyond {MAX_CYCLE_SIZE} turns"
            )

        priorities = _validated_weights(
            self.priority_weights,
            tuple(Priority),
            "priority_weights",
        )
        object.__setattr__(self, "capacity", capacity)
        object.__setattr__(self, "max_queued", maximum)
        object.__setattr__(self, "max_queued_per_tenant", per_tenant)
        object.__setattr__(self, "reserved_critical_slots", reserved)
        object.__setattr__(self, "max_queue_age_seconds", maximum_age)
        object.__setattr__(self, "tenant_weights", MappingProxyType(tenants))
        object.__setattr__(
            self, "priority_weights", MappingProxyType(priorities)
        )


@dataclass(frozen=True, slots=True)
class SchedulerSnapshot:
    capacity: int
    active: int
    queued: int
    queued_by_priority: tuple[tuple[str, int], ...]
    closed: bool


@dataclass(slots=True)
class _Waiter:
    ticket: int
    tenant: str
    priority: Priority
    enqueued_at: float
    expires_at: float
    future: asyncio.Future["Admission"]
    queued: bool = True


class CapacityLease:
    """Proof that one scheduler capacity slot belongs to this caller."""

    __slots__ = ("_owner", "ticket", "tenant", "priority", "_released")

    def __init__(
        self,
        owner: "FairScheduler",
        ticket: int,
        tenant: str,
        priority: Priority,
    ) -> None:
        self._owner = owner
        self.ticket = ticket
        self.tenant = tenant
        self.priority = priority
        self._released = False

    @property
    def released(self) -> bool:
        return self._released

    def release(self) -> None:
        if self._released:
            raise ValueError("lease was already released")
        self._owner._release(self)
        self._released = True

    async def __aenter__(self) -> "CapacityLease":
        if self._released:
            raise ValueError("cannot enter a released lease")
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        del exc_info
        self.release()


@dataclass(frozen=True, slots=True)
class Admission:
    status: AdmissionStatus
    tenant: str
    priority: Priority
    queue_wait_seconds: float = 0.0
    sequence: int | None = None
    lease: CapacityLease | None = None

    @property
    def admitted(self) -> bool:
        return self.status is AdmissionStatus.ADMITTED


class FairScheduler:
    """Bounded weighted scheduler intended for exactly one asyncio event loop."""

    def __init__(self, policy: SchedulerPolicy) -> None:
        if not isinstance(policy, SchedulerPolicy):
            raise TypeError("policy must be a SchedulerPolicy")
        self._policy = policy
        self._loop = asyncio.get_running_loop()
        self._tenant_cycle = tuple(
            tenant
            for tenant, weight in policy.tenant_weights.items()
            for _ in range(weight)
        )
        self._priority_cycle = tuple(
            priority
            for priority in Priority
            for _ in range(policy.priority_weights[priority])
        )
        self._queues: dict[Priority, dict[str, deque[_Waiter]]] = {
            priority: {
                tenant: deque() for tenant in policy.tenant_weights
            }
            for priority in Priority
        }
        self._priority_cursor = 0
        self._tenant_cursors = {priority: 0 for priority in Priority}
        self._queued_by_tenant = {
            tenant: 0 for tenant in policy.tenant_weights
        }
        self._queued = 0
        self._next_ticket = 1
        self._next_sequence = 1
        self._active: dict[int, CapacityLease] = {}
        self._closed = False

    @property
    def snapshot(self) -> SchedulerSnapshot:
        return SchedulerSnapshot(
            capacity=self._policy.capacity,
            active=len(self._active),
            queued=self._queued,
            queued_by_priority=tuple(
                (
                    priority.value,
                    sum(
                        len(lane)
                        for lane in self._queues[priority].values()
                    ),
                )
                for priority in Priority
            ),
            closed=self._closed,
        )

    async def request(
        self,
        tenant: str,
        priority: Priority,
        deadline: Deadline,
    ) -> Admission:
        """Wait for a fair capacity lease or return one explicit refusal."""
        tenant_name = _clean_identifier(tenant, "tenant")
        if tenant_name not in self._queued_by_tenant:
            raise ValueError(f"unknown tenant: {tenant_name}")
        if not isinstance(priority, Priority):
            raise TypeError("priority must be a Priority")
        if not isinstance(deadline, Deadline):
            raise TypeError("deadline must be a Deadline")

        now = self._loop.time()
        if deadline.expires_at <= now:
            return self._decision(
                AdmissionStatus.DEADLINE_EXCEEDED, tenant_name, priority
            )
        if self._closed:
            return self._decision(AdmissionStatus.CLOSED, tenant_name, priority)

        refusal = self._refusal(tenant_name, priority)
        if refusal is not None:
            return self._decision(refusal, tenant_name, priority)

        expires_at = min(
            deadline.expires_at,
            now + self._policy.max_queue_age_seconds,
        )
        future: asyncio.Future[Admission] = self._loop.create_future()
        waiter = _Waiter(
            ticket=self._next_ticket,
            tenant=tenant_name,
            priority=priority,
            enqueued_at=now,
            expires_at=expires_at,
            future=future,
        )
        self._next_ticket += 1
        self._queues[priority][tenant_name].append(waiter)
        self._queued_by_tenant[tenant_name] += 1
        self._queued += 1
        self._dispatch()

        try:
            async with asyncio.timeout_at(expires_at):
                return await asyncio.shield(future)
        except TimeoutError:
            admission = self._withdraw_or_recover_grant(waiter)
            if admission is not None and admission.lease is not None:
                admission.lease.release()
            return self._decision(
                AdmissionStatus.DEADLINE_EXCEEDED, tenant_name, priority
            )
        except asyncio.CancelledError:
            admission = self._withdraw_or_recover_grant(waiter)
            if admission is not None and admission.lease is not None:
                admission.lease.release()
            raise

    def close(self) -> None:
        """Stop admission and return CLOSED to every request still queued."""
        if self._closed:
            return
        self._closed = True
        for priority in Priority:
            for tenant, lane in self._queues[priority].items():
                while lane:
                    waiter = lane.popleft()
                    if not waiter.queued:
                        continue
                    self._mark_dequeued(waiter)
                    if not waiter.future.done():
                        waiter.future.set_result(
                            self._decision(
                                AdmissionStatus.CLOSED,
                                tenant,
                                priority,
                            )
                        )

    def _decision(
        self,
        status: AdmissionStatus,
        tenant: str,
        priority: Priority,
        *,
        queue_wait_seconds: float = 0.0,
        sequence: int | None = None,
        lease: CapacityLease | None = None,
    ) -> Admission:
        return Admission(
            status=status,
            tenant=tenant,
            priority=priority,
            queue_wait_seconds=max(0.0, queue_wait_seconds),
            sequence=sequence,
            lease=lease,
        )

    def _refusal(
        self, tenant: str, priority: Priority
    ) -> AdmissionStatus | None:
        if self._queued >= self._policy.max_queued:
            return AdmissionStatus.SHED_QUEUE_FULL
        if (
            self._queued_by_tenant[tenant]
            >= self._policy.max_queued_per_tenant
        ):
            return AdmissionStatus.SHED_TENANT_LIMIT
        general_limit = (
            self._policy.max_queued
            - self._policy.reserved_critical_slots
        )
        if priority is not Priority.CRITICAL and self._queued >= general_limit:
            return AdmissionStatus.SHED_PRIORITY_RESERVE
        return None

    def _withdraw_or_recover_grant(
        self, waiter: _Waiter
    ) -> Admission | None:
        if waiter.queued:
            lane = self._queues[waiter.priority][waiter.tenant]
            try:
                lane.remove(waiter)
            except ValueError:
                pass
            else:
                self._mark_dequeued(waiter)
                self._dispatch()
                return None
        if waiter.future.done() and not waiter.future.cancelled():
            return waiter.future.result()
        return None

    def _mark_dequeued(self, waiter: _Waiter) -> None:
        if not waiter.queued:
            raise AssertionError("waiter was already removed")
        waiter.queued = False
        self._queued -= 1
        self._queued_by_tenant[waiter.tenant] -= 1
        if self._queued < 0 or self._queued_by_tenant[waiter.tenant] < 0:
            raise AssertionError("queue accounting became negative")

    def _expire_waiters(self) -> None:
        now = self._loop.time()
        for priority in Priority:
            for tenant, lane in self._queues[priority].items():
                if not lane:
                    continue
                survivors: deque[_Waiter] = deque()
                while lane:
                    waiter = lane.popleft()
                    if waiter.expires_at <= now:
                        self._mark_dequeued(waiter)
                        if not waiter.future.done():
                            waiter.future.set_result(
                                self._decision(
                                    AdmissionStatus.DEADLINE_EXCEEDED,
                                    tenant,
                                    priority,
                                )
                            )
                    else:
                        survivors.append(waiter)
                lane.extend(survivors)

    def _choose_priority(self) -> Priority | None:
        for _ in range(len(self._priority_cycle)):
            index = self._priority_cursor % len(self._priority_cycle)
            priority = self._priority_cycle[index]
            self._priority_cursor = (index + 1) % len(self._priority_cycle)
            if any(self._queues[priority][tenant] for tenant in self._tenant_cycle):
                return priority
        return None

    def _choose_waiter(self, priority: Priority) -> _Waiter | None:
        cursor = self._tenant_cursors[priority]
        for _ in range(len(self._tenant_cycle)):
            index = cursor % len(self._tenant_cycle)
            tenant = self._tenant_cycle[index]
            cursor = (index + 1) % len(self._tenant_cycle)
            lane = self._queues[priority][tenant]
            if lane:
                self._tenant_cursors[priority] = cursor
                return lane.popleft()
        self._tenant_cursors[priority] = cursor
        return None

    def _dispatch(self) -> None:
        self._expire_waiters()
        while len(self._active) < self._policy.capacity and self._queued:
            priority = self._choose_priority()
            if priority is None:
                raise AssertionError("queued work exists but no lane is selectable")
            waiter = self._choose_waiter(priority)
            if waiter is None:
                raise AssertionError("selected priority has no waiter")
            self._mark_dequeued(waiter)
            if waiter.future.done():
                continue
            lease = CapacityLease(
                self,
                waiter.ticket,
                waiter.tenant,
                waiter.priority,
            )
            self._active[lease.ticket] = lease
            sequence = self._next_sequence
            self._next_sequence += 1
            waiter.future.set_result(
                self._decision(
                    AdmissionStatus.ADMITTED,
                    waiter.tenant,
                    waiter.priority,
                    queue_wait_seconds=self._loop.time() - waiter.enqueued_at,
                    sequence=sequence,
                    lease=lease,
                )
            )

    def _release(self, lease: CapacityLease) -> None:
        if not isinstance(lease, CapacityLease) or lease._owner is not self:
            raise ValueError("lease does not belong to this scheduler")
        active = self._active.get(lease.ticket)
        if active is not lease:
            raise ValueError("lease is unknown or was already released")
        del self._active[lease.ticket]
        self._dispatch()


def _policy(
    *,
    capacity: int = 1,
    max_queued: int = 12,
    per_tenant: int = 8,
    reserved: int = 2,
    tenants: Mapping[str, int] | None = None,
    priorities: Mapping[Priority, int] | None = None,
) -> SchedulerPolicy:
    return SchedulerPolicy(
        capacity=capacity,
        max_queued=max_queued,
        max_queued_per_tenant=per_tenant,
        reserved_critical_slots=reserved,
        max_queue_age_seconds=2.0,
        tenant_weights=(
            {"pro": 2, "free": 1} if tenants is None else tenants
        ),
        priority_weights=(
            {
            Priority.CRITICAL: 4,
            Priority.INTERACTIVE: 2,
            Priority.BATCH: 1,
            }
            if priorities is None
            else priorities
        ),
    )


async def _queued_request(
    scheduler: FairScheduler,
    tenant: str,
    priority: Priority,
) -> asyncio.Task[Admission]:
    task = asyncio.create_task(
        scheduler.request(tenant, priority, Deadline.after(1.0))
    )
    await asyncio.sleep(0)
    return task


def _release_admission(admission: Admission) -> None:
    assert admission.admitted and admission.lease is not None
    admission.lease.release()


async def run_self_checks() -> None:
    scheduler = FairScheduler(_policy(capacity=2))
    first = await scheduler.request(
        "pro", Priority.INTERACTIVE, Deadline.after(1.0)
    )
    second = await scheduler.request(
        "free", Priority.BATCH, Deadline.after(1.0)
    )
    assert first.admitted and second.admitted
    assert first.sequence == 1 and second.sequence == 2
    assert scheduler.snapshot.active == 2
    _release_admission(first)
    _release_admission(second)
    assert scheduler.snapshot.active == 0

    reserved_scheduler = FairScheduler(
        _policy(
            max_queued=4,
            per_tenant=4,
            reserved=1,
            tenants={"one": 1},
        )
    )
    held = await reserved_scheduler.request(
        "one", Priority.BATCH, Deadline.after(1.0)
    )
    general = [
        await _queued_request(
            reserved_scheduler, "one", Priority.INTERACTIVE
        )
        for _ in range(3)
    ]
    refused_general = await reserved_scheduler.request(
        "one", Priority.BATCH, Deadline.after(1.0)
    )
    assert refused_general.status is AdmissionStatus.SHED_PRIORITY_RESERVE
    critical = await _queued_request(
        reserved_scheduler, "one", Priority.CRITICAL
    )
    refused_critical = await reserved_scheduler.request(
        "one", Priority.CRITICAL, Deadline.after(1.0)
    )
    assert refused_critical.status is AdmissionStatus.SHED_QUEUE_FULL
    assert reserved_scheduler.snapshot.queued == 4
    reserved_scheduler.close()
    for task in general:
        assert (await task).status is AdmissionStatus.CLOSED
    assert (await critical).status is AdmissionStatus.CLOSED
    _release_admission(held)

    tenant_limited = FairScheduler(
        _policy(
            max_queued=5,
            per_tenant=1,
            reserved=1,
            tenants={"noisy": 1, "quiet": 1},
        )
    )
    held = await tenant_limited.request(
        "quiet", Priority.BATCH, Deadline.after(1.0)
    )
    noisy_waiter = await _queued_request(
        tenant_limited, "noisy", Priority.INTERACTIVE
    )
    noisy_refusal = await tenant_limited.request(
        "noisy", Priority.CRITICAL, Deadline.after(1.0)
    )
    assert noisy_refusal.status is AdmissionStatus.SHED_TENANT_LIMIT
    tenant_limited.close()
    assert (await noisy_waiter).status is AdmissionStatus.CLOSED
    _release_admission(held)

    tenant_fair = FairScheduler(
        _policy(
            max_queued=8,
            per_tenant=6,
            reserved=1,
            tenants={"gold": 2, "free": 1},
            priorities={priority: 1 for priority in Priority},
        )
    )
    held = await tenant_fair.request(
        "free", Priority.BATCH, Deadline.after(1.0)
    )
    gold_one = await _queued_request(
        tenant_fair, "gold", Priority.INTERACTIVE
    )
    gold_two = await _queued_request(
        tenant_fair, "gold", Priority.INTERACTIVE
    )
    free_one = await _queued_request(
        tenant_fair, "free", Priority.INTERACTIVE
    )
    gold_three = await _queued_request(
        tenant_fair, "gold", Priority.INTERACTIVE
    )
    free_two = await _queued_request(
        tenant_fair, "free", Priority.INTERACTIVE
    )
    _release_admission(held)
    tenant_order: list[str] = []
    for task in (gold_one, gold_two, free_one, gold_three, free_two):
        admission = await task
        tenant_order.append(admission.tenant)
        _release_admission(admission)
    assert tenant_order == ["gold", "gold", "free", "gold", "free"]

    priority_fair = FairScheduler(
        _policy(
            max_queued=8,
            per_tenant=8,
            reserved=1,
            tenants={"one": 1},
            priorities={
                Priority.CRITICAL: 2,
                Priority.INTERACTIVE: 1,
                Priority.BATCH: 1,
            },
        )
    )
    held = await priority_fair.request(
        "one", Priority.BATCH, Deadline.after(1.0)
    )
    critical_one = await _queued_request(
        priority_fair, "one", Priority.CRITICAL
    )
    critical_two = await _queued_request(
        priority_fair, "one", Priority.CRITICAL
    )
    interactive = await _queued_request(
        priority_fair, "one", Priority.INTERACTIVE
    )
    batch = await _queued_request(priority_fair, "one", Priority.BATCH)
    _release_admission(held)
    priority_order: list[Priority] = []
    for task in (critical_one, critical_two, interactive, batch):
        admission = await task
        priority_order.append(admission.priority)
        _release_admission(admission)
    assert priority_order == [
        Priority.CRITICAL,
        Priority.CRITICAL,
        Priority.INTERACTIVE,
        Priority.BATCH,
    ]

    cancellation_scheduler = FairScheduler(
        _policy(tenants={"one": 1})
    )
    held = await cancellation_scheduler.request(
        "one", Priority.CRITICAL, Deadline.after(1.0)
    )
    cancelled = await _queued_request(
        cancellation_scheduler, "one", Priority.INTERACTIVE
    )
    assert cancellation_scheduler.snapshot.queued == 1
    cancelled.cancel()
    try:
        await cancelled
    except asyncio.CancelledError:
        pass
    else:
        raise AssertionError("caller cancellation must propagate")
    assert cancellation_scheduler.snapshot.queued == 0
    assert cancellation_scheduler.snapshot.active == 1
    _release_admission(held)
    assert cancellation_scheduler.snapshot.active == 0

    grant_race_scheduler = FairScheduler(_policy(tenants={"one": 1}))
    held = await grant_race_scheduler.request(
        "one", Priority.CRITICAL, Deadline.after(1.0)
    )
    cancelled_after_grant = await _queued_request(
        grant_race_scheduler, "one", Priority.INTERACTIVE
    )
    _release_admission(held)
    assert grant_race_scheduler.snapshot.active == 1
    cancelled_after_grant.cancel()
    try:
        await cancelled_after_grant
    except asyncio.CancelledError:
        pass
    else:
        raise AssertionError("cancellation after a grant must propagate")
    assert grant_race_scheduler.snapshot.active == 0
    assert grant_race_scheduler.snapshot.queued == 0

    expiry_scheduler = FairScheduler(_policy(tenants={"one": 1}))
    held = await expiry_scheduler.request(
        "one", Priority.CRITICAL, Deadline.after(1.0)
    )
    expired = await expiry_scheduler.request(
        "one", Priority.BATCH, Deadline.after(0.002)
    )
    assert expired.status is AdmissionStatus.DEADLINE_EXCEEDED
    assert expiry_scheduler.snapshot.queued == 0
    _release_admission(held)

    context_scheduler = FairScheduler(_policy(tenants={"one": 1}))
    contextual = await context_scheduler.request(
        "one", Priority.INTERACTIVE, Deadline.after(1.0)
    )
    assert contextual.lease is not None
    async with contextual.lease:
        assert context_scheduler.snapshot.active == 1
    assert context_scheduler.snapshot.active == 0
    try:
        contextual.lease.release()
    except ValueError:
        pass
    else:
        raise AssertionError("a lease must be released exactly once")
    context_scheduler.close()
    closed = await context_scheduler.request(
        "one", Priority.CRITICAL, Deadline.after(1.0)
    )
    assert closed.status is AdmissionStatus.CLOSED

    invalid_factories = (
        lambda: _policy(capacity=0),
        lambda: _policy(max_queued=2, reserved=2),
        lambda: _policy(per_tenant=0),
        lambda: _policy(tenants={}),
        lambda: _policy(priorities={Priority.CRITICAL: 1}),
        lambda: Deadline(float("inf")),
    )
    for factory in invalid_factories:
        try:
            factory()
        except (TypeError, ValueError):
            pass
        else:
            raise AssertionError("invalid input must raise a specific error")


async def demo() -> None:
    await run_self_checks()
    scheduler = FairScheduler(_policy(capacity=1))
    held = await scheduler.request(
        "free", Priority.BATCH, Deadline.after(1.0)
    )
    critical_task = await _queued_request(
        scheduler, "pro", Priority.CRITICAL
    )
    batch_task = await _queued_request(scheduler, "free", Priority.BATCH)
    print(
        f"before release: active={scheduler.snapshot.active} "
        f"queued={scheduler.snapshot.queued}"
    )
    _release_admission(held)
    for task in (critical_task, batch_task):
        admission = await task
        print(
            f"dispatch={admission.sequence} tenant={admission.tenant} "
            f"priority={admission.priority.value} "
            f"wait_ms={admission.queue_wait_seconds * 1000:.2f}"
        )
        _release_admission(admission)
    print("Self-checks passed.")


# Solutions / clear guidance
# --------------------------
# 1. Record an immutable base priority and an enqueue time. During selection, derive
#    an effective priority from bounded age thresholds; never mutate a request upward
#    without a cap. Test that critical work still leads and old batch work progresses.
# 2. Keep a deficit per tenant. Add its quantum when visited, dispatch jobs while the
#    deficit covers their validated cost, then carry the remainder to the next round.
#    Bound costs and deficits, remove inactive tenants, and test ratios over long runs.
# 3. Track active counts per tenant beside the global active map. A lane is eligible
#    only below both limits. Release global and tenant accounting atomically before
#    dispatching again; test cancellation and double release at both levels.
# 4. Use a bounded rolling window of compatible service times and current depth. Emit
#    a clamped estimate only after minimum evidence and attach uncertainty metadata.
#    Never promise a time from queue depth alone or encourage synchronized retries.
# 5. Include a schema version, lifecycle, capacity, active count, bounded queue depth,
#    counts by known priority and tenant class, and cumulative admission outcomes.
#    Exclude ticket numbers, request IDs, payloads, and arbitrary tenant strings.
# 6. Drive arrivals from an absolute synthetic timeline. Assert queue/active bounds,
#    configured long-run shares, local FIFO, deadline removal, cancellation cleanup,
#    explicit shedding, lower-class progress, and a zero-leak recovery state.


# Expert challenge / mini-project
# --------------------------------
# Build a production admission and scheduling layer for a multi-tenant async API:
#
# * Combine global, route, tenant, dependency, and operation-class budgets. Document
#   one acquisition order and roll back every partially acquired resource on failure.
# * Implement deficit round robin or start-time fair queuing with bounded job costs.
#   Preserve FIFO within a lane and prove long-run share error stays within a bound.
# * Separate critical, interactive, and batch classes. Reserve admission capacity,
#   age lower classes safely, and prevent attacker-controlled priority escalation.
# * Carry absolute deadlines through queueing and execution. Reject stale work before
#   it starts, distinguish timeout from overload, and propagate cancellation safely.
# * Add brownout levels that remove optional work before required work is shed. Never
#   skip authentication, authorization, validation, auditing, or integrity checks.
# * Keep tenant state bounded with an allow-list or explicit lifecycle. Do not create
#   permanent queues, metrics, or limiter objects from arbitrary caller identifiers.
# * Publish bounded-cardinality evidence for admissions, queue age, service time,
#   share error, starvation alarms, cancellations, expiry, and every shedding reason.
# * Test bursts, sustained overload, slow dependencies, noisy tenants, priority
#   inversion, cancellation at every await, shutdown, policy rollout, and recovery.
#   Prove all accepted work reaches one terminal state and no waiter or permit leaks.
#
# A strong solution treats fairness, urgency, deadlines, and overload as separate
# policy dimensions. It keeps every dimension bounded, makes refusals observable,
# and demonstrates progress and cleanup with deterministic invariants.


if __name__ == "__main__":
    asyncio.run(demo())
