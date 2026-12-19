"""Day 66: Async service profiling, event-loop lag, and backpressure diagnostics.

Day 24 introduced cooperative tasks, timeouts, and cancellation. Day 38 made
bounded admission explicit. This lesson joins those ideas into an operational
experiment: measure whether delay comes from the event loop, time spent waiting
in a queue, or the service operation itself, then preserve enough evidence to
make a reproducible pass/fail/inconclusive decision.

The example uses only the standard library and opens no sockets or files. Real
timings in ``demo()`` are informational. Deterministic synthetic evidence drives
the policy self-checks so results do not depend on a particular machine.

Learning goals
--------------
1. Distinguish event-loop lag, queue wait, service time, and end-to-end latency.
2. Sample loop responsiveness against absolute deadlines without accumulating drift.
3. Build a bounded async worker service with explicit overload outcomes.
4. Preserve raw timing samples instead of reporting only averages.
5. Use percentiles, queue utilization, and rejection rate as complementary signals.
6. Separate loop blocking from downstream saturation and recognize both together.
7. Build three-state diagnostic gates with minimum evidence requirements.

Teaching notes
--------------
- Event-loop lag is the delay between when a callback should have run and when it
  actually ran. Large lag often means blocking code, CPU-heavy coroutine work,
  excessive ready callbacks, long garbage-collection pauses, or host contention.
- Queue wait measures time after admission but before a worker starts. Service time
  begins only when a worker owns the job. End-to-end latency is their sum here.
  Without this decomposition, adding workers can hide the wrong bottleneck.
- Use the loop's monotonic clock for durations. Wall time can jump during clock
  synchronization and belongs in human timestamps, not latency arithmetic.
- Schedule heartbeat deadlines from the original timeline. Setting each next
  deadline to "now + interval" hides accumulated stalls and creates coordinated
  omission in the diagnostic stream.
- A semaphore bounds simultaneous operations but does not bound waiting tasks. A
  bounded queue and fixed workers cap both running and buffered work.
- Rejection is not automatically a bug. It may be the safest overload contract.
  Measure it, return it explicitly, and make callers retry only when policy allows.
- A full queue, rising queue waits, and low loop lag usually indicate capacity or
  downstream saturation. High loop lag with a mostly empty queue suggests blocking
  inside the process. Both signals can be high during compounded overload.
- Percentiles need sample counts and raw evidence. A p99 from three observations is
  not credible. This lesson returns INCONCLUSIVE when evidence is insufficient.
- Profilers and debug mode add overhead. Compare equivalent runs, record Python and
  workload versions, warm up first, and do not repeatedly rerun until noise passes.
- Diagnostics are production data. Keep job IDs bounded, exclude payloads and
  secrets, limit cardinality, and apply access and retention controls.

Practice exercises
------------------
1. Add age-based admission that rejects a job whose deadline cannot survive the
   current queue, without using a wall-clock timestamp.
2. Add fixed histograms for loop lag, queue wait, and service time. Preserve exact
   overflow counts and never use job IDs as metric labels.
3. Add a per-route evidence view while retaining a bounded global raw-sample budget.
4. Add an immediate shutdown mode that reports every accepted but unstarted job.
5. Run the workload in a fresh subprocess and correlate lag with CPU and peak RSS.
6. Compare a blocking handler with ``asyncio.to_thread`` and a process-pool version.

Solutions and an expert mini-project appear after the runnable example.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass
from enum import Enum
import math
import time


Clock = Callable[[], float]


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


def _finite_non_negative(value: float, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be a number")
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(f"{field} must be finite and non-negative")
    return number


def _clean_identifier(value: str, field: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be text")
    cleaned = " ".join(value.split())
    if not cleaned:
        raise ValueError(f"{field} must not be empty")
    if len(cleaned) > 96:
        raise ValueError(f"{field} must be at most 96 characters")
    return cleaned


def percentile(values: Sequence[float], percent: float) -> float:
    """Return a linearly interpolated percentile from finite observations."""
    if not values:
        raise ValueError("values must not be empty")
    checked = tuple(_finite_non_negative(value, "observation") for value in values)
    requested = _finite_non_negative(percent, "percent")
    if requested > 100.0:
        raise ValueError("percent must not exceed 100")
    ordered = sorted(checked)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * requested / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


@dataclass(frozen=True, slots=True)
class LoopLagSample:
    """One heartbeat observation on the event loop's monotonic timeline."""

    scheduled_at: float
    observed_at: float

    def __post_init__(self) -> None:
        scheduled = _finite_non_negative(self.scheduled_at, "scheduled_at")
        observed = _finite_non_negative(self.observed_at, "observed_at")
        if observed < scheduled:
            raise ValueError("observed_at must not precede scheduled_at")

    @property
    def lag_seconds(self) -> float:
        return self.observed_at - self.scheduled_at


class WorkOutcome(str, Enum):
    SUCCEEDED = "succeeded"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class WorkSample:
    """Sanitized lifecycle timings for one accepted and completed job."""

    job_id: str
    enqueued_at: float
    started_at: float
    finished_at: float
    outcome: WorkOutcome

    def __post_init__(self) -> None:
        object.__setattr__(self, "job_id", _clean_identifier(self.job_id, "job_id"))
        enqueued = _finite_non_negative(self.enqueued_at, "enqueued_at")
        started = _finite_non_negative(self.started_at, "started_at")
        finished = _finite_non_negative(self.finished_at, "finished_at")
        if not enqueued <= started <= finished:
            raise ValueError("job timestamps must be monotonic")
        if not isinstance(self.outcome, WorkOutcome):
            raise TypeError("outcome must be WorkOutcome")

    @property
    def queue_wait_seconds(self) -> float:
        return self.started_at - self.enqueued_at

    @property
    def service_seconds(self) -> float:
        return self.finished_at - self.started_at

    @property
    def end_to_end_seconds(self) -> float:
        return self.finished_at - self.enqueued_at


@dataclass(frozen=True, slots=True)
class AsyncServiceEvidence:
    """Raw, post-drain evidence from one versioned workload run."""

    workload: str
    queue_capacity: int
    max_queue_depth: int
    accepted: int
    rejected: int
    loop_lag: tuple[LoopLagSample, ...]
    work: tuple[WorkSample, ...]

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "workload", _clean_identifier(self.workload, "workload")
        )
        capacity = _positive_int(self.queue_capacity, "queue_capacity")
        depth = _non_negative_int(self.max_queue_depth, "max_queue_depth")
        accepted = _non_negative_int(self.accepted, "accepted")
        _non_negative_int(self.rejected, "rejected")
        if depth > capacity:
            raise ValueError("max_queue_depth must not exceed queue_capacity")
        if accepted != len(self.work):
            raise ValueError("post-drain accepted count must equal completed samples")
        identifiers = tuple(sample.job_id for sample in self.work)
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("completed job IDs must be unique")

    @property
    def queue_utilization(self) -> float:
        return self.max_queue_depth / self.queue_capacity

    @property
    def rejection_rate(self) -> float:
        attempts = self.accepted + self.rejected
        return self.rejected / attempts if attempts else 0.0

    @property
    def p99_loop_lag_ms(self) -> float:
        return 1_000.0 * percentile(
            tuple(sample.lag_seconds for sample in self.loop_lag), 99.0
        )

    @property
    def p95_queue_wait_ms(self) -> float:
        return 1_000.0 * percentile(
            tuple(sample.queue_wait_seconds for sample in self.work), 95.0
        )

    @property
    def p95_service_ms(self) -> float:
        return 1_000.0 * percentile(
            tuple(sample.service_seconds for sample in self.work), 95.0
        )


class DiagnosticStatus(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    INCONCLUSIVE = "inconclusive"


class BottleneckHint(str, Enum):
    HEALTHY = "healthy"
    LOOP_BLOCKED = "loop-blocked"
    SATURATED = "saturated"
    COMPOUNDED = "compounded"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class DiagnosticPolicy:
    minimum_lag_samples: int = 20
    minimum_completed_jobs: int = 20
    max_p99_loop_lag_ms: float = 20.0
    max_p95_queue_wait_ms: float = 100.0
    max_queue_utilization: float = 0.90
    max_rejection_rate: float = 0.01

    def __post_init__(self) -> None:
        _positive_int(self.minimum_lag_samples, "minimum_lag_samples")
        _positive_int(self.minimum_completed_jobs, "minimum_completed_jobs")
        _finite_non_negative(self.max_p99_loop_lag_ms, "max_p99_loop_lag_ms")
        _finite_non_negative(self.max_p95_queue_wait_ms, "max_p95_queue_wait_ms")
        utilization = _finite_non_negative(
            self.max_queue_utilization, "max_queue_utilization"
        )
        rejection = _finite_non_negative(
            self.max_rejection_rate, "max_rejection_rate"
        )
        if utilization > 1.0 or rejection > 1.0:
            raise ValueError("utilization and rejection budgets must not exceed 1")


@dataclass(frozen=True, slots=True)
class DiagnosticDecision:
    status: DiagnosticStatus
    hint: BottleneckHint
    reasons: tuple[str, ...]
    p99_loop_lag_ms: float | None
    p95_queue_wait_ms: float | None
    queue_utilization: float
    rejection_rate: float


def _exceeds_budget(value: float, budget: float) -> bool:
    """Compare measured floats without failing an exact decimal boundary."""
    return value > budget and not math.isclose(
        value,
        budget,
        rel_tol=1e-12,
        abs_tol=1e-12,
    )


def evaluate_async_service(
    evidence: AsyncServiceEvidence,
    policy: DiagnosticPolicy = DiagnosticPolicy(),
) -> DiagnosticDecision:
    """Classify async responsiveness with explicit minimum evidence."""
    enough_lag = len(evidence.loop_lag) >= policy.minimum_lag_samples
    enough_work = len(evidence.work) >= policy.minimum_completed_jobs
    if not enough_lag or not enough_work:
        missing: list[str] = []
        if not enough_lag:
            missing.append("too few loop-lag samples")
        if not enough_work:
            missing.append("too few completed jobs")
        return DiagnosticDecision(
            DiagnosticStatus.INCONCLUSIVE,
            BottleneckHint.UNKNOWN,
            tuple(missing),
            None,
            None,
            evidence.queue_utilization,
            evidence.rejection_rate,
        )

    lag = evidence.p99_loop_lag_ms
    queue_wait = evidence.p95_queue_wait_ms
    loop_breach = _exceeds_budget(lag, policy.max_p99_loop_lag_ms)
    pressure_reasons: list[str] = []
    if _exceeds_budget(queue_wait, policy.max_p95_queue_wait_ms):
        pressure_reasons.append("p95 queue wait exceeds budget")
    if _exceeds_budget(
        evidence.queue_utilization, policy.max_queue_utilization
    ):
        pressure_reasons.append("queue utilization exceeds budget")
    if _exceeds_budget(evidence.rejection_rate, policy.max_rejection_rate):
        pressure_reasons.append("admission rejection rate exceeds budget")
    pressure_breach = bool(pressure_reasons)

    reasons: list[str] = []
    if loop_breach:
        reasons.append("p99 event-loop lag exceeds budget")
    reasons.extend(pressure_reasons)
    if not reasons:
        reasons.append("loop lag and backpressure signals remain within budget")

    if loop_breach and pressure_breach:
        hint = BottleneckHint.COMPOUNDED
    elif loop_breach:
        hint = BottleneckHint.LOOP_BLOCKED
    elif pressure_breach:
        hint = BottleneckHint.SATURATED
    else:
        hint = BottleneckHint.HEALTHY
    status = DiagnosticStatus.PASS if hint is BottleneckHint.HEALTHY else DiagnosticStatus.FAIL
    return DiagnosticDecision(
        status,
        hint,
        tuple(reasons),
        lag,
        queue_wait,
        evidence.queue_utilization,
        evidence.rejection_rate,
    )


class LoopLagMonitor:
    """Cooperative heartbeat sampler with absolute, drift-resistant deadlines."""

    def __init__(self, interval_seconds: float = 0.01, *, max_samples: int = 10_000):
        interval = _finite_non_negative(interval_seconds, "interval_seconds")
        if interval == 0.0:
            raise ValueError("interval_seconds must be positive")
        self._interval = interval
        self._max_samples = _positive_int(max_samples, "max_samples")
        self._samples: list[LoopLagSample] = []
        self._task: asyncio.Task[None] | None = None
        self._stopped = False

    def start(self) -> None:
        if self._task is not None:
            raise RuntimeError("monitor has already started")
        if self._stopped:
            raise RuntimeError("a stopped monitor cannot be restarted")
        self._task = asyncio.create_task(self._run(), name="day66-loop-lag-monitor")

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._interval
        while len(self._samples) < self._max_samples:
            await asyncio.sleep(max(0.0, deadline - loop.time()))
            observed = loop.time()
            self._samples.append(LoopLagSample(deadline, observed))
            deadline += self._interval

    async def stop(self) -> tuple[LoopLagSample, ...]:
        if self._task is None:
            raise RuntimeError("monitor has not started")
        if self._stopped:
            raise RuntimeError("monitor has already stopped")
        self._stopped = True
        self._task.cancel()
        try:
            await self._task
        except asyncio.CancelledError:
            pass
        return tuple(self._samples)


@dataclass(frozen=True, slots=True)
class ServiceJob:
    job_id: str
    payload: object = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "job_id", _clean_identifier(self.job_id, "job_id"))


class Admission(str, Enum):
    ACCEPTED = "accepted"
    OVERLOADED = "overloaded"
    CLOSED = "closed"


@dataclass(frozen=True, slots=True)
class AdmissionResult:
    job_id: str
    outcome: Admission

    @property
    def accepted(self) -> bool:
        return self.outcome is Admission.ACCEPTED


@dataclass(frozen=True, slots=True)
class _QueuedJob:
    sequence: int
    job: ServiceJob
    enqueued_at: float


AsyncHandler = Callable[[ServiceJob], Awaitable[object]]
_STOP = object()


class BoundedAsyncService:
    """Fixed async workers plus a bounded, non-blocking admission queue."""

    def __init__(
        self,
        handler: AsyncHandler,
        *,
        workers: int = 2,
        queue_capacity: int = 16,
        clock: Clock | None = None,
    ) -> None:
        if not callable(handler):
            raise TypeError("handler must be callable")
        self._handler = handler
        self._worker_count = _positive_int(workers, "workers")
        self._capacity = _positive_int(queue_capacity, "queue_capacity")
        if clock is not None and not callable(clock):
            raise TypeError("clock must be callable or None")
        self._clock = clock
        self._queue: asyncio.Queue[object] = asyncio.Queue(maxsize=self._capacity)
        self._workers: list[asyncio.Task[None]] = []
        self._samples: list[tuple[int, WorkSample]] = []
        self._seen_ids: set[str] = set()
        self._accepted = 0
        self._rejected = 0
        self._max_depth = 0
        self._started = False
        self._closed = False

    def _now(self) -> float:
        value = self._clock() if self._clock is not None else asyncio.get_running_loop().time()
        return _finite_non_negative(value, "clock result")

    def start(self) -> None:
        if self._started:
            raise RuntimeError("service has already started")
        if self._closed:
            raise RuntimeError("closed service cannot start")
        self._started = True
        self._workers = [
            asyncio.create_task(self._worker(index), name=f"day66-worker-{index}")
            for index in range(1, self._worker_count + 1)
        ]

    def submit(self, job: ServiceJob) -> AdmissionResult:
        if not isinstance(job, ServiceJob):
            raise TypeError("job must be ServiceJob")
        if not self._started:
            raise RuntimeError("service has not started")
        if self._closed:
            return AdmissionResult(job.job_id, Admission.CLOSED)
        if job.job_id in self._seen_ids:
            raise ValueError(f"duplicate job_id: {job.job_id}")
        queued = _QueuedJob(self._accepted, job, self._now())
        try:
            self._queue.put_nowait(queued)
        except asyncio.QueueFull:
            self._rejected += 1
            return AdmissionResult(job.job_id, Admission.OVERLOADED)
        self._seen_ids.add(job.job_id)
        self._accepted += 1
        self._max_depth = max(self._max_depth, self._queue.qsize())
        return AdmissionResult(job.job_id, Admission.ACCEPTED)

    async def _worker(self, worker_number: int) -> None:
        del worker_number
        while True:
            item = await self._queue.get()
            try:
                if item is _STOP:
                    return
                if not isinstance(item, _QueuedJob):
                    raise AssertionError("queue contained an unknown item")
                started = self._now()
                outcome = WorkOutcome.SUCCEEDED
                try:
                    await self._handler(item.job)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    outcome = WorkOutcome.FAILED
                finished = self._now()
                self._samples.append(
                    (
                        item.sequence,
                        WorkSample(
                            item.job.job_id,
                            item.enqueued_at,
                            started,
                            finished,
                            outcome,
                        ),
                    )
                )
            finally:
                self._queue.task_done()

    async def close(
        self,
        workload: str,
        loop_lag: Iterable[LoopLagSample] = (),
    ) -> AsyncServiceEvidence:
        if not self._started:
            raise RuntimeError("service has not started")
        if self._closed:
            raise RuntimeError("service has already closed")
        self._closed = True
        try:
            await self._queue.join()
            for _ in self._workers:
                await self._queue.put(_STOP)
            await asyncio.gather(*self._workers)
        except asyncio.CancelledError:
            for worker in self._workers:
                worker.cancel()
            await asyncio.gather(*self._workers, return_exceptions=True)
            raise
        ordered = tuple(sample for _, sample in sorted(self._samples))
        return AsyncServiceEvidence(
            workload=workload,
            queue_capacity=self._capacity,
            max_queue_depth=self._max_depth,
            accepted=self._accepted,
            rejected=self._rejected,
            loop_lag=tuple(loop_lag),
            work=ordered,
        )


def synthetic_evidence(
    *,
    lag_ms: Sequence[float],
    queue_wait_ms: Sequence[float],
    service_ms: float = 5.0,
    capacity: int = 10,
    max_depth: int = 2,
    rejected: int = 0,
) -> AsyncServiceEvidence:
    """Build deterministic measurements for diagnostic policy tests."""
    service = _finite_non_negative(service_ms, "service_ms") / 1_000.0
    lag = tuple(
        LoopLagSample(index, index + _finite_non_negative(value, "lag_ms") / 1_000.0)
        for index, value in enumerate(lag_ms)
    )
    work = tuple(
        WorkSample(
            f"job-{index}",
            float(index),
            float(index) + _finite_non_negative(value, "queue_wait_ms") / 1_000.0,
            float(index) + _finite_non_negative(value, "queue_wait_ms") / 1_000.0 + service,
            WorkOutcome.SUCCEEDED,
        )
        for index, value in enumerate(queue_wait_ms)
    )
    return AsyncServiceEvidence(
        "synthetic-async-service-v1",
        capacity,
        max_depth,
        len(work),
        rejected,
        lag,
        work,
    )


async def run_self_checks() -> None:
    """Validate timing decomposition, all gate hints, and bounded admission."""
    assert percentile((0.0, 10.0), 95.0) == 9.5
    sample = WorkSample("sample", 1.0, 1.025, 1.075, WorkOutcome.SUCCEEDED)
    assert math.isclose(sample.queue_wait_seconds, 0.025)
    assert math.isclose(sample.service_seconds, 0.05)
    assert math.isclose(sample.end_to_end_seconds, 0.075)

    policy = DiagnosticPolicy(
        minimum_lag_samples=5,
        minimum_completed_jobs=5,
        max_p99_loop_lag_ms=20.0,
        max_p95_queue_wait_ms=50.0,
        max_queue_utilization=0.8,
        max_rejection_rate=0.05,
    )
    healthy = synthetic_evidence(
        lag_ms=(1, 2, 1, 3, 2), queue_wait_ms=(2, 3, 4, 3, 2)
    )
    blocked = synthetic_evidence(
        lag_ms=(30, 35, 40, 45, 50), queue_wait_ms=(2, 3, 4, 3, 2)
    )
    saturated = synthetic_evidence(
        lag_ms=(1, 2, 1, 3, 2),
        queue_wait_ms=(80, 90, 100, 110, 120),
        max_depth=10,
        rejected=2,
    )
    compounded = synthetic_evidence(
        lag_ms=(30, 35, 40, 45, 50),
        queue_wait_ms=(80, 90, 100, 110, 120),
        max_depth=10,
        rejected=2,
    )
    exact_boundary = synthetic_evidence(
        lag_ms=(20,) * 5,
        queue_wait_ms=(50,) * 5,
        capacity=10,
        max_depth=8,
    )
    short = synthetic_evidence(lag_ms=(1, 2), queue_wait_ms=(1, 2))
    assert evaluate_async_service(healthy, policy).hint is BottleneckHint.HEALTHY
    assert evaluate_async_service(blocked, policy).hint is BottleneckHint.LOOP_BLOCKED
    assert evaluate_async_service(saturated, policy).hint is BottleneckHint.SATURATED
    assert evaluate_async_service(compounded, policy).hint is BottleneckHint.COMPOUNDED
    assert evaluate_async_service(exact_boundary, policy).status is DiagnosticStatus.PASS
    assert evaluate_async_service(short, policy).status is DiagnosticStatus.INCONCLUSIVE

    started = asyncio.Event()
    release = asyncio.Event()

    async def controlled_handler(job: ServiceJob) -> None:
        started.set()
        if job.job_id == "running":
            await release.wait()
        if job.job_id == "bad":
            raise RuntimeError("simulated failure")

    service = BoundedAsyncService(controlled_handler, workers=1, queue_capacity=1)
    service.start()
    assert service.submit(ServiceJob("running")).accepted
    await asyncio.wait_for(started.wait(), timeout=1.0)
    assert service.submit(ServiceJob("bad")).accepted
    assert service.submit(ServiceJob("overflow")).outcome is Admission.OVERLOADED
    release.set()
    evidence = await asyncio.wait_for(service.close("controlled-v1"), timeout=1.0)
    assert evidence.accepted == 2
    assert evidence.rejected == 1
    assert evidence.max_queue_depth == 1
    assert tuple(sample.outcome for sample in evidence.work) == (
        WorkOutcome.SUCCEEDED,
        WorkOutcome.FAILED,
    )
    assert service.submit(ServiceJob("late")).outcome is Admission.CLOSED

    monitor = LoopLagMonitor(0.001, max_samples=20)
    monitor.start()
    await asyncio.sleep(0.005)
    lag_samples = await monitor.stop()
    assert lag_samples
    assert all(item.lag_seconds >= 0.0 for item in lag_samples)

    invalid_calls: tuple[Callable[[], object], ...] = (
        lambda: percentile((), 50),
        lambda: percentile((1.0,), 101),
        lambda: LoopLagSample(2.0, 1.0),
        lambda: WorkSample("x", 2.0, 1.0, 3.0, WorkOutcome.SUCCEEDED),
        lambda: DiagnosticPolicy(max_rejection_rate=1.1),
        lambda: BoundedAsyncService(controlled_handler, workers=0),
        lambda: ServiceJob(""),
    )
    for invalid_call in invalid_calls:
        try:
            invalid_call()
        except (TypeError, ValueError, RuntimeError):
            pass
        else:
            raise AssertionError("invalid input must raise a specific error")


async def demo() -> None:
    await run_self_checks()

    async def simulated_io(job: ServiceJob) -> None:
        delay = float(job.payload)
        await asyncio.sleep(delay)

    monitor = LoopLagMonitor(0.002, max_samples=200)
    monitor.start()
    service = BoundedAsyncService(simulated_io, workers=2, queue_capacity=3)
    service.start()

    first = (
        service.submit(ServiceJob("request-1", 0.006)),
        service.submit(ServiceJob("request-2", 0.006)),
    )
    await asyncio.sleep(0)  # Let workers own the first two jobs.
    burst = tuple(
        service.submit(ServiceJob(f"request-{index}", 0.004))
        for index in range(3, 7)
    )

    # Deliberate anti-pattern for the demonstration: it should appear as loop lag.
    time.sleep(0.008)
    evidence_without_lag = await service.close("demo-burst-v1")
    lag = await monitor.stop()
    evidence = AsyncServiceEvidence(
        evidence_without_lag.workload,
        evidence_without_lag.queue_capacity,
        evidence_without_lag.max_queue_depth,
        evidence_without_lag.accepted,
        evidence_without_lag.rejected,
        lag,
        evidence_without_lag.work,
    )
    decision = evaluate_async_service(
        evidence,
        DiagnosticPolicy(
            minimum_lag_samples=3,
            minimum_completed_jobs=5,
            max_p99_loop_lag_ms=5.0,
            max_p95_queue_wait_ms=20.0,
            max_queue_utilization=0.8,
            max_rejection_rate=0.0,
        ),
    )

    admissions = first + burst
    print("Admission:", [result.outcome.value for result in admissions])
    print(
        "Latency:",
        f"lag p99={evidence.p99_loop_lag_ms:.2f} ms,",
        f"queue p95={evidence.p95_queue_wait_ms:.2f} ms,",
        f"service p95={evidence.p95_service_ms:.2f} ms",
    )
    print(
        "Pressure:",
        f"queue={evidence.queue_utilization:.0%},",
        f"rejected={evidence.rejection_rate:.0%}",
    )
    print(f"Diagnostic: {decision.status.value} ({decision.hint.value})")
    print("Self-checks passed.")


# Solutions / clear guidance
# --------------------------
# 1. Give each job a monotonic deadline and estimate its earliest start from queue
#    depth, worker count, and a conservative service-time percentile. Reject when
#    the estimate exceeds the deadline, but label the estimate as a policy decision,
#    not a promise. Test exact boundaries and stale jobs.
# 2. Validate sorted finite bucket boundaries. Store one count per bucket plus an
#    overflow count and total. Export cumulative counts only at the boundary. Use
#    route templates, outcome classes, and workload versions as bounded dimensions.
# 3. Keep a fixed-size reservoir or deterministic ring per approved route and one
#    global view. Count dropped samples. Reject arbitrary route labels and preserve
#    aggregate admission counts even when raw timing samples are evicted.
# 4. Close ingress, cancel workers, drain the queue with task_done for every get,
#    and return immutable discarded records. Distinguish running jobs from queued
#    jobs; cancellation cannot undo an external side effect already committed.
# 5. Run equivalent warmups and workloads in fresh processes. Record source,
#    interpreter, dependencies, CPU quota, lag, queue timings, CPU, RSS, and exit
#    status. Treat incompatible environments or crashed probes as inconclusive.
# 6. ``to_thread`` protects loop responsiveness but does not stop a running thread
#    when its awaiter is cancelled. A process can provide parallelism and stronger
#    isolation, but serialization and process startup add cost. Measure all three.


# Expert challenge / mini-project
# --------------------------------
# Build an async performance laboratory for a production-style API worker:
#
# * Define versioned workload phases: initialize, warm up, steady load, burst,
#   overload, recovery, and graceful shutdown. Preserve arrival timestamps rather
#   than generating the next request only after the previous one completes.
# * Instrument loop lag, queue depth and oldest age, admission outcomes, active
#   workers, queue wait, service time, end-to-end latency, timeouts, cancellations,
#   retries, failures, CPU, RSS, garbage collection, and downstream pool occupancy.
# * Correlate signals by bounded route and workload identifiers. Keep request IDs in
#   sampled traces only; never put them, user IDs, raw URLs, or payloads in metrics.
# * Compare blocking code, cooperative async code, threads, and processes. Inject a
#   clock and controlled handlers for deterministic lifecycle tests; use real clocks
#   only for integration experiments.
# * Add global and per-tenant admission, fairness, deadlines, retry budgets, and load
#   shedding. Prove that overload remains memory-bounded and that high-priority work
#   cannot starve the rest indefinitely.
# * Test cancellation during queue wait, handler execution, result publication, and
#   shutdown. Prove every accepted job reaches a terminal outcome and every queue get
#   has one matching task_done call.
# * Build regression gates with minimum samples, absolute budgets, confidence or
#   resampling intervals, environment compatibility, and explicit inconclusive
#   results. Preserve raw evidence and never discard failed attempts silently.
# * Produce a machine-readable report and a concise human diagnosis that distinguishes
#   loop blocking, service saturation, downstream exhaustion, coordinated omission,
#   and probe failure. Include exact reproduction metadata and safe artifact handling.
#
# A strong solution separates workload generation, admission, execution, sampling,
# policy, and reporting. It stays bounded under overload and explains uncertainty
# instead of reducing every performance problem to a single average latency.


if __name__ == "__main__":
    asyncio.run(demo())
