"""Day 65: Memory leak forensics, allocation tracing, and lifetime gates.

Day 64 treated runtime benchmarks as experiments. Memory investigations need the
same discipline: reproduce a stable workload, distinguish temporary peaks from
retained growth, compare allocation snapshots, verify ownership, and make a
pass/fail/inconclusive decision from preserved evidence.

This lesson uses only the standard library. Real ``tracemalloc`` measurements in
``demo()`` are informational; deterministic synthetic series drive self-checks so
the lesson does not depend on a particular interpreter build or machine.

Learning goals
--------------
1. Separate resident memory, Python-traced allocations, peaks, and retained bytes.
2. Compare ``tracemalloc`` snapshots and preserve actionable allocation tracebacks.
3. Use garbage collection as a diagnostic control, not as a production repair.
4. Recognize strong-reference retention, unbounded caches, and missing cleanup.
5. Express ownership with context managers, ``ExitStack``, and weak references.
6. Measure repeated lifecycle batches and estimate robust retained-growth slopes.
7. Build pass, fail, and inconclusive gates with explicit resource budgets.

Teaching notes
--------------
- A leak is unwanted retained reachability or an unreleased external resource.
  High memory alone is not proof. A bounded cache may plateau; a small object can
  leak file descriptors; allocator arenas may keep process RSS after objects die.
- ``tracemalloc`` observes allocations made through Python's traced allocators. It
  does not measure every native library allocation or process RSS. Use operating-
  system metrics and native profilers when the suspected bytes live outside it.
- Take the baseline after imports, initialization, and warmup. Otherwise one-time
  caches and lazy setup look like leaks. Repeat the same lifecycle many times.
- Compare snapshots by traceback when possible. A filename and line identify where
  memory was allocated, not necessarily which owner incorrectly retained it.
- Force ``gc.collect()`` in a controlled probe to reduce cycle-collection timing
  noise. Do not add repeated collection to production as a substitute for fixing
  ownership. Reference counting already reclaims most unreachable CPython objects.
- Positive snapshot differences are clues, not verdicts. Preserve negative deltas,
  workload identity, interpreter version, sample positions, and raw measurements.
- Cleanup must work on success, exceptions, cancellation, and partial acquisition.
  Context managers and ``ExitStack`` make those paths explicit and testable.
- Weak references are appropriate for observers and metadata that must not own the
  target. They are not a universal cache policy; values can disappear at any time.
- A regression gate needs an absolute retained-byte budget and a growth-rate budget.
  A single noisy endpoint is weak evidence. Borderline results are inconclusive.

Practice exercises
------------------
1. Add a filename allow-list to ``trace_allocation_growth`` without hiding totals.
2. Serialize ``LifetimeSeries`` as strict, versioned JSON with an environment hash.
3. Add a warmup-plateau detector that reports when measurement began too early.
4. Extend ``ResourceLedger`` to track acquisition tracebacks and resource kinds.
5. Add a weak callback registry that supports functions and bound methods safely.
6. Run probes in fresh subprocesses and compare both traced bytes and peak RSS.

Solutions and an expert mini-project appear after the runnable example.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from enum import Enum
import gc
import io
import math
import statistics
import tracemalloc
import weakref


def _strict_non_negative_int(value: int, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be an integer")
    if value < 0:
        raise ValueError(f"{field_name} must not be negative")
    return value


def _positive_int(value: int, field_name: str) -> int:
    checked = _strict_non_negative_int(value, field_name)
    if checked == 0:
        raise ValueError(f"{field_name} must be positive")
    return checked


def _finite_non_negative(value: float, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be a number")
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(f"{field_name} must be finite and non-negative")
    return number


@dataclass(frozen=True, slots=True)
class AllocationDelta:
    """One positive retained-allocation clue from a snapshot comparison."""

    traceback: tuple[str, ...]
    size_diff_bytes: int
    count_diff: int

    def __post_init__(self) -> None:
        if not self.traceback or any(not frame.strip() for frame in self.traceback):
            raise ValueError("traceback must contain non-empty frames")
        _positive_int(self.size_diff_bytes, "size_diff_bytes")
        if isinstance(self.count_diff, bool) or not isinstance(self.count_diff, int):
            raise TypeError("count_diff must be an integer")


@dataclass(frozen=True, slots=True)
class AllocationReport:
    """Snapshot evidence including totals that a top-N view would otherwise hide."""

    iterations: int
    net_size_diff_bytes: int
    net_count_diff: int
    positive_size_diff_bytes: int
    positive_count_diff: int
    top_positive: tuple[AllocationDelta, ...]

    def __post_init__(self) -> None:
        _positive_int(self.iterations, "iterations")
        if isinstance(self.net_size_diff_bytes, bool) or not isinstance(
            self.net_size_diff_bytes, int
        ):
            raise TypeError("net_size_diff_bytes must be an integer")
        if isinstance(self.net_count_diff, bool) or not isinstance(
            self.net_count_diff, int
        ):
            raise TypeError("net_count_diff must be an integer")
        _strict_non_negative_int(
            self.positive_size_diff_bytes, "positive_size_diff_bytes"
        )
        _strict_non_negative_int(self.positive_count_diff, "positive_count_diff")


def _format_traceback(traceback: tracemalloc.Traceback) -> tuple[str, ...]:
    return tuple(
        f"{frame.filename}:{frame.lineno}"
        for frame in traceback
    )


def trace_allocation_growth(
    action: Callable[[], object],
    *,
    warmups: int = 3,
    iterations: int = 20,
    traceback_frames: int = 10,
    top: int = 8,
) -> AllocationReport:
    """Compare post-GC snapshots around a repeated, already-warmed workload."""
    if not callable(action):
        raise TypeError("action must be callable")
    warmup_count = _strict_non_negative_int(warmups, "warmups")
    iteration_count = _positive_int(iterations, "iterations")
    frame_count = _positive_int(traceback_frames, "traceback_frames")
    top_count = _positive_int(top, "top")

    tracing_was_active = tracemalloc.is_tracing()
    if not tracing_was_active:
        tracemalloc.start(frame_count)
    try:
        for _ in range(warmup_count):
            action()
        gc.collect()
        before = tracemalloc.take_snapshot()
        for _ in range(iteration_count):
            action()
        gc.collect()
        after = tracemalloc.take_snapshot()
    finally:
        if not tracing_was_active:
            tracemalloc.stop()

    differences = after.compare_to(before, "traceback")
    positives = [
        item
        for item in differences
        if item.size_diff > 0
    ]
    clues = tuple(
        AllocationDelta(
            traceback=_format_traceback(item.traceback),
            size_diff_bytes=item.size_diff,
            count_diff=item.count_diff,
        )
        for item in positives[:top_count]
    )
    return AllocationReport(
        iterations=iteration_count,
        net_size_diff_bytes=sum(item.size_diff for item in differences),
        net_count_diff=sum(item.count_diff for item in differences),
        positive_size_diff_bytes=sum(item.size_diff for item in positives),
        positive_count_diff=sum(max(item.count_diff, 0) for item in differences),
        top_positive=clues,
    )


@dataclass(slots=True)
class ResourceLedger:
    """Small test double that exposes external-resource ownership mistakes."""

    _live: set[str] = field(default_factory=set)
    acquired: int = 0
    released: int = 0

    def acquire(self, resource_id: str) -> None:
        if not isinstance(resource_id, str) or not resource_id.strip():
            raise ValueError("resource_id must not be empty")
        if resource_id in self._live:
            raise RuntimeError(f"resource already live: {resource_id}")
        self._live.add(resource_id)
        self.acquired += 1

    def release(self, resource_id: str) -> None:
        if resource_id not in self._live:
            raise RuntimeError(f"resource is not live: {resource_id}")
        self._live.remove(resource_id)
        self.released += 1

    @property
    def live_count(self) -> int:
        return len(self._live)

    @property
    def live_ids(self) -> frozenset[str]:
        return frozenset(self._live)


@contextmanager
def managed_buffer(
    ledger: ResourceLedger, resource_id: str
) -> Iterator[io.BytesIO]:
    """Acquire and release a buffer even when its user raises an exception."""
    ledger.acquire(resource_id)
    buffer = io.BytesIO()
    try:
        yield buffer
    finally:
        buffer.close()
        ledger.release(resource_id)


def process_buffers(
    payloads: Sequence[bytes], *, fail_at: int | None = None
) -> tuple[int, ResourceLedger]:
    """Demonstrate partial-acquisition safety with a dynamic ExitStack."""
    if fail_at is not None:
        _strict_non_negative_int(fail_at, "fail_at")
    ledger = ResourceLedger()
    total = 0
    with ExitStack() as stack:
        buffers: list[io.BytesIO] = []
        for index, payload in enumerate(payloads):
            if not isinstance(payload, bytes):
                raise TypeError("payloads must contain bytes")
            buffer = stack.enter_context(managed_buffer(ledger, f"buffer-{index}"))
            buffer.write(payload)
            buffers.append(buffer)
            if fail_at == index:
                raise RuntimeError("injected processing failure")
        total = sum(len(buffer.getvalue()) for buffer in buffers)
    return total, ledger


class Listener:
    """Weak-referenceable owner used to demonstrate observer lifetimes."""

    def __init__(self, name: str) -> None:
        self.name = name

    def handle(self, message: str) -> str:
        return f"{self.name}:{message}"


class WeakMethodRegistry:
    """Observer registry that does not accidentally own listener instances."""

    def __init__(self) -> None:
        self._listeners: list[weakref.WeakMethod[Callable[[str], str]]] = []

    def subscribe(self, callback: Callable[[str], str]) -> None:
        if getattr(callback, "__self__", None) is None:
            raise TypeError("this teaching registry accepts bound methods only")
        self._listeners.append(weakref.WeakMethod(callback))

    def publish(self, message: str) -> tuple[str, ...]:
        results: list[str] = []
        survivors: list[weakref.WeakMethod[Callable[[str], str]]] = []
        for reference in self._listeners:
            callback = reference()
            if callback is not None:
                survivors.append(reference)
                results.append(callback(message))
        self._listeners = survivors
        return tuple(results)

    @property
    def subscription_count(self) -> int:
        return len(self._listeners)


@dataclass(frozen=True, slots=True)
class LifetimeSample:
    """Post-collection observation after a fixed number of lifecycle batches."""

    batch: int
    current_bytes: int
    peak_bytes: int
    live_resources: int = 0

    def __post_init__(self) -> None:
        _strict_non_negative_int(self.batch, "batch")
        current = _strict_non_negative_int(self.current_bytes, "current_bytes")
        peak = _strict_non_negative_int(self.peak_bytes, "peak_bytes")
        _strict_non_negative_int(self.live_resources, "live_resources")
        if peak < current:
            raise ValueError("peak_bytes must be at least current_bytes")


@dataclass(frozen=True, slots=True)
class LifetimeSeries:
    """Raw lifecycle evidence; sample zero is the post-warmup baseline."""

    workload: str
    operations_per_batch: int
    samples: tuple[LifetimeSample, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.workload, str) or not self.workload.strip():
            raise ValueError("workload must not be empty")
        _positive_int(self.operations_per_batch, "operations_per_batch")
        if len(self.samples) < 3:
            raise ValueError("at least three samples are required")
        batches = tuple(sample.batch for sample in self.samples)
        if batches[0] != 0 or any(left >= right for left, right in zip(batches, batches[1:])):
            raise ValueError("samples must start at batch zero and increase")

    @property
    def retained_growth_bytes(self) -> int:
        return self.samples[-1].current_bytes - self.samples[0].current_bytes

    @property
    def max_live_resources(self) -> int:
        return max(sample.live_resources for sample in self.samples)


def run_lifetime_probe(
    workload: str,
    action: Callable[[], object],
    *,
    operations_per_batch: int = 10,
    measured_batches: int = 8,
    warmup_batches: int = 2,
    live_resources: Callable[[], int] = lambda: 0,
) -> LifetimeSeries:
    """Measure retained traced bytes after repeated, collected lifecycle batches."""
    if not isinstance(workload, str) or not workload.strip():
        raise ValueError("workload must not be empty")
    if not callable(action) or not callable(live_resources):
        raise TypeError("action and live_resources must be callable")
    operations = _positive_int(operations_per_batch, "operations_per_batch")
    batches = _positive_int(measured_batches, "measured_batches")
    if batches < 2:
        raise ValueError("measured_batches must be at least two")
    warmups = _strict_non_negative_int(warmup_batches, "warmup_batches")

    tracing_was_active = tracemalloc.is_tracing()
    if not tracing_was_active:
        tracemalloc.start(10)
    try:
        for _ in range(warmups * operations):
            action()
        gc.collect()
        tracemalloc.reset_peak()
        current, peak = tracemalloc.get_traced_memory()
        samples = [LifetimeSample(0, current, peak, live_resources())]
        for batch in range(1, batches + 1):
            for _ in range(operations):
                action()
            gc.collect()
            current, peak = tracemalloc.get_traced_memory()
            samples.append(LifetimeSample(batch, current, peak, live_resources()))
    finally:
        if not tracing_was_active:
            tracemalloc.stop()

    return LifetimeSeries(workload.strip(), operations, tuple(samples))


def robust_slope(points: Sequence[tuple[int, int]]) -> float:
    """Return the Theil-Sen median pairwise slope for distinct x positions."""
    if len(points) < 2:
        raise ValueError("at least two points are required")
    normalized: list[tuple[int, int]] = []
    for x, y in points:
        if isinstance(x, bool) or not isinstance(x, int):
            raise TypeError("x positions must be integers")
        if isinstance(y, bool) or not isinstance(y, int):
            raise TypeError("y values must be integers")
        normalized.append((x, y))
    if len({x for x, _ in normalized}) != len(normalized):
        raise ValueError("x positions must be distinct")
    slopes = [
        (right_y - left_y) / (right_x - left_x)
        for index, (left_x, left_y) in enumerate(normalized)
        for right_x, right_y in normalized[index + 1 :]
    ]
    return float(statistics.median(slopes))


class GateStatus(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True, slots=True)
class LifetimePolicy:
    max_retained_growth_bytes: int = 32_768
    max_slope_bytes_per_batch: float = 2_048.0
    max_live_resources: int = 0
    minimum_batches: int = 5

    def __post_init__(self) -> None:
        _strict_non_negative_int(
            self.max_retained_growth_bytes, "max_retained_growth_bytes"
        )
        _finite_non_negative(
            self.max_slope_bytes_per_batch, "max_slope_bytes_per_batch"
        )
        _strict_non_negative_int(self.max_live_resources, "max_live_resources")
        _positive_int(self.minimum_batches, "minimum_batches")


@dataclass(frozen=True, slots=True)
class LifetimeDecision:
    status: GateStatus
    reason: str
    retained_growth_bytes: int
    slope_bytes_per_batch: float
    max_live_resources: int


def evaluate_lifetime(
    series: LifetimeSeries, policy: LifetimePolicy = LifetimePolicy()
) -> LifetimeDecision:
    """Apply a three-state retained-memory and resource-lifetime policy."""
    measured_batches = len(series.samples) - 1
    slope = robust_slope(
        tuple((sample.batch, sample.current_bytes) for sample in series.samples)
    )
    growth = series.retained_growth_bytes
    live = series.max_live_resources

    if measured_batches < policy.minimum_batches:
        return LifetimeDecision(
            GateStatus.INCONCLUSIVE,
            "too few measured batches for the configured policy",
            growth,
            slope,
            live,
        )
    if live > policy.max_live_resources:
        return LifetimeDecision(
            GateStatus.FAIL,
            "live external resources exceed the budget",
            growth,
            slope,
            live,
        )

    growth_exceeded = growth > policy.max_retained_growth_bytes
    slope_exceeded = slope > policy.max_slope_bytes_per_batch
    if growth_exceeded and slope_exceeded:
        return LifetimeDecision(
            GateStatus.FAIL,
            "retained growth and robust slope both exceed their budgets",
            growth,
            slope,
            live,
        )
    if not growth_exceeded and not slope_exceeded:
        return LifetimeDecision(
            GateStatus.PASS,
            "retained growth, slope, and live resources remain within budget",
            growth,
            slope,
            live,
        )
    return LifetimeDecision(
        GateStatus.INCONCLUSIVE,
        "endpoint growth and trend evidence disagree",
        growth,
        slope,
        live,
    )


def synthetic_series(
    current_bytes: Sequence[int], *, live_resources: Sequence[int] | None = None
) -> LifetimeSeries:
    """Build deterministic evidence for policy tests and teaching examples."""
    if len(current_bytes) < 3:
        raise ValueError("at least three current-byte values are required")
    resources = live_resources or (0,) * len(current_bytes)
    if len(resources) != len(current_bytes):
        raise ValueError("resource observations must match memory observations")
    samples = tuple(
        LifetimeSample(index, current, max(current, 100_000), resources[index])
        for index, current in enumerate(current_bytes)
    )
    return LifetimeSeries("synthetic-v1", 10, samples)


def run_self_checks() -> None:
    """Validate ownership tools, robust trends, all gate states, and edge cases."""
    total, ledger = process_buffers((b"python", b"memory", b"forensics"))
    assert total == 21
    assert ledger.live_count == 0
    assert ledger.acquired == ledger.released == 3

    failure_ledger = ResourceLedger()
    try:
        with ExitStack() as stack:
            for index in range(3):
                stack.enter_context(managed_buffer(failure_ledger, f"r-{index}"))
                if index == 1:
                    raise RuntimeError("injected")
    except RuntimeError:
        pass
    else:
        raise AssertionError("the injected failure must escape")
    assert failure_ledger.live_count == 0
    assert failure_ledger.acquired == failure_ledger.released == 2

    registry = WeakMethodRegistry()
    listener = Listener("worker")
    registry.subscribe(listener.handle)
    assert registry.publish("ready") == ("worker:ready",)
    reference = weakref.ref(listener)
    del listener
    gc.collect()
    assert reference() is None
    assert registry.publish("later") == ()
    assert registry.subscription_count == 0

    assert robust_slope(((0, 10), (1, 20), (2, 30), (3, 1_000))) == 170.0
    policy = LifetimePolicy(
        max_retained_growth_bytes=20_000,
        max_slope_bytes_per_batch=2_000,
        minimum_batches=5,
    )
    passing = synthetic_series((100_000, 101_000, 100_500, 101_500, 101_000, 102_000))
    failing = synthetic_series((100_000, 105_000, 110_000, 115_000, 120_000, 125_000))
    borderline = synthetic_series((100_000, 100_000, 100_000, 100_000, 100_000, 125_000))
    resource_leak = synthetic_series(
        (100_000,) * 6, live_resources=(0, 0, 1, 1, 2, 2)
    )
    assert evaluate_lifetime(passing, policy).status is GateStatus.PASS
    assert evaluate_lifetime(failing, policy).status is GateStatus.FAIL
    assert evaluate_lifetime(borderline, policy).status is GateStatus.INCONCLUSIVE
    assert evaluate_lifetime(resource_leak, policy).status is GateStatus.FAIL

    short = synthetic_series((100_000, 100_100, 100_200))
    assert evaluate_lifetime(short, policy).status is GateStatus.INCONCLUSIVE

    for invalid_call in (
        lambda: robust_slope(((0, 1),)),
        lambda: robust_slope(((0, 1), (0, 2))),
        lambda: LifetimeSample(0, 2, 1),
        lambda: LifetimePolicy(max_slope_bytes_per_batch=float("nan")),
        lambda: ResourceLedger().acquire(""),
        lambda: synthetic_series((1, 2, 3), live_resources=(0,)),
    ):
        try:
            invalid_call()
        except (TypeError, ValueError, RuntimeError):
            pass
        else:
            raise AssertionError("invalid input must raise a specific error")


def demo() -> None:
    run_self_checks()

    retained: list[bytes] = []

    def intentionally_retaining_action() -> None:
        retained.append(bytes([len(retained) % 251]) * 1_024)

    report = trace_allocation_growth(
        intentionally_retaining_action, warmups=1, iterations=8, top=3
    )
    print(
        "Allocation snapshot:",
        f"net={report.net_size_diff_bytes} bytes,",
        f"positive={report.positive_size_diff_bytes} bytes",
    )
    for clue in report.top_positive:
        print(
            f"  +{clue.size_diff_bytes} bytes; block delta={clue.count_diff:+d}",
            f"at {clue.traceback[-1]}",
        )

    series = run_lifetime_probe(
        "retained-1KiB-payload-v1",
        intentionally_retaining_action,
        operations_per_batch=4,
        measured_batches=6,
        warmup_batches=1,
    )
    decision = evaluate_lifetime(
        series,
        LifetimePolicy(
            max_retained_growth_bytes=8_000,
            max_slope_bytes_per_batch=1_000.0,
            minimum_batches=5,
        ),
    )
    print(f"Lifetime gate: {decision.status.value} — {decision.reason}")
    print(
        f"Retained growth={decision.retained_growth_bytes} bytes;",
        f"slope={decision.slope_bytes_per_batch:.1f} bytes/batch",
    )
    print("Self-checks passed.")


# Solutions / clear guidance
# --------------------------
# 1. Filter only the displayed AllocationDelta entries after computing the complete
#    snapshot totals. Normalize paths and test that an excluded third-party frame
#    cannot make overall retained growth disappear from the report.
# 2. Include a schema version, workload ID, operations per batch, raw samples,
#    interpreter and platform fields, source revision, and UTC timestamp. Require
#    exact keys, reject Booleans as integers, and verify a canonical-content hash.
# 3. Measure warmup batches until several consecutive current-byte observations
#    remain inside an absolute and relative tolerance. Cap warmups; if no plateau is
#    found, return inconclusive instead of discarding inconvenient early samples.
# 4. Store resource kind, stable ID, acquisition time, and traceback. Redact paths
#    or identifiers that may contain secrets. Report all live records at probe end.
# 5. Store weakref.ref for functions and weakref.WeakMethod for bound methods. Keep
#    a strong reference to any finalizer callback that must run, prune dead entries
#    during publication, and test listeners disappearing between lookup and call.
# 6. Start each candidate in an equivalent fresh process. Pin dependencies and
#    workload input, enforce time and memory limits, collect peak RSS externally,
#    return versioned JSON, and distinguish worker failure from a passing result.


# Expert challenge / mini-project
# --------------------------------
# Build a production memory-regression laboratory for a long-running Python worker:
#
# * Define sanitized, versioned lifecycle workloads: initialize, warm, handle a
#   batch, release request state, quiesce background tasks, collect, and sample.
# * Run baseline and candidate revisions in fresh isolated processes with identical
#   interpreter, dependencies, environment, inputs, random seed, and resource limits.
# * Collect traced current/peak bytes, process RSS, file descriptors, threads,
#   asyncio tasks, subprocesses, sockets, and application-owned resource counts.
# * Capture before/after snapshots, traceback-grouped differences, object-type
#   histograms, GC generation counts, uncollectable objects, and weakref sentinels
#   for request-scoped owners that should disappear.
# * Preserve raw time series. Detect warmup plateaus, monotonic trends, step changes,
#   saw-tooth cache behavior, and noisy endpoints. Use absolute and slope budgets;
#   make incompatible or ambiguous experiments inconclusive rather than green.
# * Provide safe heap-inspection hooks that avoid serializing secrets, credentials,
#   request bodies, or arbitrary object reprs. Treat diagnostic artifacts as
#   sensitive data with access controls, retention limits, and audit logs.
# * Inject failures after each acquisition step and prove cleanup on exceptions,
#   cancellation, timeouts, worker restart, and partial initialization. Test the
#   harness with native leaks, bounded caches, reference cycles, immortal globals,
#   finalizer mistakes, descriptor leaks, child-process leaks, and probe crashes.
# * Produce a machine-readable gate plus a human report that ranks clues, explains
#   uncertainty, links the exact workload and source revision, and gives a local
#   reproduction command. Never repeatedly rerun until random noise yields a pass.
#
# A strong solution separates workload orchestration, measurement adapters,
# statistical policy, artifact storage, and reporting. It proves resource ownership
# explicitly and keeps enough evidence for another engineer to reproduce the result.


if __name__ == "__main__":
    demo()
