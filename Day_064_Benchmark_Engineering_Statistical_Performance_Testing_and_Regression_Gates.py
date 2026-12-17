"""Day 64: Benchmark engineering, statistical testing, and regression gates.

Day 29 introduced measurement and profiling. This lesson treats a benchmark as
an experiment: define a workload, warm up both implementations, measure paired
trials in alternating order, preserve the environment, quantify uncertainty,
and make an explicit pass/fail/inconclusive decision.

The example compares two equivalent token-frequency implementations. Its unit
checks use synthetic timing samples, so correctness never depends on the speed
of the machine running the lesson. Real timings in ``demo()`` are informational.

This standard-library lesson targets Python 3.10+ and performs no network or
persistent file I/O.

Learning goals
--------------
1. Separate benchmark setup, correctness checks, warmup, timing, and reporting.
2. Use paired, interleaved trials to reduce drift and ordering bias.
3. Report medians, percentiles, and median absolute deviation instead of one run.
4. Estimate uncertainty with a deterministic paired bootstrap interval.
5. Fingerprint environments and reject comparisons across incompatible systems.
6. Build regression gates with pass, fail, and inconclusive outcomes.
7. Keep correctness tests authoritative when performance evidence is noisy.

Teaching notes
--------------
- A benchmark is executable experimental design. Name the workload, document its
  input distribution, keep setup outside the timed region, and verify equivalent
  results before comparing speed.
- Measure a batch of operations. If one operation is close to timer resolution,
  loop overhead and clock quantization dominate the result. Calibrate batches in
  a real suite; this lesson keeps the batch size explicit and reviewable.
- Warmups can populate imports, bytecode caches, allocator pools, and application
  caches. Warmups are not samples and must not silently change business state.
- Alternate baseline/candidate and candidate/baseline order. Pairing nearby trials
  makes shared machine drift less damaging than measuring every baseline first.
- The median resists isolated pauses. Median absolute deviation (MAD) describes
  noise robustly. Preserve raw samples too: summaries cannot reveal every pattern.
- A bootstrap interval estimates uncertainty in the observed workload; it does
  not prove future performance or repair a biased benchmark.
- A gate should fail only with evidence that the slowdown exceeds its budget.
  Borderline or noisy evidence is inconclusive, not an excuse to retry until green.
- Never compare results from different interpreter versions, machines, timer
  implementations, workloads, or batch sizes unless the experiment explicitly
  models that difference. Store those fields with every result.
- Shared CI hosts are noisy. Prefer dedicated runners, pin dependencies, control
  CPU frequency where possible, and use a tool such as pyperf for serious CPython
  benchmarking. Keep generous policy thresholds tied to user impact.
- Statistical significance is not practical importance. A tiny, precisely measured
  slowdown can be irrelevant; an uncertain latency-tail regression can be urgent.

Practice exercises
------------------
1. Add a ``trimmed_mean`` summary that validates a trim fraction in [0, 0.5).
2. Add randomized AB/BA order using a local seeded ``random.Random`` instance.
3. Serialize a ``BenchmarkRun`` as versioned JSON and validate exact keys on load.
4. Extend the policy with an absolute nanosecond budget as well as a ratio budget.
5. Group stored results by environment and report a rolling baseline per workload.
6. Detect monotonic drift across trial position and return an inconclusive result.

Solutions and an expert mini-project appear after the runnable example.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from enum import Enum
import math
import platform
import random
import statistics
import sys
import time
from typing import TypeVar


R = TypeVar("R")
ClockNS = Callable[[], int]


def _positive_int(value: int, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be an integer")
    if value <= 0:
        raise ValueError(f"{field_name} must be positive")
    return value


def _finite_number(value: float, field_name: str, *, minimum: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be a number")
    number = float(value)
    if not math.isfinite(number) or number < minimum:
        raise ValueError(f"{field_name} must be finite and >= {minimum}")
    return number


def percentile(values: Sequence[float], percent: float) -> float:
    """Return a linearly interpolated percentile for non-empty finite values."""
    if not values:
        raise ValueError("values must not be empty")
    requested = _finite_number(percent, "percent")
    if requested > 100.0:
        raise ValueError("percent must not exceed 100")
    ordered = sorted(_finite_number(value, "sample") for value in values)
    position = (len(ordered) - 1) * requested / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def median_absolute_deviation(values: Sequence[float]) -> float:
    """Return median absolute distance from the sample median."""
    if not values:
        raise ValueError("values must not be empty")
    clean = tuple(_finite_number(value, "sample") for value in values)
    center = statistics.median(clean)
    return float(statistics.median(abs(value - center) for value in clean))


@dataclass(frozen=True, slots=True)
class EnvironmentFingerprint:
    """Compatibility fields that travel with a benchmark result."""

    implementation: str
    python_version: str
    platform: str
    machine: str
    timer: str

    def __post_init__(self) -> None:
        for field_name, value in (
            ("implementation", self.implementation),
            ("python_version", self.python_version),
            ("platform", self.platform),
            ("machine", self.machine),
            ("timer", self.timer),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must not be empty")

    @classmethod
    def current(cls) -> EnvironmentFingerprint:
        return cls(
            implementation=platform.python_implementation(),
            python_version=platform.python_version(),
            platform=platform.platform(),
            machine=platform.machine() or "unknown",
            timer=time.get_clock_info("perf_counter").implementation,
        )


@dataclass(frozen=True, slots=True)
class PairedSample:
    """Adjacent baseline and candidate batch durations in nanoseconds."""

    baseline_ns: int
    candidate_ns: int
    baseline_first: bool

    def __post_init__(self) -> None:
        _positive_int(self.baseline_ns, "baseline_ns")
        _positive_int(self.candidate_ns, "candidate_ns")
        if not isinstance(self.baseline_first, bool):
            raise TypeError("baseline_first must be a Boolean")

    @property
    def ratio(self) -> float:
        return self.candidate_ns / self.baseline_ns


@dataclass(frozen=True, slots=True)
class BenchmarkRun:
    """Raw evidence for one equivalent baseline/candidate experiment."""

    workload: str
    operations_per_sample: int
    warmups: int
    pairs: tuple[PairedSample, ...]
    environment: EnvironmentFingerprint

    def __post_init__(self) -> None:
        if not isinstance(self.workload, str) or not self.workload.strip():
            raise ValueError("workload must not be empty")
        _positive_int(self.operations_per_sample, "operations_per_sample")
        if isinstance(self.warmups, bool) or not isinstance(self.warmups, int):
            raise TypeError("warmups must be an integer")
        if self.warmups < 0:
            raise ValueError("warmups must not be negative")
        if len(self.pairs) < 3:
            raise ValueError("at least three paired samples are required")

    @property
    def ratios(self) -> tuple[float, ...]:
        return tuple(pair.ratio for pair in self.pairs)


@dataclass(frozen=True, slots=True)
class DistributionSummary:
    count: int
    median_ns: float
    p90_ns: float
    mad_ns: float

    @property
    def relative_mad(self) -> float:
        return self.mad_ns / self.median_ns


def summarize(durations_ns: Iterable[int]) -> DistributionSummary:
    """Summarize raw positive durations without discarding their samples."""
    values = tuple(_positive_int(value, "duration_ns") for value in durations_ns)
    if not values:
        raise ValueError("durations must not be empty")
    as_float = tuple(float(value) for value in values)
    return DistributionSummary(
        count=len(values),
        median_ns=float(statistics.median(as_float)),
        p90_ns=percentile(as_float, 90.0),
        mad_ns=median_absolute_deviation(as_float),
    )


def assert_equivalent(
    baseline: Callable[[], R], candidate: Callable[[], R]
) -> R:
    """Check public results before any timing experiment begins."""
    if not callable(baseline) or not callable(candidate):
        raise TypeError("baseline and candidate must be callable")
    expected = baseline()
    actual = candidate()
    if actual != expected:
        raise ValueError(
            f"implementations are not equivalent: {expected!r} != {actual!r}"
        )
    return actual


def time_batch(
    function: Callable[[], object],
    operations: int,
    *,
    clock: ClockNS = time.perf_counter_ns,
) -> int:
    """Measure a fixed operation batch and reject broken clock observations."""
    if not callable(function):
        raise TypeError("function must be callable")
    count = _positive_int(operations, "operations")
    if not callable(clock):
        raise TypeError("clock must be callable")
    started = clock()
    for _ in range(count):
        function()
    elapsed = clock() - started
    return _positive_int(elapsed, "elapsed_ns")


def run_paired_benchmark(
    workload: str,
    baseline: Callable[[], R],
    candidate: Callable[[], R],
    *,
    operations_per_sample: int = 100,
    sample_pairs: int = 21,
    warmups: int = 3,
    clock: ClockNS = time.perf_counter_ns,
    environment: EnvironmentFingerprint | None = None,
) -> BenchmarkRun:
    """Warm up and measure adjacent AB/BA pairs with setup already captured."""
    if not isinstance(workload, str) or not workload.strip():
        raise ValueError("workload must not be empty")
    operations = _positive_int(operations_per_sample, "operations_per_sample")
    pair_count = _positive_int(sample_pairs, "sample_pairs")
    if pair_count < 3:
        raise ValueError("sample_pairs must be at least three")
    if isinstance(warmups, bool) or not isinstance(warmups, int):
        raise TypeError("warmups must be an integer")
    if warmups < 0:
        raise ValueError("warmups must not be negative")

    assert_equivalent(baseline, candidate)
    for index in range(warmups):
        first, second = (
            (baseline, candidate) if index % 2 == 0 else (candidate, baseline)
        )
        first()
        second()

    pairs: list[PairedSample] = []
    for index in range(pair_count):
        baseline_first = index % 2 == 0
        if baseline_first:
            baseline_ns = time_batch(baseline, operations, clock=clock)
            candidate_ns = time_batch(candidate, operations, clock=clock)
        else:
            candidate_ns = time_batch(candidate, operations, clock=clock)
            baseline_ns = time_batch(baseline, operations, clock=clock)
        pairs.append(PairedSample(baseline_ns, candidate_ns, baseline_first))

    return BenchmarkRun(
        workload=workload.strip(),
        operations_per_sample=operations,
        warmups=warmups,
        pairs=tuple(pairs),
        environment=environment or EnvironmentFingerprint.current(),
    )


@dataclass(frozen=True, slots=True)
class RatioInterval:
    point: float
    lower: float
    upper: float
    confidence: float

    def __post_init__(self) -> None:
        for field_name, value in (
            ("point", self.point),
            ("lower", self.lower),
            ("upper", self.upper),
        ):
            _finite_number(value, field_name, minimum=sys.float_info.min)
        confidence = _finite_number(self.confidence, "confidence")
        if not 0.0 < confidence < 1.0:
            raise ValueError("confidence must be between zero and one")
        if not self.lower <= self.point <= self.upper:
            raise ValueError("interval must contain its point estimate")


def paired_bootstrap_ratio(
    run: BenchmarkRun,
    *,
    confidence: float = 0.95,
    resamples: int = 2_000,
    seed: int = 64,
) -> RatioInterval:
    """Bootstrap the median paired slowdown ratio with a local fixed seed."""
    confidence_value = _finite_number(confidence, "confidence")
    if not 0.0 < confidence_value < 1.0:
        raise ValueError("confidence must be between zero and one")
    count = _positive_int(resamples, "resamples")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")

    ratios = run.ratios
    generator = random.Random(seed)
    estimates: list[float] = []
    for _ in range(count):
        sample = [ratios[generator.randrange(len(ratios))] for _ in ratios]
        estimates.append(float(statistics.median(sample)))

    point = float(statistics.median(ratios))
    tail = (1.0 - confidence_value) / 2.0
    lower = percentile(estimates, tail * 100.0)
    upper = percentile(estimates, (1.0 - tail) * 100.0)
    # Small discrete samples can place the sample median just outside an
    # interpolated bootstrap percentile. Keep the reported interval coherent.
    return RatioInterval(
        point=point,
        lower=min(lower, point),
        upper=max(upper, point),
        confidence=confidence_value,
    )


class GateStatus(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True, slots=True)
class GatePolicy:
    max_slowdown: float = 0.05
    max_relative_mad: float = 0.15
    min_baseline_ns: int = 50_000
    confidence: float = 0.95
    resamples: int = 2_000

    def __post_init__(self) -> None:
        _finite_number(self.max_slowdown, "max_slowdown")
        _finite_number(self.max_relative_mad, "max_relative_mad")
        _positive_int(self.min_baseline_ns, "min_baseline_ns")
        confidence = _finite_number(self.confidence, "confidence")
        if not 0.0 < confidence < 1.0:
            raise ValueError("confidence must be between zero and one")
        _positive_int(self.resamples, "resamples")


@dataclass(frozen=True, slots=True)
class GateDecision:
    status: GateStatus
    reason: str
    interval: RatioInterval | None
    baseline: DistributionSummary
    candidate: DistributionSummary


def evaluate_regression(
    run: BenchmarkRun,
    policy: GatePolicy = GatePolicy(),
    *,
    bootstrap_seed: int = 64,
) -> GateDecision:
    """Apply an evidence-based three-state performance regression policy."""
    baseline = summarize(pair.baseline_ns for pair in run.pairs)
    candidate = summarize(pair.candidate_ns for pair in run.pairs)

    if baseline.median_ns < policy.min_baseline_ns:
        return GateDecision(
            GateStatus.INCONCLUSIVE,
            "baseline batch is too short; increase operations_per_sample",
            None,
            baseline,
            candidate,
        )
    if max(baseline.relative_mad, candidate.relative_mad) > policy.max_relative_mad:
        return GateDecision(
            GateStatus.INCONCLUSIVE,
            "timing noise exceeds the relative MAD limit",
            None,
            baseline,
            candidate,
        )

    interval = paired_bootstrap_ratio(
        run,
        confidence=policy.confidence,
        resamples=policy.resamples,
        seed=bootstrap_seed,
    )
    allowed_ratio = 1.0 + policy.max_slowdown
    if interval.lower > allowed_ratio:
        return GateDecision(
            GateStatus.FAIL,
            f"slowdown exceeds the {policy.max_slowdown:.1%} budget",
            interval,
            baseline,
            candidate,
        )
    if interval.upper <= allowed_ratio:
        return GateDecision(
            GateStatus.PASS,
            "confidence interval remains within the slowdown budget",
            interval,
            baseline,
            candidate,
        )
    return GateDecision(
        GateStatus.INCONCLUSIVE,
        "confidence interval crosses the slowdown budget",
        interval,
        baseline,
        candidate,
    )


def require_compatible(left: BenchmarkRun, right: BenchmarkRun) -> None:
    """Reject accidental historical comparisons with changed experiment fields."""
    differences: list[str] = []
    if left.workload != right.workload:
        differences.append("workload")
    if left.operations_per_sample != right.operations_per_sample:
        differences.append("operations_per_sample")
    if left.environment != right.environment:
        differences.append("environment")
    if differences:
        raise ValueError(f"incompatible benchmark runs: {', '.join(differences)}")


def token_counts_loop(text: str) -> dict[str, int]:
    """Readable baseline for the demonstration workload."""
    counts: dict[str, int] = {}
    for token in text.casefold().split():
        counts[token] = counts.get(token, 0) + 1
    return counts


def token_counts_counter(text: str) -> dict[str, int]:
    """Equivalent candidate using the optimized standard-library Counter."""
    return dict(Counter(text.casefold().split()))


def synthetic_run(
    baseline_ns: Sequence[int],
    candidate_ns: Sequence[int],
    *,
    workload: str = "synthetic-v1",
) -> BenchmarkRun:
    """Build deterministic evidence for policy tests and teaching examples."""
    if len(baseline_ns) != len(candidate_ns):
        raise ValueError("synthetic sample sequences must have equal length")
    environment = EnvironmentFingerprint(
        "CPython", "3.test", "test-platform", "test-machine", "test-clock"
    )
    return BenchmarkRun(
        workload=workload,
        operations_per_sample=100,
        warmups=3,
        pairs=tuple(
            PairedSample(baseline, candidate, index % 2 == 0)
            for index, (baseline, candidate) in enumerate(
                zip(baseline_ns, candidate_ns, strict=True)
            )
        ),
        environment=environment,
    )


def run_self_checks() -> None:
    """Validate statistics, experimental order, policy states, and edge cases."""
    assert percentile((10.0, 20.0, 30.0), 50) == 20.0
    assert percentile((10.0, 20.0), 25) == 12.5
    assert median_absolute_deviation((1.0, 2.0, 100.0)) == 1.0
    summary = summarize((90, 100, 110, 120))
    assert summary == DistributionSummary(4, 105.0, 117.0, 10.0)

    clock_values = iter((100, 140, 200, 275))
    assert time_batch(lambda: None, 2, clock=lambda: next(clock_values)) == 40
    assert time_batch(lambda: None, 1, clock=lambda: next(clock_values)) == 75

    # Each timed batch consumes two clock values. Durations encode AB/BA order.
    paired_clock = iter((0, 100, 200, 310, 400, 520, 600, 730, 800, 940, 1000, 1150))
    measured = run_paired_benchmark(
        "clock-order-v1",
        lambda: 1,
        lambda: 1,
        operations_per_sample=1,
        sample_pairs=3,
        warmups=0,
        clock=lambda: next(paired_clock),
        environment=EnvironmentFingerprint(
            "CPython", "3.test", "test", "test", "fake"
        ),
    )
    assert measured.pairs == (
        PairedSample(100, 110, True),
        PairedSample(130, 120, False),
        PairedSample(140, 150, True),
    )

    stable = (1_000_000, 1_010_000, 990_000, 1_005_000, 995_000, 1_002_000, 998_000)
    passing = synthetic_run(stable, tuple(int(value * 1.02) for value in stable))
    failing = synthetic_run(stable, tuple(int(value * 1.20) for value in stable))
    borderline = synthetic_run(
        stable,
        (1_030_000, 1_090_000, 1_020_000, 1_100_000, 1_010_000, 1_080_000, 1_040_000),
    )
    policy = GatePolicy(max_slowdown=0.05, resamples=500)
    assert evaluate_regression(passing, policy).status is GateStatus.PASS
    assert evaluate_regression(failing, policy).status is GateStatus.FAIL
    assert evaluate_regression(borderline, policy).status is GateStatus.INCONCLUSIVE

    too_short = synthetic_run((100, 101, 99), (101, 102, 100))
    assert evaluate_regression(too_short, policy).status is GateStatus.INCONCLUSIVE
    noisy = synthetic_run(
        (1_000_000, 2_000_000, 500_000),
        (1_000_000, 2_000_000, 500_000),
    )
    assert evaluate_regression(noisy, policy).status is GateStatus.INCONCLUSIVE

    same = synthetic_run(stable, stable)
    require_compatible(passing, same)
    try:
        require_compatible(passing, synthetic_run(stable, stable, workload="other"))
    except ValueError as error:
        assert "workload" in str(error)
    else:
        raise AssertionError("incompatible workloads must be rejected")

    for invalid_call in (
        lambda: percentile((), 50),
        lambda: percentile((1.0,), 101),
        lambda: summarize((0,)),
        lambda: assert_equivalent(lambda: 1, lambda: 2),
        lambda: PairedSample(1, 1, 1),  # type: ignore[arg-type]
        lambda: synthetic_run((1, 2, 3), (1, 2)),
        lambda: GatePolicy(confidence=1.0),
        lambda: paired_bootstrap_ratio(passing, resamples=0),
    ):
        try:
            invalid_call()
        except (TypeError, ValueError):
            pass
        else:
            raise AssertionError("invalid input must raise a specific error")


def demo() -> None:
    run_self_checks()
    text = "python benchmark engineering needs representative workloads " * 40
    baseline = lambda: token_counts_loop(text)
    candidate = lambda: token_counts_counter(text)
    run = run_paired_benchmark(
        "token-frequency-200-words-v1",
        baseline,
        candidate,
        operations_per_sample=50,
        sample_pairs=11,
        warmups=3,
    )
    # Real shared-runner timings are reported, never asserted in self-checks.
    decision = evaluate_regression(
        run,
        GatePolicy(
            max_slowdown=0.10,
            max_relative_mad=0.25,
            min_baseline_ns=10_000,
            resamples=1_000,
        ),
    )
    interval_text = (
        "not computed"
        if decision.interval is None
        else (
            f"{decision.interval.point:.3f} "
            f"[{decision.interval.lower:.3f}, {decision.interval.upper:.3f}]"
        )
    )
    print(f"Status: {decision.status.value} — {decision.reason}")
    print(f"Candidate/baseline ratio: {interval_text}")
    print(
        "Median batch durations:",
        f"baseline={decision.baseline.median_ns:.0f}ns",
        f"candidate={decision.candidate.median_ns:.0f}ns",
    )
    print("Self-checks passed.")


# Solutions / clear guidance
# --------------------------
# 1. Sort validated values, remove floor(len(values) * fraction) observations from
#    each end, reject a trim that removes every value, and average the remainder.
# 2. Construct random.Random(seed) inside the runner. Generate a balanced list of
#    True/False order flags, shuffle it once, and save the seed and realized order.
# 3. Include a schema version, workload identity, batch size, warmup count, raw
#    pairs, order flags, environment, source revision, and UTC timestamp. Reject
#    unknown or missing keys, Booleans masquerading as integers, and non-finite data.
# 4. Fail only when the lower interval exceeds the ratio budget and the estimated
#    candidate-minus-baseline duration exceeds the absolute budget. Document whether
#    both conditions or either condition controls the gate.
# 5. Partition by the complete compatibility fingerprint. Use a robust rolling
#    median from successful main-branch runs; never let a pull request replace its
#    own baseline, and retain raw history for audit and trend analysis.
# 6. Compute a rank correlation between trial index and duration for both sides.
#    Treat strong drift as an experimental warning, preserve the samples, and rerun
#    only after investigating thermal throttling, cache growth, or background load.


# Expert challenge / mini-project
# --------------------------------
# Build a production benchmark service for a versioned Python API:
#
# * Define public, sanitized workloads with stable IDs, owners, input generators,
#   correctness oracles, data classifications, and user-impact performance budgets.
# * Run immutable baseline and candidate revisions in separate but equivalent
#   processes. Pin interpreter, dependencies, CPU affinity, environment variables,
#   locale, hash seed, and resource limits. Record container and source digests.
# * Calibrate operation batches, warm up without contaminating measured state, use
#   balanced randomized order, collect raw paired trials, and detect timer failures,
#   drift, outliers, multimodality, thermal throttling, and worker interference.
# * Report throughput and user-relevant latency percentiles with robust dispersion
#   and confidence intervals. Correct for multiple comparisons when many benchmarks
#   can block one change, and distinguish exploratory metrics from release gates.
# * Store append-only, versioned artifacts with checksums. Compare only compatible
#   environments, visualize historical trends, detect step changes, and preserve the
#   exact command and workload needed to reproduce a suspected regression.
# * Make pass/fail/inconclusive policy explicit. Require practical effect size as
#   well as statistical evidence, route noisy results for investigation, and never
#   hide regressions by repeatedly sampling until a preferred result appears.
# * Test the harness itself with wrong outputs, stateful functions, clock reversal,
#   zero durations, worker crashes, timeouts, noisy neighbors, drift, incompatible
#   fingerprints, corrupt artifacts, dependency changes, and baseline poisoning.
#
# A strong solution treats benchmark code, workload data, statistical policy, and
# runner infrastructure as production systems. It makes uncertainty visible and
# preserves enough evidence for another engineer to reproduce every gate decision.


if __name__ == "__main__":
    demo()
