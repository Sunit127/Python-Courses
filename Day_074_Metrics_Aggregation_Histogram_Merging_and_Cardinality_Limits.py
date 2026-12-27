"""Day 74: Metrics aggregation, histogram merging, and cardinality limits.

Two checkout workers report their 95th percentile (p95). One handled a
single slow request. The other handled 99 fast ones. How slow was the
request at rank 95 across the fleet?

Run this file with Python 3.11+ and the standard library. Predict the demo's
output first. Day 73's exporter could lose traces, and Day 72 deliberately
sampled them. Record a duration for every completed request before sampling.

Teaching notes
--------------
* Each worker owns one collector for one minute. Send a final snapshot of
  that minute only. Summing two running totals from one worker would count
  earlier requests twice. A missing worker means incomplete coverage.
* Choose inclusive upper bounds in milliseconds. For bounds (50, 100),
  the three cells count [0, 50], (50, 100] and (100, infinity).
  A duration increments exactly one cell. Add matching cells across workers
  before computing the nearest rank ceil(95 * count / 100).
* Keep 100 ms as a boundary if it is your service target. You can count
  requests meeting it exactly. Within a cell the original values are gone,
  so report a percentile upper bound or an open tail.
* Cardinality counts distinct label combinations. Three route labels and
  four status classes would allow twelve combinations. Here we keep only
  the route. Use a shared allowlist of templates across workers. Even a
  local cap of three arbitrary paths could produce 300 keys on 100 workers.
  The overflow label preserves traffic volume but loses route detail.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass


def require_count(value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError("Expected a nonnegative integer")


@dataclass(frozen=True)
class Histogram:
    """Immutable, disjoint bin counts. The last cell has no upper limit."""

    bounds_ms: tuple[int, ...]
    counts: tuple[int, ...]

    def __post_init__(self) -> None:
        if type(self.bounds_ms) is not tuple or type(self.counts) is not tuple:
            raise ValueError("Use tuples for immutable snapshots")
        if len(self.counts) != len(self.bounds_ms) + 1:
            raise ValueError("Include one extra cell for the open tail")
        previous = -1
        for bound in self.bounds_ms:
            require_count(bound)
            if bound <= previous:
                raise ValueError("Bounds must increase strictly")
            previous = bound
        for count in self.counts:
            require_count(count)

    def merge(self, other: Histogram) -> Histogram:
        """Combine disjoint observations of the same metric and window."""
        if self.bounds_ms != other.bounds_ms:
            raise ValueError("Different bounds would mix different intervals")
        totals = tuple(a + b for a, b in zip(self.counts, other.counts, strict=True))
        return Histogram(self.bounds_ms, totals)

    def at_most(self, target_ms: int) -> int:
        """An exact count is available at every configured boundary."""
        require_count(target_ms)
        index = self.bounds_ms.index(target_ms)
        return sum(self.counts[:index + 1])

    def percentile_upper_ms(self, percent: int) -> int | None:
        """None means the rank falls beyond the largest finite boundary."""
        if type(percent) is not int or not 1 <= percent <= 100:
            raise ValueError("Use a whole percentile from 1 through 100")
        total = sum(self.counts)
        if not total:
            raise ValueError("An empty histogram has no percentile")
        rank = (percent * total + 99) // 100
        cumulative = 0
        for bound, count in zip(self.bounds_ms, self.counts[:-1], strict=True):
            cumulative += count
            if cumulative >= rank:
                return bound
        return None


BOUNDS_MS = (50, 100, 250, 500)
ROUTES = ("/checkout", "/orders/{id}", "other")


class Minute:
    """One writer per worker. Discard this collector after final export."""

    def __init__(self) -> None:
        self._bins = {route: [0] * (len(BOUNDS_MS) + 1) for route in ROUTES}

    def observe(self, route: str, elapsed_ms: int) -> None:
        """Accept a router template. Never retain an unrecognized string."""
        require_count(elapsed_ms)
        if type(route) is not str or not route:
            raise ValueError("Expected a nonempty route string")
        label = route if route in ROUTES else "other"
        index = bisect_left(BOUNDS_MS, elapsed_ms)
        self._bins[label][index] += 1

    def snapshot(self) -> dict[str, Histogram]:
        return {
            route: Histogram(BOUNDS_MS, tuple(counts))
            for route, counts in self._bins.items()
        }


@dataclass(frozen=True)
class Batch:
    minute: int
    worker: str
    metrics: dict[str, Histogram]


def aggregate(
    minute: int, workers: frozenset[str], batches: list[Batch]
) -> dict[str, Histogram]:
    """Require one final batch per configured worker, in any order.

    Build a fresh result so a rejected input cannot partially update a
    published window. Inputs are trusted in-process records.
    """
    require_count(minute)
    if not workers:
        raise ValueError("Configure at least one worker")
    pending = set(workers)
    result = Minute().snapshot()
    for batch in batches:
        require_count(batch.minute)
        if batch.minute != minute or batch.worker not in pending:
            raise ValueError("Wrong minute, unexpected worker or duplicate batch")
        if batch.metrics.keys() != result.keys():
            raise ValueError("Every worker must send the same route labels")
        for route, histogram in batch.metrics.items():
            result[route] = result[route].merge(histogram)
        pending.remove(batch.worker)
    if pending:
        raise ValueError("Incomplete minute")
    return result


def describe_p95(histogram: Histogram) -> str:
    if not sum(histogram.counts):
        return "no observations"
    upper = histogram.percentile_upper_ms(95)
    if upper is None:
        if histogram.bounds_ms:
            return f"p95 > {histogram.bounds_ms[-1]} ms"
        return "p95 has no finite upper bound"
    return f"p95 <= {upper} ms"


def demo() -> None:
    quiet = Minute()
    quiet.observe("/checkout", 500)
    busy = Minute()
    for _ in range(99):
        busy.observe("/checkout", 50)
    busy.observe("/unmatched/123", 700)

    batches = [Batch(7, "a", quiet.snapshot()), Batch(7, "b", busy.snapshot())]
    fleet = aggregate(7, frozenset({"a", "b"}), batches)
    for batch in batches:
        checkout = batch.metrics["/checkout"]
        print(f"Worker {batch.worker} checkout {describe_p95(checkout)}")

    checkout = fleet["/checkout"]
    print("Merged checkout cells:", checkout.counts)
    print(f"Fleet checkout {describe_p95(checkout)}")
    print(f"Within 100 ms: {checkout.at_most(100)}/{sum(checkout.counts)} checkouts")
    print("Other routes:", describe_p95(fleet["other"]))


def run_self_checks() -> None:
    worker = Minute()
    before = worker.snapshot()
    for duration in (0, 50, 51, 100, 101, 250, 251, 500, 501):
        worker.observe("/checkout", duration)
    hist = worker.snapshot()["/checkout"]
    assert hist.counts == (2, 2, 2, 2, 1)
    assert hist.at_most(100) == 4
    assert hist.percentile_upper_ms(95) is None
    assert before["/checkout"].counts == (0, 0, 0, 0, 0)
    assert hist.merge(before["/checkout"]) == hist

    # Exactly 19 of 20 fit. The 95th percentile lands on the last fast one.
    assert Histogram((100,), (19, 1)).percentile_upper_ms(95) == 100
    assert Histogram((100,), (18, 2)).percentile_upper_ms(95) is None

    for order in range(1000):
        worker.observe(f"/orders/{order}", 1)
    worker.observe("/orders/{id}", 10)
    snapshot = worker.snapshot()
    assert tuple(snapshot) == ROUTES
    assert snapshot["other"].counts[0] == 1000
    assert snapshot["/orders/{id}"].counts[0] == 1

    a = Batch(7, "a", snapshot)
    b = Batch(7, "b", snapshot)
    workers = frozenset({"a", "b"})
    assert aggregate(7, workers, [a, b]) == aggregate(7, workers, [b, a])
    assert aggregate(7, workers, [b, a])["other"].counts[0] == 2000

    for invalid in (
        lambda: worker.observe("/checkout", True),
        lambda: worker.observe("/checkout", -1),
        lambda: Histogram((50, 50), (1, 2, 3)),
        lambda: Histogram((100,), (1,)),
        lambda: hist.merge(Histogram((100,), (1, 0))),
        lambda: hist.at_most(75),
        lambda: before["other"].percentile_upper_ms(95),
        lambda: aggregate(7, workers, [a]),
        lambda: aggregate(7, workers, [a, a, b]),
        lambda: aggregate(8, workers, [a, b]),
        lambda: aggregate(7, workers, [a, Batch(7, "b", {})]),
    ):
        try:
            invalid()
        except ValueError:
            continue
        raise AssertionError("Invalid input accepted")
    assert worker.snapshot() == snapshot


# Practice and solution guidance
# ------------------------------
# 1. Why does averaging the demo's two worker p95s give 275 ms? Each worker
#    gets half the weight. Sort the raw checkouts instead. Positions 1 to 99
#    are all 50 ms. Even a weighted average of local p95s gives 54.5 ms.
#
# 2. Move five of the busy worker's checkouts from 50 to 700 ms. Predict
#    the result. Only 94 meet the target. Rank 95 is in (250, 500], so
#    the reported upper bound becomes 500 ms. Move the quiet worker's
#    observation to 501 ms too. The rank now has no finite upper bound.
#
# 3. Add a 75 ms target. Why can't you split old (50, 100] counts?
#    A 51 ms and a 99 ms request used to look identical. Start a new
#    schema at a minute boundary. To compare across versions, sum adjacent
#    cells back to the common coarser bounds.
#
# Expert project: build a collector for retried minute batches.
# Keep two open minutes and a fixed worker roster. An identical retry must
# have no effect. Reject conflicting copies and expired minutes. A report
# must identify missing workers and distinguish zero traffic from no data.
#
# Solution guidance: store a tuple of immutable histograms in ROUTES order
# under (minute, worker). Validate labels and bounds before storing. Compare
# the tuple on retry so later edits to the input dictionary cannot alter it.
# Advance the window from a trusted clock. Reject future batches and evict
# expired keys. At close, publish complete windows with aggregate() and
# report gaps separately. Shuffle arrivals, inject retries, and compare with
# a single-pass reference over raw durations. With W workers, R routes and
# B cells, retain at most 2 * W * R * B counters plus keys and metadata.


if __name__ == "__main__":
    run_self_checks()
    demo()
