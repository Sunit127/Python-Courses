"""Day 73: Bounded telemetry pipelines, batching, and graceful shutdown.

Day 72 kept a successful checkout because its first read failed. What happens
if the exporter is busy when that trace arrives? Can we stop the service in
five milliseconds and still tell the operator which traces might be missing?

Run with Python 3.11+ and the standard library. Each bytes object represents
one complete, already sampled trace. We simulate a single exporter with a
fixed round-trip time. No network, threads or real sleeps are needed.

Teaching notes
--------------
* Keep export off the request path. The producer offers a trace once. Drop
  the newest arrival on overload so older accepted traces keep their place.
  Count rejected offers separately from losses after admission.
* Batch to amortize each call. Send on count, byte pressure or the oldest
  trace's deadline. A trickle of new arrivals must never reset that timer.
  A busy exporter can delay dispatch beyond the target age.
* Charge queued AND in-flight payloads to one byte budget. Reject empty
  payloads so even tiny records have a finite count bound. Python objects,
  framing, temporary copies and the demo's external printout cost extra.
* On shutdown, close intake and send partial batches immediately as the
  exporter becomes free. At the cutoff, unsent records are known losses.
  A sent batch with no acknowledgment has an unknown outcome. Blind replay
  could duplicate it. Report these counters independently of this pipeline.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class Policy:
    capacity_bytes: int = 12
    batch_bytes: int = 8
    batch_count: int = 3
    max_wait_ms: int = 10
    round_trip_ms: int = 6

    def __post_init__(self) -> None:
        for value in (
            self.capacity_bytes, self.batch_bytes, self.batch_count,
            self.max_wait_ms, self.round_trip_ms,
        ):
            if type(value) is not int or value <= 0:
                raise ValueError("Limits must be positive integers")
        if self.batch_bytes > self.capacity_bytes:
            raise ValueError("A full batch must fit in the pipeline")


@dataclass(frozen=True)
class Report:
    accepted: int
    oversized: int
    full: int
    closed: int
    acknowledged: int
    unknown: int
    unsent: int


@dataclass(frozen=True)
class Flight:
    due_ms: int
    payloads: tuple[bytes, ...]


class Pipeline:
    """Single owner. Advance simulated time before offering at a new instant."""

    def __init__(self, policy: Policy = Policy()) -> None:
        self.policy = policy
        self.now_ms = 0
        self.waiting: deque[tuple[int, bytes]] = deque()
        self.flight: Flight | None = None
        self.used_bytes = 0
        self.accepted = self.oversized = self.full = self.closed = 0
        self.acknowledged = self.unknown = self.unsent = 0
        self.closing = False

    def offer(self, payload: bytes) -> str:
        """Admit a complete trace without waiting for a free slot."""
        if type(payload) is not bytes or not payload:
            raise ValueError("Expected nonempty bytes")
        if self.closing:
            self.closed += 1
            return "closed"
        if len(payload) > self.policy.batch_bytes:
            self.oversized += 1
            return "oversized"
        if self.used_bytes + len(payload) > self.policy.capacity_bytes:
            self.full += 1
            return "full"
        self.waiting.append((self.now_ms, payload))
        self.used_bytes += len(payload)
        self.accepted += 1
        self._dispatch()
        return "accepted"

    def _dispatch(self) -> None:
        """Find the longest FIFO prefix that fits. Never split a trace."""
        if self.flight or not self.waiting:
            return
        count = size = 0
        for _, payload in self.waiting:
            if size + len(payload) > self.policy.batch_bytes:
                break
            count += 1
            size += len(payload)
            if count == self.policy.batch_count:
                break

        deadline = self.waiting[0][0] + self.policy.max_wait_ms
        ready = (
            self.closing
            or self.now_ms >= deadline
            or count == self.policy.batch_count
            or size == self.policy.batch_bytes
            or count < len(self.waiting)  # The next trace would overflow.
        )
        if ready:
            batch = tuple(self.waiting.popleft()[1] for _ in range(count))
            self.flight = Flight(self.now_ms + self.policy.round_trip_ms, batch)

    def advance(self, target_ms: int) -> None:
        """Process every scheduled event through target_ms, including ties."""
        if type(target_ms) is not int or target_ms < self.now_ms:
            raise ValueError("Expected a monotonic integer clock")
        while self.flight or self.waiting:
            # While busy, only an acknowledgment can free the exporter.
            if self.flight:
                event = self.flight.due_ms
            else:
                event = self.waiting[0][0] + self.policy.max_wait_ms
            if event > target_ms:
                break
            self.now_ms = event
            if self.flight:
                self.acknowledged += len(self.flight.payloads)
                self.used_bytes -= sum(map(len, self.flight.payloads))
                self.flight = None
            # During a drain, target_ms is the absolute cutoff. An ack
            # can land on it, but there is no time to start another send.
            if self.closing and (event == target_ms or not self.waiting):
                return
            self._dispatch()
        self.now_ms = target_ms

    def shutdown(self, grace_ms: int) -> Report:
        """Drain within one shared budget. Acknowledgments at cutoff win."""
        if type(grace_ms) is not int or grace_ms < 0:
            raise ValueError("Expected a nonnegative integer grace period")
        if not self.closing:
            self.closing = True
            cutoff = self.now_ms + grace_ms
            if grace_ms and (self.flight or self.waiting):
                self._dispatch()
                self.advance(cutoff)

            self.unsent = len(self.waiting)
            self.waiting.clear()
            if self.flight:
                self.unknown = len(self.flight.payloads)
                self.flight = None
            self.used_bytes = 0

        return Report(
            self.accepted, self.oversized, self.full, self.closed,
            self.acknowledged, self.unknown, self.unsent,
        )


def replay(grace_ms: int) -> Report:
    """Three small traces fill a batch. Two more fit while it travels."""
    pipe = Pipeline()
    for payload in (b"aa", b"bb", b"cc", b"ddd", b"eee", b"f"):
        result = pipe.offer(payload)
        print(payload, result)
    pipe.advance(6)  # First acknowledgment. The last two are only 6 ms old.
    return pipe.shutdown(grace_ms)


def run_self_checks() -> None:
    pipe = Pipeline()
    pipe.offer(b"first")
    pipe.advance(9)
    pipe.offer(b"B")
    assert pipe.flight is None
    pipe.advance(10)
    assert pipe.flight == Flight(16, (b"first", b"B"))
    pipe.advance(100)
    assert pipe.acknowledged == 2 and pipe.used_bytes == 0

    pipe = Pipeline()
    assert pipe.offer(b"x" * 9) == "oversized"
    pipe.offer(b"x" * 8)
    assert pipe.used_bytes == 8 and pipe.flight is not None
    assert pipe.offer(b"12345") == "full"
    pipe.offer(b"1234")
    result = pipe.shutdown(6)
    assert result == Report(2, 1, 1, 0, 1, 0, 1)
    assert pipe.shutdown(999) == result
    assert pipe.offer(b"late") == "closed"
    assert pipe.shutdown(0).closed == 1

    # A five-byte head cannot share an eight-byte batch with four more.
    pipe = Pipeline()
    pipe.offer(b"12345")
    pipe.offer(b"6789")
    assert pipe.flight == Flight(6, (b"12345",))
    pipe.advance(15)
    assert pipe.flight == Flight(16, (b"6789",))
    assert pipe.shutdown(0).unknown == 1

    # A slow exporter keeps the second batch waiting past its age target.
    pipe = Pipeline(Policy(batch_count=2, round_trip_ms=20))
    for label in (b"A", b"B", b"C"):
        pipe.offer(label)
    pipe.advance(20)
    assert pipe.flight == Flight(40, (b"C",))
    assert pipe.shutdown(20).acknowledged == 3

    # A clock jump must process multiple sends at their scheduled times.
    pipe = Pipeline(Policy(batch_count=1))
    for label in (b"A", b"B", b"C"):
        pipe.offer(label)
    pipe.advance(17)
    assert pipe.acknowledged == 2 and pipe.flight == Flight(18, (b"C",))
    assert pipe.shutdown(1).acknowledged == 3

    for grace, expected in (
        (0, (0, 0, 1)), (5, (0, 1, 0)), (6, (1, 0, 0)),
    ):
        pipe = Pipeline()
        pipe.offer(b"solo")
        report = pipe.shutdown(grace)
        assert (report.acknowledged, report.unknown, report.unsent) == expected
        assert pipe.used_bytes == 0 and not pipe.waiting and pipe.flight is None

    assert Pipeline().shutdown(0) == Report(0, 0, 0, 0, 0, 0, 0)


def demo() -> None:
    run_self_checks()
    for grace in (0, 5, 6):
        print(f"\nShutdown at 6 ms with {grace} ms to drain")
        print(replay(grace))


# Practice and solution guidance
# ------------------------------
# 1. Predict the last two traces' fate for each grace period before running.
#    Zero leaves both unsent. Five starts a send but misses the acknowledgment
#    at 12 ms. Six includes that acknowledgment. All runs reject b"f".
#
# 2. Set batch_count to 1 in replay. With 6 ms of grace, how many succeed?
#    Only two. The first finishes at 6 ms and the second at 12 ms. Three
#    traces remain unsent. A smaller batch can reduce throughput.
#
# 3. What does scanning the queue cost? With batch limit B, each idle offer
#    inspects at most B entries. Filling one batch can take O(B²) work.
#    Cache the current prefix count and bytes. Extend them on arrival and
#    rebuild once after each dispatch. Compare batch order against this model.
#
# Expert project: replace the virtual exporter with one asyncio worker.
# Keep admission synchronous on the same loop. Inject an async send function
# and use an Event to wake the worker on arrival or close. Compute the next
# wake-up from the oldest enqueue time using loop.time(). Retain byte charges
# across await. On close, apply one absolute deadline across all sends.
#
# Solution guidance: give the worker exclusive ownership of the active batch.
# Use a cancellation-cooperative fake sender with two Events for "started"
# and "release". Hold the first send, fill the queue, then close. Check that
# late arrivals fail. Release for the success path or cancel and await the
# worker for the timeout path. In finally, account for each record exactly
# once. Verify accepted == acknowledged + unknown + unsent after close.
# Test an empty queue, a sender exception and two concurrent close callers.
# Share one drain task so one caller's cancellation cannot restart delivery.


if __name__ == "__main__":
    demo()
