"""Day 72: Distributed tracing, context propagation, and tail-based sampling.

Day 71's gateway admits a retry. The customer sees a successful checkout.
Did the first attempt fail? How much of the wait was spent backing off?

Run this file with Python 3.11+ and the standard library. The services are
async tasks with separate contexts. A virtual clock replaces real delays.

Teaching notes
--------------
* A trace groups work for one request. A span records one operation. Every
  attempt gets a new span ID, even when it repeats the same read. Parent IDs
  tell us which operation initiated each call. Export order can be reversed.
* Day 32's ContextVar carries local state. At a service boundary, send only
  the trace ID and calling span ID. Here a private two-field message crosses
  into a fresh task. For real HTTP use a tracing library's standard propagator,
  validate incoming context and keep credentials and payloads out of spans.
* Head sampling decides at entry. Tail sampling buffers spans until it can
  see outcomes. Keep the whole trace if ANY span failed or the root took at
  least 100 ms. A fast success with one recovered error is worth inspecting.
* Each simulated checkout joins its children before returning. That gives
  us an explicit completion signal. In a live collector a root can arrive
  first. Route each trace to one collector, cap memory, expire partial traces
  and count losses. Measure request rates before sampling to avoid bias.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import Context, ContextVar
from dataclasses import dataclass, replace
from itertools import count


@dataclass(frozen=True)
class Carrier:
    trace_id: str
    span_id: int


@dataclass(frozen=True)
class Span:
    context: Carrier
    parent_id: int | None
    name: str
    start_ms: int
    end_ms: int
    failed: bool

    @property
    def duration_ms(self) -> int:
        return self.end_ms - self.start_ms


class Recorder:
    """One event loop, one ID allocator and one shared simulation clock."""

    def __init__(self) -> None:
        self.now_ms = 0
        self.finished: list[Span] = []
        self.ids = count(1)
        self.current: ContextVar[Carrier | None] = ContextVar("current", default=None)

    @contextmanager
    def span(
        self, name: str, *, root: str | None = None, remote: Carrier | None = None
    ) -> Iterator[Carrier]:
        """Start a root, accept a remote caller or inherit the local parent."""
        parent = self.current.get()
        if root is not None:
            if not root or parent is not None or remote is not None:
                raise ValueError("A root needs a fresh context and a trace ID")
            trace_id = root
        else:
            if remote is not None:
                if parent is not None:
                    raise ValueError("Ambiguous local and remote parents")
                parent = remote
            if parent is None:
                raise ValueError("Missing parent")
            trace_id = parent.trace_id

        here = Carrier(trace_id, next(self.ids))
        token = self.current.set(here)
        start = self.now_ms
        failed = True
        try:
            yield here
            failed = False
        finally:
            # Record exceptional exits, including cancellation, and let them
            # propagate. Reset the context before the caller handles a retry.
            self.current.reset(token)
            parent_id = parent.span_id if parent else None
            finished = Span(here, parent_id, name, start, self.now_ms, failed)
            self.finished.append(finished)


async def inventory(
    recorder: Recorder, message: dict[str, str], delay_ms: int, unavailable: bool
) -> None:
    """Reconstruct the caller from the demo's trusted, internal message."""
    caller = Carrier(message["trace"], int(message["parent"]))
    with recorder.span("inventory.read", remote=caller):
        await asyncio.sleep(0)  # Let other requests run.
        recorder.now_ms += delay_ms
        if unavailable:
            raise TimeoutError("Inventory timed out")


async def checkout(trace_id: str, delay_ms: int, *, retry: bool = False) -> list[Span]:
    """Simulate a read with an optional first timeout and one successful retry."""
    recorder = Recorder()
    with recorder.span("checkout", root=trace_id):
        for attempt in range(1, 3):
            try:
                with recorder.span(f"attempt.{attempt}") as caller:
                    message = {"trace": caller.trace_id, "parent": str(caller.span_id)}
                    # A fresh context prevents implicit inheritance from hiding
                    # a missing field in our simulated service call.
                    timeout = retry and attempt == 1
                    request = inventory(recorder, message, delay_ms, timeout)
                    await asyncio.create_task(request, context=Context())
            except TimeoutError:
                if attempt == 2:
                    raise
                with recorder.span("backoff"):
                    recorder.now_ms += 20
            else:
                break
    return recorder.finished


def index_trace(spans: Sequence[Span]) -> tuple[Span, dict[int, Span]]:
    """Validate a single joined tree in expected linear time and space."""
    by_id = {span.context.span_id: span for span in spans}
    if len(by_id) != len(spans):
        raise ValueError("Duplicate span ID")
    roots = [span for span in spans if span.parent_id is None]
    if len(roots) != 1:
        raise ValueError("Expected exactly one root")
    root = roots[0]

    # Walk toward the root. Stop at any previously verified path, so each
    # edge is traversed once even for a chain thousands of spans deep.
    connected = {root.context.span_id}
    for span in spans:
        if span.context.trace_id != root.context.trace_id:
            raise ValueError("Mixed trace IDs")
        if span.start_ms < 0 or span.duration_ms < 0:
            raise ValueError("Invalid interval")
        path: set[int] = set()
        node = span
        while node.context.span_id not in connected:
            if node.context.span_id in path:
                raise ValueError("Parent cycle")
            path.add(node.context.span_id)
            parent = by_id.get(node.parent_id) if node.parent_id is not None else None
            if parent is None:
                raise ValueError("Missing parent span")
            # Valid for this joined simulation with a common clock. Separate
            # hosts may have clock skew, and detached work can outlive a root.
            if node.start_ms < parent.start_ms or node.end_ms > parent.end_ms:
                raise ValueError("Child outside parent interval")
            node = parent
        connected.update(path)
    return root, by_id


def sample(spans: Sequence[Span], slow_ms: int = 100) -> str:
    """Return the first matching policy reason for the entire trace."""
    if type(slow_ms) is not int or slow_ms <= 0:
        raise ValueError("Expected a positive integer threshold")
    root, _ = index_trace(spans)
    if any(span.failed for span in spans):
        return "error"
    if root.duration_ms >= slow_ms:
        return "slow"
    return "drop"


async def run_self_checks() -> None:
    fast, slow, recovered = await asyncio.gather(
        checkout("fast", 10),
        checkout("slow", 100),
        checkout("recovered", 15, retry=True),
    )
    assert sample(fast) == "drop"
    assert sample(slow) == "slow"
    assert sample(slow, 101) == "drop"
    assert sample(recovered) == "error"
    assert sample(list(reversed(recovered))) == "error"

    root, by_id = index_trace(recovered)
    assert not root.failed and root.duration_ms == 50
    assert all(span.context.trace_id == "recovered" for span in recovered)
    assert len(by_id) == 6
    for span in recovered:
        if span.name == "inventory.read":
            assert span.parent_id is not None
            attempt = by_id[span.parent_id]
            assert attempt.name == ("attempt.1" if span.failed else "attempt.2")
            assert attempt.failed == span.failed
            assert attempt.parent_id == root.context.span_id

    # Two requests share one recorder. Each child must keep its own parent
    # across suspension. Both roots finish at the same virtual instant.
    shared = Recorder()

    async def handle(label: str) -> None:
        with shared.span("root", root=label) as parent:
            await asyncio.sleep(0)
            with shared.span("child") as child:
                assert child.trace_id == label
            assert shared.current.get() == parent
        assert shared.current.get() is None

    await asyncio.gather(handle("blue"), handle("green"))
    for label in ("blue", "green"):
        group = [s for s in shared.finished if s.context.trace_id == label]
        assert len(group) == 2
        index_trace(group)

    # Cancellation must leave evidence and restore the calling task's context.
    cancelled = Recorder()
    try:
        with cancelled.span("checkout", root="cancel"):
            raise asyncio.CancelledError
    except asyncio.CancelledError:
        assert cancelled.current.get() is None
        assert sample(cancelled.finished) == "error"
    else:
        raise AssertionError("Cancellation was swallowed")

    read, attempt, entry = fast
    foreign = replace(read, context=Carrier("other", read.context.span_id))
    cycle = replace(attempt, parent_id=read.context.span_id)
    for broken in (
        [],
        [read, entry],
        fast + fast,
        [foreign, attempt, entry],
        [read, cycle, entry],
        [replace(read, end_ms=11), attempt, entry],
    ):
        try:
            sample(broken)
        except ValueError:
            pass
        else:
            raise AssertionError("Malformed trace accepted")


async def demo() -> None:
    await run_self_checks()
    print("Trace       Root time   Decision")
    for spans in (
        await checkout("fast", 10),
        await checkout("slow", 100),
        await checkout("recovered", 15, retry=True),
    ):
        root, _ = index_trace(spans)
        print(f"{root.context.trace_id:10} {root.duration_ms:6} ms   {sample(spans)}")
        if root.context.trace_id == "recovered":
            print("  ID  Parent  Operation         Interval (ms)  Outcome")
            for span in sorted(spans, key=lambda item: item.context.span_id):
                parent = span.parent_id if span.parent_id is not None else "-"
                outcome = "error" if span.failed else "ok"
                print(
                    f"  {span.context.span_id:2}  {parent:>6}  {span.name:16} "
                    f"{span.start_ms:3} .. {span.end_ms:3}       {outcome}"
                )


# Practice and solution guidance
# ------------------------------
# 1. Add all six durations in the recovered trace. Why does the sum reach
#    130 ms? Each 15 ms read appears inside its attempt and inside checkout.
#    The customer waits 15 + 20 + 15 = 50 ms. Measure the root for latency.
#
# 2. Raise the retrying read time to 40 ms. Predict the decision at 100 ms.
#    Both rules match. The error rule wins. Change the order and test again.
#
# 3. Remove the client span around attempt 1 on paper. What becomes the
#    parent of inventory.read? Pass the active checkout ID in the message.
#    Simply deleting the finished attempt leaves an orphaned server span.
#
# Expert mini-project: build a bounded collector for interleaved exports.
# Accept spans in arbitrary order plus a trusted final span count per trace.
# Hold at most 20 traces of 10 spans each and expire after 500 ms from first
# arrival. Inject the clock. Replay the demo with roots arriving first.
#
# Solution sketch: key pending groups by trace ID and deduplicate by span ID.
# Reject conflicting copies. Check expiry before each insert and on idle ticks.
# On reaching the declared count, validate the tree, decide once, export all
# retained spans together and free the group. Track incomplete, invalid and
# capacity drops separately. Cache recent decisions with a size and time limit
# to suppress late duplicates. Test a missing child at 499/500 ms, a full
# collector, and redelivery after export. Explain the replay risk after expiry.


if __name__ == "__main__":
    asyncio.run(demo())
