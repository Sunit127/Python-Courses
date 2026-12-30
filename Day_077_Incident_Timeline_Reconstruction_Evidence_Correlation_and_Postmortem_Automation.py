"""Day 77: Incident timeline reconstruction, evidence correlation, and postmortem automation.

A release appears in two checkout incident reports. Did the team deploy
twice? Reconstruct Day 76's demo from shuffled exports and count the
distinct release IDs. Run this file with Python 3.11+ and the standard library.

Teaching notes
--------------
* Use one batch per (environment, service, objective) on a shared minute
  clock. Record each Day 76 Action with the minute passed to advance().
  Its episode field holds the OPENING minute. Confusing these two clocks
  makes every resolution look instantaneous.
* A source owns its IDs. Collapse exact retries and reject conflicting
  copies before building any reports. Rebuild the batch when evidence
  arrives late. A stable tie-breaker makes the output reproducible even
  when the order within a minute is unknown.
* Join actions by episode. Join observations by time using a sorted index
  and two binary searches per episode. A release in a lookback window is
  a lead for review. Establishing cause requires a separate investigation.
* Assume complete action history through an inclusive cutoff. An open
  incident has an unknown final duration. Missing observations are possible,
  and a resolution only tells us when the alert policy closed the episode.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Iterable
from dataclasses import dataclass, replace
from operator import attrgetter


@dataclass(frozen=True)
class Event:
    """Use short, reviewed identifiers and labels from the source export."""

    source: str
    ref: str
    minute: int
    label: str
    episode: int | None = None

    def __post_init__(self) -> None:
        for value in (self.source, self.ref, self.label):
            if type(value) is not str or not value or any(c.isspace() for c in value):
                raise ValueError("Expected a nonempty token")
        if type(self.minute) is not int or self.minute < 0:
            raise ValueError("Expected a nonnegative integer minute")
        if self.source == "alerts":
            if type(self.episode) is not int or not 0 <= self.episode <= self.minute:
                raise ValueError("Expected a valid Day 76 opening minute")
        elif self.episode is not None:
            raise ValueError("Only alert actions carry episode numbers")


@dataclass(frozen=True)
class Report:
    opened: int
    resolved: int | None
    timeline: tuple[Event, ...]


def reconstruct(
    events: Iterable[Event], *, through: int, lookback: int = 2
) -> tuple[Report, ...]:
    """Join one stream's actions to context in [opened - lookback, end]."""
    for value in (through, lookback):
        if type(value) is not int or value < 0:
            raise ValueError("Expected nonnegative integer minutes")

    unique: dict[tuple[str, str], Event] = {}
    for event in events:
        if event.minute > through:
            raise ValueError("Event beyond the export cutoff")
        key = (event.source, event.ref)
        if unique.setdefault(key, event) != event:
            raise ValueError(f"Conflicting evidence for {key}")

    # Sorting once also sorts each subsequence. A source ID breaks ties
    # for display only. Day 76 emits at most one action per tick.
    episodes: dict[int, list[Event]] = {}
    context: list[Event] = []
    order = attrgetter("minute", "source", "ref")
    for event in sorted(unique.values(), key=order):
        if event.episode is None:
            context.append(event)
        else:
            episodes.setdefault(event.episode, []).append(event)

    minutes = [item.minute for item in context]
    reports = []
    previous_end = -1
    for opened, actions in episodes.items():
        resolved = validate_episode(opened, actions)
        if opened <= previous_end:
            raise ValueError("Overlapping episodes in one alert stream")
        end = through if resolved is None else resolved
        previous_end = end

        # bisect_right keeps observations at the exact closing minute.
        left = bisect_left(minutes, opened - lookback)
        right = bisect_right(minutes, end)
        timeline = sorted(actions + context[left:right], key=order)
        reports.append(Report(opened, resolved, tuple(timeline)))
    return tuple(reports)


def validate_episode(opened: int, actions: list[Event]) -> int | None:
    """Check the visible Day 76 action sequence. Acks are absent from this log."""
    first, *rest = actions
    if first.minute != opened or first.label not in ("ticket", "page"):
        raise ValueError("Missing opening ticket or page")

    page = opened if first.label == "page" else None
    backup_sent = False
    last = opened
    for position, action in enumerate(rest, start=1):
        minute = action.minute
        if minute <= last:
            raise ValueError("Multiple actions in one minute")
        if action.label == "page" and page is None:
            page = minute
        elif action.label == "backup" and page is not None and not backup_sent:
            if minute != page + 3:
                raise ValueError("Backup outside the Day 76 deadline")
            backup_sent = True
        elif action.label == "resolve" and position == len(actions) - 1:
            # The first clear may precede a backup, which can occur on a clear.
            earliest = (page if page is not None else opened) + 2
            if minute < earliest:
                raise ValueError("Recovery requires two clear readings")
            return minute
        else:
            raise ValueError("Unexpected action or action after resolution")
        last = minute
    return None


def draft(report: Report) -> str:
    """Produce a plain-text review draft with a reference for every entry."""
    if report.resolved is None:
        status = "open at cutoff"
    else:
        status = f"resolved after {report.resolved - report.opened} min"
    lines = [f"Episode #{report.opened} | {status}"]
    for event in report.timeline:
        role = "action" if event.episode is not None else "context"
        citation = f"[{event.source}/{event.ref}]"
        lines.append(f"  t={event.minute:02}  {role:7} {event.label} {citation}")
    lines.append("Review: What customer impact can we verify? Which evidence is missing?")
    return "\n".join(lines)


def sample() -> tuple[Event, ...]:
    """Day 76's checkout actions plus synthetic observations in arrival order."""
    release = Event("deploy", "17", 5, "checkout-v2")
    return (
        Event("alerts", "b", 1, "page", 0),
        Event("alerts", "a", 0, "ticket", 0),
        Event("metrics", "17", 4, "coverage-gap"),
        Event("alerts", "c", 4, "backup", 0),
        release,
        Event("alerts", "e", 7, "page", 7),
        Event("alerts", "d", 6, "resolve", 0),
        release,
        Event("trace", "42", 2, "slow-checkout"),  # Late export.
    )


def demo() -> None:
    rows = sample()
    print("Before the late trace arrives:")
    print(draft(reconstruct(rows[:-1], through=7)[0]))
    print("\nRebuilt checkout reports:")
    for report in reconstruct(rows, through=7):
        print(draft(report))


def run_self_checks() -> None:
    rows = sample()
    closed, active = reconstruct(iter(rows), through=7)
    assert reconstruct(reversed(rows), through=7) == (closed, active)
    assert reconstruct([], through=0) == ()
    assert closed.resolved == 6 and active.resolved is None
    assert [e.label for e in closed.timeline] == [
        "ticket", "page", "slow-checkout", "backup", "coverage-gap",
        "checkout-v2", "resolve",
    ]
    assert [e.label for e in active.timeline] == ["checkout-v2", "page"]
    assert "resolved after 6 min" in draft(closed)
    assert "open at cutoff" in draft(active)
    assert "[trace/42]" not in draft(reconstruct(rows[:-1], through=7)[0])

    at_close = Event("metrics", "18", 6, "fast")
    first, second = reconstruct((*rows, at_close), through=7, lookback=0)
    assert first.timeline[-1] == at_close
    assert second.timeline == (rows[5],)

    for invalid in (
        (*rows, replace(rows[4], minute=6)),  # Same release ID, changed time.
        (rows[0],),                           # Missing ticket.
        (rows[1], rows[5]),                   # Reopened before closure.
        (rows[1], rows[0], replace(rows[3], minute=3)),
        (rows[1], replace(rows[6], minute=1)),
    ):
        try:
            reconstruct(invalid, through=7)
        except ValueError:
            continue
        raise AssertionError("Invalid history accepted")


# Practice and solution guidance
# ------------------------------
# 1. Count releases across both reports. Build a set of (source, ref) for
#    deploy events. Expect one release. Why would a set of ref alone lose
#    evidence if you included metrics too?
#
# 2. Rebuild with lookback=1. Predict which report loses checkout-v2.
#    Episode 7 now starts its search at minute 6. The earlier report still
#    includes minute 5. Try adding a release exactly at minute 6.
#
# 3. Adapt Day 76's demo. Whenever action exists, yield Event("alerts",
#    str(minute), minute, action.kind, action.episode). Compare these rows
#    with sample() by (minute, label, episode), ignoring synthetic IDs.
#    Explain why time to acknowledgement cannot be read from these actions.
#
# Expert project: publish a revision history for the review team.
# Store immutable source events in SQLite (Day 18). Scope every key by
# environment, service and objective. In a transaction, check conflicting
# IDs, rebuild affected drafts and append a revision only if its text
# changed. Keep human conclusions in a separate table linked to a revision.
# Include the cutoff and lookback in the audit record. Replay the sample
# without the trace, then with it, then with it again. Expect two versions
# for episode 0 and one for episode 7. Inject a conflict and check rollback.
#
# Performance extension: profile many overlapping lookbacks. For n unique
# events, sorting costs O(n log n). Each window lookup costs O(log n) plus
# copying matches. Replace the per-report sort with heapq.merge of the two
# ordered sequences for linear work in the number of displayed rows. Compare
# exact drafts and measure runtime on both narrow and wide windows.


if __name__ == "__main__":
    run_self_checks()
    demo()
