"""Day 75: Service level indicators, rolling windows, and multi-window burn-rate alerts.

At 10:00 the checkout team fixes a slowdown. At 10:05 the last hour still
looks terrible. Should the on-call engineer get another page?

Run this file with Python 3.11+ and the standard library. Predict when each
rule clears. The demo uses a simulated clock and sends no notifications.

Teaching notes
--------------
* Reuse Day 74's final fleet histogram for /checkout. Our latency service
  level indicator (SLI) is the fraction of completed checkouts taking at
  most 100 ms. A fast failure still meets this latency target. Track
  availability separately as in Day 48.
* Our service level objective (SLO) is 99.9% over 30 days. For every 1,000
  requests we can afford one slow response. Six slow out of 1,000 means
  6x burn. Compute this from summed counts so busy minutes carry their
  share of the traffic. The alert windows estimate recent burn. Calculating
  the actual remaining budget requires the full 30 days of counts.
* Pick a page threshold from the fraction of budget you would tolerate
  spending in an hour. Assuming steady traffic, 2% of 720 hours gives
  14.4x. For a slower ticket rule, 5% over six hours gives 6x. These are
  example policies. Bursty traffic changes the share actually spent.
* Require both a long window (sustained impact) and a short one (still
  happening) to reach the same threshold. A single severe spike can lift
  both averages. Neither test proves continuous degradation.
* Feed one finalized bucket per minute. Pass None when coverage is missing
  and Counts(0, 0) for measured silence. A missing minute makes its window
  unknown until it expires. Report this to the telemetry owner separately.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from fractions import Fraction


ALLOWED_SLOW = Fraction(1, 1000)


@dataclass(frozen=True)
class Counts:
    """One complete minute of checkout observations."""

    slow: int
    total: int

    def __post_init__(self) -> None:
        if type(self.slow) is not int or type(self.total) is not int:
            raise ValueError("Use integer request counts")
        if not 0 <= self.slow <= self.total:
            raise ValueError("Slow requests must be a subset of all requests")


def checkout_counts(bounds_ms: tuple[int, ...], cells: tuple[int, ...]) -> Counts:
    """Read Day 74's disjoint cells, including its final open tail."""
    if bounds_ms != (50, 100, 250, 500) or len(cells) != 5:
        raise ValueError("Expected Day 74 checkout bins")
    if any(type(n) is not int or n < 0 for n in cells):
        raise ValueError("Invalid histogram count")
    # A request at exactly 100 ms belongs to the second cell.
    return Counts(sum(cells[2:]), sum(cells))


class Window:
    """Keep the last width ticks, including the one just received."""

    def __init__(self, width: int) -> None:
        if type(width) is not int or width <= 0:
            raise ValueError("Expected a positive number of minutes")
        self._width = width
        self._minutes: deque[Counts | None] = deque()
        self._slow = self._total = self._missing = 0

    def _account(self, sample: Counts | None, sign: int) -> None:
        if sample is None:
            self._missing += sign
        else:
            self._slow += sign * sample.slow
            self._total += sign * sample.total

    def push(self, sample: Counts | None) -> Fraction | str:
        """Return an exact burn multiple or the reason it is unavailable."""
        if sample is not None and not isinstance(sample, Counts):
            raise ValueError("Expected Counts or None")
        if len(self._minutes) == self._width:
            self._account(self._minutes.popleft(), -1)
        self._minutes.append(sample)
        self._account(sample, 1)

        if self._missing:
            return "missing"
        if len(self._minutes) < self._width:
            return "warming up"
        if not self._total:
            return "idle"
        return Fraction(self._slow, self._total) / ALLOWED_SLOW


@dataclass(frozen=True)
class Reading:
    short: Fraction | str
    long: Fraction | str
    decision: str

    def __str__(self) -> str:
        def label(rate: Fraction | str) -> str:
            return rate if isinstance(rate, str) else f"{float(rate):g}x"

        return f"{self.decision} (short {label(self.short)}, long {label(self.long)})"


class Rule:
    """Single writer. Use one instance per route and threshold."""

    def __init__(self, short: int, long: int, threshold: Fraction) -> None:
        self._short = Window(short)
        self._long = Window(long)
        if short >= long or not isinstance(threshold, Fraction) or threshold <= 0:
            raise ValueError("Use increasing windows and a positive Fraction")
        self._threshold = threshold
        self._last: int | None = None

    def tick(self, minute: int, sample: Counts | None) -> Reading:
        """Reject duplicate or skipped ticks before touching either window."""
        if type(minute) is not int or minute < 0:
            raise ValueError("Expected a nonnegative minute number")
        if self._last is not None and minute != self._last + 1:
            raise ValueError("Supply each minute once in order, using None for gaps")
        short = self._short.push(sample)
        long = self._long.push(sample)
        self._last = minute

        if isinstance(short, str) or isinstance(long, str):
            decision = "unknown"
        elif min(short, long) >= self._threshold:
            decision = "fire"
        else:
            decision = "clear"
        return Reading(short, long, decision)


def page_rule() -> Rule:
    return Rule(5, 60, Fraction(72, 5))


def ticket_rule() -> Rule:
    return Rule(30, 360, Fraction(6))


def demo() -> None:
    page = page_rule()
    ticket = ticket_rule()
    healthy = Counts(0, 1000)
    degraded = checkout_counts((50, 100, 250, 500), (740, 80, 160, 15, 5))

    # After 355 healthy minutes, five bad minutes end at 10:00.
    # 900 slow / 60,000 requests gives 15x. Will the page fire?
    for minute in range(365):
        sample = healthy if minute < 355 or minute >= 360 else degraded
        fast = page.tick(minute, sample)
        slow = ticket.tick(minute, sample)
        if minute in (359, 364):
            print(f"10:{minute - 359:02d} page {fast}, ticket {slow}")


def run_self_checks() -> None:
    assert checkout_counts((50, 100, 250, 500), (1, 1, 1, 1, 1)) == Counts(3, 5)
    window = Window(2)
    assert window.push(Counts(1, 1)) == "warming up"
    assert window.push(Counts(0, 999)) == 1  # Averaging rates gives 500x.
    assert window.push(None) == "missing"
    assert window.push(Counts(0, 0)) == "missing"
    assert window.push(Counts(0, 0)) == "idle"
    assert window.push(Counts(0, 1)) == 0

    rule = Rule(1, 2, Fraction(6))
    assert rule.tick(8, Counts(6, 1000)).decision == "unknown"
    for invalid in (
        lambda: Counts(True, 1),
        lambda: Counts(2, 1),
        lambda: checkout_counts((50, 100, 250, 500), (1, 2, -1, 1, 1)),
        lambda: Rule(5, 5, Fraction(1)),
        lambda: rule.tick(8, None),
        lambda: rule.tick(10, None),
    ):
        try:
            invalid()
        except ValueError:
            continue
        raise AssertionError("Invalid input accepted")

    assert rule.tick(9, Counts(6, 1000)).decision == "fire"
    assert rule.tick(10, Counts(0, 1000)).decision == "clear"
    assert rule.tick(11, Counts(6, 1000)).decision == "clear"
    assert rule.tick(12, None).decision == "unknown"


# Practice and solution guidance
# ------------------------------
# 1. At 10:05 the five bad minutes have left the short window. It reads
#    0x and clears the page even though the hour still reads 15x. Move
#    60 observations per bad minute from the third cell to the first.
#    Now 600 / 60,000 * 1,000 = 10x over the hour. Even with 120x in
#    the last five minutes at 10:00, the page stays clear.
#
# 2. Feed both rules 360 minutes of Counts(6, 1000). The ticket fires at
#    equality while the page stays clear. Replace minute 0 with None.
#    At minute 359 only the six-hour window still contains the gap.
#
# 3. What does one more quiet minute cost? Each window adds one bucket
#    and drops at most one. The number of counter updates per tick is
#    constant. Memory grows with the sum of window widths. Exact fraction
#    arithmetic also depends on the bit lengths of the counts.
#
# Expert project: test a streaming monitor against an independent replay.
# Generate a seeded day with uneven traffic, gaps and a brief outage.
# For each minute and width w, slice history[max(0, i + 1 - w):i + 1].
# Handle missing, partial and idle slices in that order. Recount slow
# and total requests from scratch. For a threshold p/q, compare
# slow * 1000 * q >= total * p. Check both rules at every tick.
# Record the first disagreement with its seed and minute. Then deliberately
# evict one tick early and show that the replay catches the regression.


if __name__ == "__main__":
    run_self_checks()
    demo()
