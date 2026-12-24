"""Day 71: Distributed rate limits, quota enforcement, and retry-storm containment.

Day 70 decides who gets the next free slot. Now imagine two gateways that
finish each job in a millisecond. Even with one slot each, they could start
2,000 jobs per second. How do we enforce one rate across both gateways?

Run with Python 3.11+ and the standard library. Each experiment creates a
temporary SQLite database. All times are simulated. No network or sleeps.

Teaching notes
--------------
* Give each gateway its own six-token bucket and two gateways can spend twelve
  tokens immediately. Give them one shared authority and the burst stays six.
  We model separate gateways with independent connections on one machine.
* A bucket starts full, refills at r tokens per second and caps at capacity B.
  Over any interval of length t seconds, it can admit at most B + r*t units.
  This allows bursts. A contractual calendar-day quota needs a separate counter.
* For each start, spend one global and one tenant token. Repeated attempts also
  spend a shared retry token. The gateway derives the tenant and attempt type
  from trusted state. A caller who can label every retry as new defeats the cap.
* Read, refill, test and debit all applicable buckets in one transaction.
  A refusal costs zero. A successful start consumes its tokens even if the
  downstream operation fails. Refunding failures would fuel the outage.
* Return the longest refill delay across the exhausted buckets. Many clients
  may observe the same delay. Add jitter AFTER that minimum and bound attempts
  by a deadline. The next admission check can still fail.

The exercise uses one ordered clock shared by both gateways. In deployment,
put the clock and atomic decision at the quota service. A process-local lock
cannot coordinate hosts. A store outage here propagates to the caller, which
must withhold admission. Giving each isolated replica a fresh bucket would
multiply capacity during the outage.
"""

from __future__ import annotations

import heapq
import sqlite3
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from threading import Barrier

# One token = 1,000 credits. At 4 tokens/second we earn 4 credits/ms.
# Keep fractional tokens between calls. Rounding each refill loses progress.
UNIT = 1_000


@dataclass(frozen=True)
class Limit:
    burst: int
    per_second: int


LIMITS = {
    "global": Limit(6, 4),
    "blue": Limit(4, 2),
    "green": Limit(4, 2),
    "retries": Limit(2, 1),
}
TENANTS = ("blue", "green")


@dataclass(frozen=True)
class Decision:
    allowed: bool
    wait_ms: int = 0
    blockers: tuple[str, ...] = ()


def initialize(path: Path) -> None:
    """Provision the fixed set of keys once at simulated time zero."""
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(
            "CREATE TABLE buckets (name TEXT PRIMARY KEY, "
            "credits INTEGER NOT NULL CHECK (credits >= 0), "
            "updated_ms INTEGER NOT NULL)"
        )
        db.executemany(
            "INSERT INTO buckets VALUES (?, ?, 0)",
            [(name, limit.burst * UNIT) for name, limit in LIMITS.items()],
        )


class Gateway:
    """Use a fresh connection per decision, even across worker threads."""

    def __init__(self, path: Path, clock_ms: Callable[[], int]) -> None:
        self.path = path
        self.clock_ms = clock_ms

    def admit(self, tenant: str, *, retry: bool = False) -> Decision:
        if tenant not in TENANTS or type(retry) is not bool:
            raise ValueError("Expected a known tenant and a boolean retry flag")
        keys = ("global", tenant, "retries") if retry else ("global", tenant)

        # Take the writer slot BEFORE reading. The inner context commits on
        # success or rolls back on error. The outer one closes the connection.
        with closing(sqlite3.connect(self.path, timeout=2.0)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            now = self.clock_ms()
            if type(now) is not int or now < 0:
                raise ValueError("Expected non-negative integer milliseconds")

            balances = {}
            waits = {}
            for key in keys:
                credits, updated = db.execute(
                    "SELECT credits, updated_ms FROM buckets WHERE name = ?", (key,)
                ).fetchone()
                if now < updated:
                    raise ValueError("Authority clock moved backwards")

                limit = LIMITS[key]
                earned = (now - updated) * limit.per_second
                balances[key] = min(limit.burst * UNIT, credits + earned)
                missing = UNIT - balances[key]
                if missing > 0:
                    # Ceiling division keeps the earliest retry from rounding down.
                    waits[key] = (missing + limit.per_second - 1) // limit.per_second

            if waits:
                # No writes: the next call recomputes from the last committed time.
                return Decision(False, max(waits.values()), tuple(waits))

            db.executemany(
                "UPDATE buckets SET credits = ?, updated_ms = ? WHERE name = ?",
                [(balances[key] - UNIT, now, key) for key in keys],
            )
            return Decision(True)


@dataclass(frozen=True)
class Report:
    completed: int
    retries_sent: int
    retries_admitted: int
    peak_retries_per_100ms: int


def simulate(jitter_ms: int) -> Report:
    """Replay 24 repeat-safe reads. Each gets at most two retries before 3 s."""
    if type(jitter_ms) is not int or jitter_ms < 0:
        raise ValueError("Jitter must be a non-negative integer")

    rng = Random(71)  # Reproduce the same client choices for class discussion.
    with TemporaryDirectory() as directory:
        path = Path(directory) / "quota.db"
        initialize(path)
        now = 0
        gateways = (Gateway(path, lambda: now), Gateway(path, lambda: now))
        # Heap entries sort by arrival time, then client ID, then attempt index.
        pending = [(0, client, 0) for client in range(24)]
        arrivals: dict[int, int] = {}
        completed = sent = admitted = 0

        while pending:
            now, client, attempt = heapq.heappop(pending)
            tenant = TENANTS[client % 2]
            gateway = gateways[(client // 2 + attempt) % 2]
            if attempt:
                sent += 1
                window = now // 100
                arrivals[window] = arrivals.get(window, 0) + 1

            decision = gateway.admit(tenant, retry=attempt > 0)
            if decision.allowed:
                completed += 1
                if attempt:
                    admitted += 1
            elif attempt < 2:
                next_ms = now + decision.wait_ms + rng.randint(0, jitter_ms)
                if next_ms < 3_000:
                    heapq.heappush(pending, (next_ms, client, attempt + 1))

        return Report(completed, sent, admitted, max(arrivals.values(), default=0))


def independent_burst() -> int:
    """Counterexample: each gateway believes it owns the entire allowance."""
    with TemporaryDirectory() as directory:
        total = 0
        for region in ("east", "west"):
            path = Path(directory) / f"{region}.db"
            initialize(path)
            gateway = Gateway(path, lambda: 0)
            for tenant in TENANTS:
                total += sum(gateway.admit(tenant).allowed for _ in range(4))
        return total


def run_self_checks() -> int:
    with TemporaryDirectory() as directory:
        path = Path(directory) / "boundary.db"
        initialize(path)
        now = 0
        east = Gateway(path, lambda: now)
        west = Gateway(path, lambda: now)

        for invalid in ("unknown", "global", "retries"):
            try:
                east.admit(invalid)
            except ValueError:
                pass
            else:
                raise AssertionError("Only configured tenants may spend quota")

        for _ in range(4):
            assert east.admit("blue").allowed
        assert west.admit("blue") == Decision(False, 500, ("blue",))
        # The refusal left both remaining global tokens available.
        assert west.admit("green").allowed
        assert east.admit("green").allowed
        assert west.admit("blue") == Decision(False, 500, ("global", "blue"))

        now = 499
        assert east.admit("blue").wait_ms == 1
        assert east.admit("green").allowed
        now = 500
        assert west.admit("blue").allowed  # Includes the last 1 ms of refill.
        now = 499
        try:
            west.admit("green")
        except ValueError:
            pass
        else:
            raise AssertionError("A stale clock could mint credits twice")

        now = 60_000
        assert east.admit("green", retry=True).allowed
        assert west.admit("blue", retry=True).allowed
        assert east.admit("green", retry=True) == Decision(False, 1_000, ("retries",))
        assert west.admit("green").allowed  # Fresh work still has capacity.

        now += 999
        assert west.admit("blue", retry=True).wait_ms == 1
        now += 1
        assert east.admit("green", retry=True).allowed

        # Expert mini-project: race two independent writers at the same instant.
        # Each wants four starts. Only six can commit, in any interleaving.
        race_path = Path(directory) / "race.db"
        initialize(race_path)
        start = Barrier(2, timeout=5)

        def burst(tenant: str) -> int:
            gateway = Gateway(race_path, lambda: 0)
            start.wait()
            return sum(gateway.admit(tenant).allowed for _ in range(4))

        with ThreadPoolExecutor(max_workers=2) as pool:
            counts = list(pool.map(burst, TENANTS))
        assert sum(counts) == 6 and min(counts) >= 2
        return sum(counts)


def demo() -> None:
    shared = run_self_checks()
    local = independent_burst()
    assert local == 12
    print(f"Initial starts with separate stores: {local}, with a shared store: {shared}")
    synchronized = simulate(0)
    spread = simulate(500)
    print("All checks passed. Results for 24 simultaneous reads:")
    print("Same delay: ", synchronized)
    print("With jitter:", spread)
    for report in (synchronized, spread):
        # Six initial starts plus a retry burst of two and at most two refills.
        assert report.completed == 6 + report.retries_admitted
        assert report.retries_admitted <= 4
        assert report.retries_sent <= 18 * 2
    assert spread.peak_retries_per_100ms < synchronized.peak_retries_per_100ms


# Practice and solution guidance
# ------------------------------
# 1. Predict the first retry time after four blue and two green starts at t=0.
#    Global needs 250 ms and blue needs 500 ms. A blue request waits 500 ms.
#    Change the global rate to 3/s on paper. Its delay rounds up to 334 ms.
#
# 2. Why count retries sent AND retries admitted? Compare the two printed rows.
#    The gateway checks every arrival. Only admitted attempts reach the dependency.
#    Jitter can reduce the peak at the gateway even when throughput barely moves.
#    Vary the seed and histogram width to see how sensitive the peak is.
#
# 3. Add a two-token export cost. Validate the cost against every applicable
#    capacity, use cost * UNIT for demand and debit, and decide whether retry
#    credits count attempts or units. Test a refusal with one token left.
#
# Expert challenge: extend the writer race into a failure-injection test.
# Install a temporary SQLite trigger that aborts the tenant update after the
# global debit. Catch the exception outside admit(), compare all rows from a
# new connection with a pre-call snapshot, then remove the trigger and replay.
# A passing solution proves rollback and recovery. For a remote authority, also
# discuss a lost reply AFTER commit. Deduplicate quota RPCs by attempt ID with
# bounded retention, and give each actual downstream retry a new attempt ID.
# A quota receipt alone cannot guarantee exactly-once business effects.


if __name__ == "__main__":
    demo()
