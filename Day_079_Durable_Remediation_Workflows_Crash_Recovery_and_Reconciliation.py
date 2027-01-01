"""Day 79: Durable remediation workflows, crash recovery, and reconciliation.

The checkout worker accepted Day 78's change from 40 to 30 items. The
controller died before it could print "applied r13". Should a replacement
start again, restore 40, or measure checkout health?

Run this file with Python 3.11+ and the standard library. Each example
uses a temporary SQLite database. Closing and reopening it simulates
losing all controller memory after a commit.

Teaching notes
--------------
* A journal row names the next check. Commit the change and its pending
  check together. After restart, look up (worker, starting revision).
  Repeat a read-only probe if its answer was lost. Replaying the write
  could undo someone else's work.
* Reconciliation compares the journal's expected revision with the live
  one. Check again under a write lock AFTER probing. An operator can set
  the very same size at a newer revision. Discard the stale observation.
* Follow the two paths on paper. A healthy apply ends at r13. A failed
  or unavailable reading commits a restore at r14 and a recovery check.
  A second failure ends in escalation. Terminal decisions are historical
  evidence, so replaying them never touches the worker.
* This lab starts with an exact plan already approved under Day 78's
  policy. Only admission needs that approval. Every writer increments
  the revision. All controllers use a fresh connection per step.
  A remote worker cannot share this SQLite transaction. Day 80 will
  explore the gap between committing a command and delivering it.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory


@dataclass(frozen=True)
class ApprovedPlan:
    worker: str
    revision: int
    before: int
    target: int
    reviewer: str

    def __post_init__(self) -> None:
        for name in (self.worker, self.reviewer):
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Missing worker or reviewer")
        if type(self.revision) is not int or self.revision < 0:
            raise ValueError("Expected a nonnegative revision")
        if type(self.before) is not int or type(self.target) is not int:
            raise ValueError("Batch sizes must be integers")
        if not 1 <= self.target < self.before <= 100 or self.before - self.target > 10:
            raise ValueError("Reduce a batch of at most 100 by 1 to 10 items")

    @property
    def key(self) -> tuple[str, int]:
        return self.worker, self.revision


def initialize(path: Path) -> None:
    """Seed one checkout worker in a fresh lab database."""
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE worker (
                name TEXT PRIMARY KEY,
                revision INTEGER NOT NULL,
                size INTEGER NOT NULL CHECK (size BETWEEN 1 AND 100)
            );
            INSERT INTO worker VALUES ('checkout', 12, 40);

            CREATE TABLE attempt (
                worker TEXT NOT NULL,
                start INTEGER NOT NULL,
                original INTEGER NOT NULL,
                target INTEGER NOT NULL,
                reviewer TEXT NOT NULL,
                applied INTEGER NOT NULL,
                restored INTEGER,
                phase TEXT NOT NULL CHECK (phase IN
                    ('check apply', 'check recovery', 'verified', 'recovered', 'escalate')),
                apply_result TEXT,
                recovery_result TEXT,
                PRIMARY KEY (worker, start)
            );
        """)


def admit(path: Path, plan: ApprovedPlan) -> None:
    """Start once. The caller must authorize a new plan before admission."""
    with closing(sqlite3.connect(path, isolation_level=None)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        prior = db.execute(
            "SELECT original, target, reviewer FROM attempt WHERE worker=? AND start=?",
            plan.key,
        ).fetchone()
        if prior is not None:
            if prior != (plan.before, plan.target, plan.reviewer):
                raise ValueError("Attempt key already belongs to a different plan")
            return

        changed = db.execute(
            "UPDATE worker SET size=?, revision=revision+1 "
            "WHERE name=? AND revision=? AND size=?",
            (plan.target, *plan.key, plan.before),
        )
        if changed.rowcount != 1:
            raise ValueError("Stale or missing worker")
        db.execute(
            "INSERT INTO attempt (worker, start, original, target, reviewer, applied, phase) "
            "VALUES (?, ?, ?, ?, ?, ?, 'check apply')",
            (*plan.key, plan.before, plan.target, plan.reviewer, plan.revision + 1),
        )


def reconcile(
    path: Path, key: tuple[str, int], probe: Callable[[str, int], bool | None]
) -> str:
    """Advance at most one phase. A competing controller may finish first."""
    with closing(sqlite3.connect(path, isolation_level=None)) as db:
        row = db.execute(
            """SELECT phase, COALESCE(restored, applied), original, revision
               FROM attempt JOIN worker ON worker.name = attempt.worker
               WHERE worker=? AND start=?""",
            key,
        ).fetchone()
        if row is None:
            raise KeyError(key)
        phase, expected, original, live = row
        if phase not in ("check apply", "check recovery"):
            return phase

        # No transaction spans this call. Even another controller can run.
        result = "drift"
        if live == expected:
            try:
                reading = probe(key[0], expected)
            except OSError:
                reading = None
            if reading is True:
                result = "healthy"
            elif reading is False:
                result = "unhealthy"
            else:
                result = "unknown"

        with db:
            db.execute("BEGIN IMMEDIATE")
            current = db.execute(
                "SELECT phase FROM attempt WHERE worker=? AND start=?", key
            ).fetchone()[0]
            if current != phase:
                return current  # Our sample is obsolete. The winner owns the decision.

            revision = db.execute(
                "SELECT revision FROM worker WHERE name=?", (key[0],)
            ).fetchone()[0]
            if revision != expected:
                result = "drift"

            if phase == "check recovery":
                outcome = "recovered" if result == "healthy" else "escalate"
                db.execute(
                    "UPDATE attempt SET phase=?, recovery_result=? WHERE worker=? AND start=?",
                    (outcome, result, *key),
                )
                return outcome

            restored = None
            if result == "healthy":
                outcome = "verified"
            elif result == "drift":
                outcome = "escalate"
            else:
                # The write lock protects the revision check through commit.
                changed = db.execute(
                    "UPDATE worker SET size=?, revision=revision+1 WHERE name=? AND revision=?",
                    (original, key[0], expected),
                )
                if changed.rowcount != 1:
                    raise RuntimeError("Lost the checked revision")
                restored = expected + 1
                outcome = "check recovery"
            db.execute(
                "UPDATE attempt SET phase=?, apply_result=?, restored=? WHERE worker=? AND start=?",
                (outcome, result, restored, *key),
            )
            return outcome


def inspect_attempt(path: Path, key: tuple[str, int]) -> tuple:
    with closing(sqlite3.connect(path)) as db:
        return db.execute(
            """SELECT phase, revision, size, apply_result, recovery_result
               FROM attempt JOIN worker ON worker.name = attempt.worker
               WHERE worker=? AND start=?""",
            key,
        ).fetchone()


def demo() -> None:
    plan = ApprovedPlan("checkout", 12, 40, 30, "maya")
    with TemporaryDirectory() as folder:
        path = Path(folder) / "lab.db"
        initialize(path)
        admit(path, plan)
        print("After apply:", inspect_attempt(path, plan.key))
        # A replacement controller has only the database and the attempt key.
        for healthy in (False, True, False):
            reconcile(path, plan.key, lambda name, rev: healthy)
            print("After restart:", inspect_attempt(path, plan.key))


def run_self_checks() -> None:
    plan = ApprovedPlan("checkout", 12, 40, 30, "maya")

    def unexpected(name: str, revision: int) -> bool:
        raise AssertionError("Unexpected probe")

    def timeout(name: str, revision: int) -> bool:
        raise TimeoutError

    with TemporaryDirectory() as folder:
        path = Path(folder) / "rollback.db"
        initialize(path)
        admit(path, plan)
        admit(path, plan)
        assert inspect_attempt(path, plan.key) == ("check apply", 13, 30, None, None)
        reconcile(path, plan.key, timeout)
        assert inspect_attempt(path, plan.key) == ("check recovery", 14, 40, "unknown", None)
        reconcile(path, plan.key, lambda name, rev: rev == 14)
        for _ in range(2):
            admit(path, plan)
            reconcile(path, plan.key, unexpected)
            assert inspect_attempt(path, plan.key) == ("recovered", 14, 40, "unknown", "healthy")

        path = Path(folder) / "race.db"
        initialize(path)
        admit(path, plan)

        def competing_check(name: str, revision: int) -> bool:
            reconcile(path, plan.key, lambda n, r: True)
            return False  # This late answer must not trigger a restore.

        reconcile(path, plan.key, competing_check)
        assert inspect_attempt(path, plan.key) == ("verified", 13, 30, "healthy", None)

        path = Path(folder) / "edit.db"
        initialize(path)
        admit(path, plan)

        def operator_edit(name: str, revision: int) -> bool:
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("UPDATE worker SET revision=revision+1, size=30 WHERE name=?", (name,))
            return True

        reconcile(path, plan.key, operator_edit)
        reconcile(path, plan.key, unexpected)
        assert inspect_attempt(path, plan.key) == ("escalate", 14, 30, "drift", None)


# Practice and solution guidance
# ------------------------------
# 1. Predict the last two demo rows. Why does the last False have no effect?
#    The recovery sample closes the attempt. Both rows show recovered at
#    r14 with evidence ('unhealthy', 'healthy'). Count actual probe calls.
#
# 2. Simulate losing a sample. Raise SystemExit inside the probe and
#    catch it in your test. Reopen and check that r13 still needs
#    verification. A timeout instead commits a rollback. Explain the difference.
#
# 3. Move operator_edit to the recovery probe. Expect r15 and escalation.
#    Then try a late controller whose rival already started recovery.
#    The phase check must discard the old result before checking for drift.
#
# Expert challenge: restart a fleet with a bounded scan.
# Add 1,000 workers, interrupt half after admission and half after rollback.
# Select pending rows in (worker, start) order, 25 at a time. Close the
# cursor before probing. Use the last pair as the next page boundary, then
# start a new sweep to revisit jobs that advanced to recovery. Index pending
# rows and inspect EXPLAIN QUERY PLAN. Compare probe counts and elapsed time
# across batch sizes. Inject a crash after each commit and prove that every
# verified outcome still has a healthy reading for the correct revision.


if __name__ == "__main__":
    run_self_checks()
    demo()
