"""Day 80: Transactional outboxes, idempotent command delivery, and lost acknowledgments.

Checkout is at revision 12 with a batch size of 40. We send a reduction
to 30. The worker commits, but its reply disappears. On retry the worker
is already at revision 13. Why would checking the revision first give
the controller the wrong answer?

Run this file with Python 3.11+ and the standard library. Two temporary
SQLite files stand in for separate services. A Python call carries the
command across the boundary. Each operation opens a fresh connection.

Teaching notes
--------------
1. Day 79 could change the worker and its journal in one transaction.
   Here the controller commits an approved request and a pending outbox
   row together. A relay reads committed work and closes the connection
   before sending. Marking it delivered before sending could lose work.
2. Day 37 introduced deduplication. Today we also need the original
   decision. The worker checks its receipt FIRST. For a new ID, it
   conditionally changes the batch and records "applied" or "stale"
   in one transaction. A duplicate gets the saved answer, even if
   someone has edited the worker since. Reusing an ID with different
   instructions is an error.
3. A timeout leaves the controller uncertain. Retry the same command.
   Both outcomes finish delivery. Only "applied" permits a health
   check at the expected revision + 1. Day 79's drift check still matters.
   A receipt proves what happened then, not what is running now.

Assume trusted peers, one controller database and one worker database.
The caller supplies an already approved plan and a stable ID. Keep
receipts for the full replay window. Retrying pending rows can deliver
a command many times. The effect here is a local database write, so it
can commit with its receipt. An external API would need its own replay
contract. The caller drives retries explicitly in this lab.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal


@dataclass(frozen=True)
class Command:
    command_id: str
    worker: str
    revision: int
    before: int
    target: int

    def __post_init__(self) -> None:
        for label in (self.command_id, self.worker):
            if not isinstance(label, str) or not label.strip():
                raise ValueError("Missing command ID or worker")
        if type(self.revision) is not int or not 0 <= self.revision < 2**63 - 1:
            raise ValueError("Revision must leave space for one SQLite increment")
        if type(self.before) is not int or type(self.target) is not int:
            raise ValueError("Expected integer batch sizes")
        if not 1 <= self.target < self.before <= 100 or self.before - self.target > 10:
            raise ValueError("Reduce a batch of at most 100 by 1 to 10 items")

    @property
    def payload(self) -> tuple[str, int, int, int]:
        return self.worker, self.revision, self.before, self.target


@dataclass(frozen=True)
class Receipt:
    command: Command
    outcome: Literal["applied", "stale"]


def initialize(controller: Path, worker: Path) -> None:
    """Create two fresh stores for a single lab run."""
    with closing(sqlite3.connect(controller)) as db:
        db.executescript("""
            CREATE TABLE request (
                id TEXT PRIMARY KEY, worker TEXT NOT NULL, revision INTEGER NOT NULL,
                original INTEGER NOT NULL, target INTEGER NOT NULL
            );
            CREATE TABLE outbox (
                id TEXT PRIMARY KEY REFERENCES request(id),
                outcome TEXT CHECK (outcome IN ('applied', 'stale'))
            );
        """)
    with closing(sqlite3.connect(worker)) as db:
        db.executescript("""
            CREATE TABLE batch (
                worker TEXT PRIMARY KEY, revision INTEGER NOT NULL,
                size INTEGER NOT NULL CHECK (size BETWEEN 1 AND 100)
            );
            INSERT INTO batch VALUES ('checkout', 12, 40);
            CREATE TABLE receipt (
                id TEXT PRIMARY KEY, worker TEXT NOT NULL, revision INTEGER NOT NULL,
                original INTEGER NOT NULL, target INTEGER NOT NULL,
                outcome TEXT NOT NULL CHECK (outcome IN ('applied', 'stale'))
            );
        """)


def submit(controller: Path, command: Command) -> None:
    """Persist the plan and its delivery obligation, or replay an exact submission."""
    with closing(sqlite3.connect(controller, isolation_level=None)) as db, db:
        db.execute("PRAGMA foreign_keys = ON")
        db.execute("BEGIN IMMEDIATE")
        prior = db.execute(
            "SELECT worker, revision, original, target FROM request WHERE id=?",
            (command.command_id,),
        ).fetchone()
        if prior is not None:
            if prior != command.payload:
                raise ValueError("Command ID already assigned to another plan")
            return
        db.execute("INSERT INTO request VALUES (?, ?, ?, ?, ?)",
                   (command.command_id, *command.payload))
        db.execute("INSERT INTO outbox (id) VALUES (?)", (command.command_id,))


def receive(worker: Path, command: Command) -> Receipt:
    """Serialize the receipt lookup, conditional effect and decision."""
    with closing(sqlite3.connect(worker, isolation_level=None)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        prior = db.execute(
            "SELECT worker, revision, original, target, outcome FROM receipt WHERE id=?",
            (command.command_id,),
        ).fetchone()
        if prior is not None:
            if prior[:4] != command.payload:
                raise ValueError("Command ID conflicts with a saved receipt")
            return Receipt(command, prior[4])

        changed = db.execute(
            """UPDATE batch SET size=?, revision=revision+1
               WHERE worker=? AND revision=? AND size=?""",
            (command.target, command.worker, command.revision, command.before),
        )
        outcome: Literal["applied", "stale"] = "applied" if changed.rowcount else "stale"
        db.execute(
            "INSERT INTO receipt VALUES (?, ?, ?, ?, ?, ?)",
            (command.command_id, *command.payload, outcome),
        )
        # Leaving the connection context commits before the caller gets the reply.
        return Receipt(command, outcome)


def relay(controller: Path, send: Callable[[Command], Receipt]) -> str:
    """Try one pending command. Propagate transport failures for the caller to handle."""
    with closing(sqlite3.connect(controller)) as db:
        row = db.execute(
            """SELECT id, worker, revision, original, target
               FROM outbox JOIN request USING (id)
               WHERE outcome IS NULL ORDER BY outbox.rowid LIMIT 1"""
        ).fetchone()
    if row is None:
        return "idle"

    command = Command(*row)
    reply = send(command)
    if not isinstance(reply, Receipt) or reply.command != command:
        raise ValueError("Reply does not match the pending command")
    if reply.outcome not in ("applied", "stale"):
        raise ValueError("Unknown worker decision")

    with closing(sqlite3.connect(controller)) as db, db:
        db.execute(
            "UPDATE outbox SET outcome=? WHERE id=? AND outcome IS NULL",
            (reply.outcome, command.command_id),
        )
    return reply.outcome


def batch_state(worker: Path) -> tuple[int, int]:
    with closing(sqlite3.connect(worker)) as db:
        return db.execute(
            "SELECT revision, size FROM batch WHERE worker='checkout'"
        ).fetchone()


def demo() -> None:
    with TemporaryDirectory() as folder:
        controller = Path(folder) / "controller.db"
        worker = Path(folder) / "worker.db"
        initialize(controller, worker)
        submit(controller, Command("reduce-7", "checkout", 12, 40, 30))

        def lose_reply(command: Command) -> Receipt:
            receive(worker, command)
            raise TimeoutError("Reply lost after commit")

        try:
            relay(controller, lose_reply)
        except TimeoutError:
            print("Reply lost. Controller sees pending. Worker:", batch_state(worker))

        def deliver(command: Command) -> Receipt:
            return receive(worker, command)

        print("Retry:", relay(controller, deliver), batch_state(worker))
        submit(controller, Command("reduce-8", "checkout", 12, 40, 35))
        print("Competing plan:", relay(controller, deliver), batch_state(worker))
        print("Next poll:", relay(controller, deliver))


def run_self_checks() -> None:
    with TemporaryDirectory() as folder:
        controller = Path(folder) / "controller.db"
        worker = Path(folder) / "worker.db"
        initialize(controller, worker)
        plan = Command("a", "checkout", 12, 40, 30)
        submit(controller, plan)
        submit(controller, plan)

        def deliver(command: Command) -> Receipt:
            return receive(worker, command)

        def interrupted(command: Command) -> Receipt:
            receive(worker, command)
            raise TimeoutError

        try:
            relay(controller, interrupted)
        except TimeoutError:
            pass
        else:
            raise AssertionError("Expected a lost reply")
        assert batch_state(worker) == (13, 30)

        # A second edit separates the historical decision from live state.
        receive(worker, Command("b", "checkout", 13, 30, 25))
        outcome = relay(controller, deliver)
        assert outcome == "applied" and batch_state(worker) == (14, 25)
        submit(controller, plan)
        assert relay(controller, deliver) == "idle"

        conflict = replace(plan, target=35)
        for operation, path in ((submit, controller), (receive, worker)):
            try:
                operation(path, conflict)
            except ValueError:
                pass
            else:
                raise AssertionError("Accepted different content under the same ID")

        # A stale command must stay rejected even when its revision arrives.
        early = Command("c", "checkout", 15, 20, 10)
        decision = receive(worker, early)
        assert decision.outcome == "stale"
        receive(worker, Command("d", "checkout", 14, 25, 20))
        replay = receive(worker, early)
        assert replay == decision and batch_state(worker) == (15, 20)


# Practice and solution guidance
# ------------------------------
# 1. Move the timeout before receive(). Predict both stores before retry.
#    The controller still has a pending row. The worker stays at (12, 40)
#    until the retry. The two timeout locations look identical to the sender.
#
# 2. Return a receipt for another ID. Use replace() on the command and
#    catch ValueError. Retry with deliver and check that the row was pending.
#
# 3. Prove atomicity. Install a BEFORE INSERT trigger on receipt that calls
#    RAISE(ABORT, 'disk fault'). Catch sqlite3.IntegrityError outside receive.
#    Reopen the worker and expect (12, 40) and zero receipts. Drop the trigger
#    and retry. Repeat on outbox and check that request also stayed empty.
#
# Expert mini-project: recover a stalled fleet.
# Seed 1,000 independent workers. Make the first command time out on every
# attempt. The current oldest-first query will starve the other 999.
# Add a due time and attempt count to the outbox. Inject a clock, select
# due rows by (due_time, id) and reschedule failures with capped backoff.
# Index the pending rows and inspect EXPLAIN QUERY PLAN. Compare oldest
# pending age and completed commands per second across batch sizes. Crash
# after worker commits and before recording replies. Document how to restart
# the relay and verify one revision increment per successful command.


if __name__ == "__main__":
    run_self_checks()
    demo()
