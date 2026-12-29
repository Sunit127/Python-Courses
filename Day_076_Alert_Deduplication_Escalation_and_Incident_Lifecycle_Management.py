"""Day 76: Alert deduplication, escalation, and incident lifecycle management.

Checkout is slow. At 10:00 a ticket opens, at 10:01 the pager rings, and
at 10:02 both Day 75 rules still fire. How many incidents do you have?

Run with Python 3.11+ and the standard library. Predict the backup's first
page, then run the file. All times are simulated. Actions are data only.

Teaching notes
--------------
* Group by a stable key such as (production, checkout, latency). Including
  the measured burn rate or the rule name would split one outage into many.
  Use one state per key. The opening minute identifies an episode within it.
* Supply both Day 75 decisions together, once per minute. Either fire opens
  an episode. A page outranks a ticket. Once paged, keep that urgency until
  recovery so a brief downgrade cannot reset the response deadline.
* Day 48 tracks a human response. Here we automate the notification policy.
  Acknowledging a page stops escalation. Only two consecutive pairs of clear
  readings close the episode. An unknown breaks the recovery streak, and
  the response clock keeps running even if telemetry disappears.
* Our backup is due three minutes after the FIRST page. Process recovery,
  then acknowledgement, then the deadline. A second clear or a valid
  acknowledgement on the deadline wins. One clear alone still leaves risk.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum


class Phase(Enum):
    TICKET = "ticket"
    PAGED = "paged"
    ESCALATED = "escalated"
    ACKNOWLEDGED = "acknowledged"


@dataclass(frozen=True)
class Incident:
    opened: int
    phase: Phase
    first_page: int | None = None
    recovering: bool = False  # Exactly one confirmed clear so far.


@dataclass(frozen=True)
class State:
    minute: int = -1
    active: Incident | None = None


@dataclass(frozen=True)
class Action:
    episode: int
    kind: str


def advance(
    state: State,
    minute: int,
    *,
    page: str,
    ticket: str,
    ack_for: int | None = None,
) -> tuple[State, Action | None]:
    """Consume a paired reading and an optional acknowledgement of an earlier page.

    Start with State() at minute zero. Pass previous outputs back unchanged.
    Use the opening minute printed on the page for ack_for. Ignore stale
    acknowledgements and those for incidents that have yet to page.
    """
    if type(minute) is not int or minute != state.minute + 1:
        raise ValueError("Supply consecutive minutes starting at zero")
    if ack_for is not None and (type(ack_for) is not int or not 0 <= ack_for < minute):
        raise ValueError("Expected an earlier episode number")
    for decision in (page, ticket):
        if type(decision) is not str or decision not in ("fire", "clear", "unknown"):
            raise ValueError("Expected a Day 75 decision")

    current = state.active
    if current is None:
        if page == "fire":
            opened = Incident(minute, Phase.PAGED, first_page=minute)
            return State(minute, opened), Action(minute, "page")
        if ticket == "fire":
            opened = Incident(minute, Phase.TICKET)
            return State(minute, opened), Action(minute, "ticket")
        return State(minute), None

    episode = current.opened
    clear = page == ticket == "clear"
    if clear and current.recovering:
        return State(minute), Action(episode, "resolve")
    current = replace(current, recovering=clear)

    if current.phase is Phase.TICKET and page == "fire":
        promoted = replace(current, phase=Phase.PAGED, first_page=minute)
        return State(minute, promoted), Action(episode, "page")

    action = None
    if current.first_page is not None:
        if ack_for == episode:
            current = replace(current, phase=Phase.ACKNOWLEDGED)
        elif current.phase is Phase.PAGED and minute >= current.first_page + 3:
            current = replace(current, phase=Phase.ESCALATED)
            action = Action(episode, "backup")
    return State(minute, current), action


def demo() -> None:
    state = State()
    # Each row holds page.decision, ticket.decision and an optional ack.
    readings = [
        ("clear", "fire", None),       # 10:00 ticket
        ("fire", "fire", None),        # 10:01 first page
        ("fire", "fire", None),
        ("clear", "clear", None),
        ("unknown", "unknown", None),  # Recovery interrupted. Backup due.
        ("clear", "clear", 0),         # Responder takes ownership.
        ("clear", "clear", None),
        ("fire", "clear", 0),          # Old acknowledgement arrives again.
    ]
    for minute, (page, ticket, ack) in enumerate(readings):
        state, action = advance(state, minute, page=page, ticket=ticket, ack_for=ack)
        phase = state.active.phase.value if state.active else "closed"
        notice = f"{action.kind} #{action.episode}" if action else "-"
        print(f"10:{minute:02d}  {page:7} {ticket:7}  {phase:12}  {notice}")


def run_self_checks() -> None:
    state, action = advance(State(), 0, page="fire", ticket="fire")
    assert action == Action(0, "page")
    state, action = advance(state, 1, page="fire", ticket="unknown")
    assert action is None
    state, action = advance(state, 2, page="clear", ticket="clear")
    assert action is None

    # Fork an immutable snapshot to compare three outcomes at the deadline.
    acked, action = advance(state, 3, page="fire", ticket="fire", ack_for=0)
    assert action is None and acked.active == Incident(0, Phase.ACKNOWLEDGED, 0)
    escalated, action = advance(state, 3, page="unknown", ticket="clear")
    assert action == Action(0, "backup")
    assert escalated.active == Incident(0, Phase.ESCALATED, 0)
    repeated, action = advance(escalated, 4, page="fire", ticket="fire")
    assert action is None and repeated.active == escalated.active

    closed, action = advance(state, 3, page="clear", ticket="clear")
    assert closed.active is None and action == Action(0, "resolve")
    reopened, action = advance(closed, 4, page="clear", ticket="fire")
    assert action == Action(4, "ticket")
    promoted, action = advance(reopened, 5, page="fire", ticket="fire", ack_for=0)
    assert promoted.active == Incident(4, Phase.PAGED, 5)
    assert action == Action(4, "page")

    for invalid in (
        lambda: advance(state, 2, page="clear", ticket="clear"),
        lambda: advance(state, 4, page="clear", ticket="clear"),
        lambda: advance(state, 3, page="fire", ticket="idle"),
        lambda: advance(state, 3, page="fire", ticket="clear", ack_for=False),
    ):
        try:
            invalid()
        except ValueError:
            continue
        raise AssertionError("Invalid tick accepted")


# Practice and solution guidance
# ------------------------------
# 1. Change the demo's 10:04 row to ("clear", "clear", None). The second
#    clear closes episode 0 exactly on the deadline. Compare the output
#    with keeping both readings unknown and setting ack_for=0 at 10:04.
#
# 2. Connect Day 75. Import its page_rule, ticket_rule and Counts. Create
#    both rules once. For each minute i, pass page=fast.tick(i, sample).decision
#    and ticket=slow.tick(i, sample).decision to advance. Feed 360 minutes
#    of Counts(6, 1000), then five of Counts(180, 1000). Expect a ticket at
#    359 and a page at 362 for episode 359. Verify the threshold by hand:
#    (57 * 6 + 3 * 180) / 60 = 14.7 slow requests per thousand.
#
# 3. Interleave two services. Keep a dictionary keyed by environment,
#    service and objective. Advance each key every minute, including unknown
#    ticks for gaps. Show why an acknowledgement must carry the key as well
#    as the episode number when both services open at minute zero.
#
# Expert project: survive a crash between saving state and sending a page.
# Use Day 18's SQLite transactions and a fake receiver. Persist each key's
# new state and pending action in one transaction. Give the outbox a unique
# key (environment, service, objective, episode, kind). This works because
# each action kind occurs at most once per episode. Keep minute numbers
# stable across restarts. Use a conditional update on the previous minute
# to prevent two writers from advancing the same snapshot.
#
# Crash before commit, after commit and after the receiver accepts a page
# but before marking it sent. Reopen the database and replay from the last
# committed minute. Have the receiver record each unique key durably before
# replying. Compare the final state and accepted keys with a clean run.
# Which crash can cause two delivery attempts? Explain why deleting the
# pending row before delivery can instead lose the only page.


if __name__ == "__main__":
    run_self_checks()
    demo()
