"""Day 68: Resilient async clients, retry budgets, circuit breakers, and hedging.

Day 25 introduced HTTP retry rules and rate limits. Days 66 and 67 added async
backpressure, deadlines, and structured ownership. This lesson combines those
ideas at a downstream boundary without contacting a real network.

Learning goals
--------------
1. Retry only classified transient failures and repeat-safe operations.
2. Share a retry budget so an outage cannot multiply traffic without limit.
3. Implement closed, open, and half-open circuit-breaker states safely.
4. Carry one absolute monotonic deadline through attempts and backoff.
5. Hedge only idempotent work and cancel the losing attempt cleanly.
6. Preserve bounded attempt evidence while propagating caller cancellation.
7. Test overload and recovery behavior with an injected async transport.

Teaching notes
--------------
- A retry is additional load during a failure. Limit attempts per request *and*
  share retry credits across requests. This example spends one credit for every
  attempt after the first and replenishes credits after a logical success.
- Retry only errors documented as transient. A validation error, most 4xx
  responses, and an unexpected programming error should not enter a retry loop.
- Repeat safety is a business contract. GET-like operations are normally safe;
  a write needs a stable, server-enforced idempotency key before retry or hedging.
- Backoff must fit inside the original deadline. Starting a fresh timeout for
  every attempt can turn a small caller budget into a long-running request.
- A circuit breaker fails fast while a dependency is unhealthy. After a cooldown,
  exactly one half-open probe tests recovery. Generation-tagged permits stop late
  results from an older generation from accidentally closing a newer open circuit.
- Hedging starts a second equivalent attempt only when the first is unusually
  slow. It can reduce tail latency, but it spends retry budget and adds load. Use
  it only after measuring latency, cap it strictly, and never hedge unsafe writes.
- The first successful hedge wins. The owner cancels and awaits the loser so its
  ``finally`` cleanup runs. Cancellation requested by the caller always propagates.
- Circuit state, retry credits, attempt outcomes, and hedge wins are operational
  signals. Keep labels bounded; do not record credentials, payloads, raw URLs,
  user identifiers, or unbounded third-party exception text.

The runnable example requires Python 3.11+ for ``asyncio.timeout_at``. It uses
only the standard library, performs no network access, and writes no files.

Practice exercises
------------------
1. Add deterministic, capped jitter without sleeping past the request deadline.
2. Partition retry credits by downstream and tenant while retaining a global cap.
3. Add a rolling failure-rate breaker with a minimum sample requirement.
4. Export a strict, versioned JSON attempt report with bounded safe fields.
5. Add per-endpoint hedge latency thresholds derived from historical evidence.
6. Prove that shutdown cancels and awaits every in-flight transport operation.

Solutions and an expert mini-project appear after the runnable example.
"""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Protocol


Clock = Callable[[], float]
Sleeper = Callable[[float], Awaitable[None]]


def _positive_int(value: int, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be an integer")
    if value <= 0:
        raise ValueError(f"{field_name} must be positive")
    return value


def _non_negative_int(value: int, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be an integer")
    if value < 0:
        raise ValueError(f"{field_name} must be non-negative")
    return value


def _finite_number(
    value: float,
    field_name: str,
    *,
    minimum: float = 0.0,
    allow_zero: bool = True,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be a number")
    number = float(value)
    if not math.isfinite(number) or number < minimum:
        raise ValueError(f"{field_name} must be finite and >= {minimum}")
    if not allow_zero and number == 0.0:
        raise ValueError(f"{field_name} must be positive")
    return number


def _clean_identifier(value: str, field_name: str, *, limit: int = 96) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be text")
    cleaned = " ".join(value.split())
    if not cleaned:
        raise ValueError(f"{field_name} must not be empty")
    if len(cleaned) > limit:
        raise ValueError(f"{field_name} must be at most {limit} characters")
    return cleaned


def _safe_message(error: BaseException) -> str:
    message = " ".join(str(error).split())
    return (message or "operation failed without a message")[:160]


class ClientError(RuntimeError):
    """Base class for expected resilient-client failures."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.attempts: tuple[AttemptEvent, ...] = ()

    def attach_attempts(self, events: Iterable[AttemptEvent]) -> "ClientError":
        """Attach immutable bounded evidence before an error crosses the boundary."""
        self.attempts = tuple(sorted(events, key=lambda event: event.number))
        return self


class TransientTransportError(ClientError):
    """A classified transport failure that may be safe to retry."""


class PermanentTransportError(ClientError):
    """A classified transport failure that must not be retried."""


class TransientResponseError(ClientError):
    """A response status documented as transient."""


class PermanentResponseError(ClientError):
    """A response status that requires caller action rather than retry."""


class CircuitOpenError(ClientError):
    """The circuit rejected an attempt before transport work began."""


class RetryBudgetExhausted(ClientError):
    """Shared retry credits prevented another attempt."""


class RetryExhausted(ClientError):
    """Every permitted attempt ended in a transient failure."""


class UnsafeRepeatError(ClientError):
    """A retry or hedge was refused because the operation is not repeat-safe."""


class RequestDeadlineExceeded(ClientError):
    """The original deadline could not accommodate more client work."""


@dataclass(frozen=True, slots=True)
class Deadline:
    """One absolute expiry on the event loop's monotonic timeline."""

    expires_at: float

    def __post_init__(self) -> None:
        _finite_number(self.expires_at, "expires_at")

    @classmethod
    def after(cls, seconds: float) -> "Deadline":
        duration = _finite_number(
            seconds, "seconds", minimum=0.0, allow_zero=False
        )
        return cls(asyncio.get_running_loop().time() + duration)

    def remaining(self) -> float:
        return max(0.0, self.expires_at - asyncio.get_running_loop().time())

    def require_time(self) -> None:
        if self.remaining() <= 0.0:
            raise TimeoutError("request deadline is exhausted")


@dataclass(frozen=True, slots=True)
class Request:
    """A sanitized logical request independent of an HTTP library."""

    operation: str
    method: str = "GET"
    idempotency_key: str | None = None

    _IDEMPOTENT_METHODS = frozenset({"DELETE", "GET", "HEAD", "OPTIONS", "PUT"})

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "operation", _clean_identifier(self.operation, "operation")
        )
        method = _clean_identifier(self.method, "method", limit=16).upper()
        if not method.isalpha():
            raise ValueError("method must contain only letters")
        object.__setattr__(self, "method", method)
        if self.idempotency_key is not None:
            object.__setattr__(
                self,
                "idempotency_key",
                _clean_identifier(
                    self.idempotency_key, "idempotency_key", limit=128
                ),
            )

    @property
    def repeat_safe(self) -> bool:
        return self.method in self._IDEMPOTENT_METHODS or self.idempotency_key is not None


@dataclass(frozen=True, slots=True)
class Response:
    """A small bounded response used by the injected transport."""

    status: int
    body: bytes = b""

    def __post_init__(self) -> None:
        if isinstance(self.status, bool) or not isinstance(self.status, int):
            raise TypeError("status must be an integer")
        if not 100 <= self.status <= 599:
            raise ValueError("status must be between 100 and 599")
        if not isinstance(self.body, bytes):
            raise TypeError("body must be bytes")
        if len(self.body) > 1_000_000:
            raise ValueError("body exceeds the teaching example's size limit")

    @property
    def successful(self) -> bool:
        return 200 <= self.status < 300


class AsyncTransport(Protocol):
    async def send(self, request: Request, *, attempt_id: str) -> Response:
        """Perform one attempt or raise a classified transport error."""


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Per-request attempt, backoff, status, and hedge policy."""

    max_attempts: int = 3
    base_delay_seconds: float = 0.01
    maximum_delay_seconds: float = 0.25
    hedge_delay_seconds: float | None = None
    transient_statuses: frozenset[int] = frozenset({429, 500, 502, 503, 504})

    def __post_init__(self) -> None:
        _positive_int(self.max_attempts, "max_attempts")
        base = _finite_number(self.base_delay_seconds, "base_delay_seconds")
        maximum = _finite_number(
            self.maximum_delay_seconds, "maximum_delay_seconds"
        )
        if maximum < base:
            raise ValueError("maximum_delay_seconds must be >= base_delay_seconds")
        if self.hedge_delay_seconds is not None:
            _finite_number(
                self.hedge_delay_seconds,
                "hedge_delay_seconds",
                allow_zero=False,
            )
        if not self.transient_statuses:
            raise ValueError("transient_statuses must not be empty")
        for status in self.transient_statuses:
            if isinstance(status, bool) or not isinstance(status, int):
                raise TypeError("transient statuses must be integers")
            if not 100 <= status <= 599:
                raise ValueError("transient statuses must be between 100 and 599")

    def delay_before(self, attempt_number: int) -> float:
        """Return backoff before an attempt numbered 2 or greater."""
        _positive_int(attempt_number, "attempt_number")
        if attempt_number == 1:
            return 0.0
        exponent = attempt_number - 2
        return min(
            self.maximum_delay_seconds,
            self.base_delay_seconds * (2**exponent),
        )


@dataclass(slots=True)
class RetryBudget:
    """Shared credits that cap retry amplification across logical requests."""

    capacity: int
    initial_credits: int
    success_refill: int = 1
    _credits: int = field(init=False, repr=False)

    def __post_init__(self) -> None:
        _positive_int(self.capacity, "capacity")
        _non_negative_int(self.initial_credits, "initial_credits")
        _non_negative_int(self.success_refill, "success_refill")
        if self.initial_credits > self.capacity:
            raise ValueError("initial_credits must not exceed capacity")
        self._credits = self.initial_credits

    @property
    def remaining(self) -> int:
        return self._credits

    def try_consume(self) -> bool:
        """Atomically spend one credit within the event-loop thread."""
        if self._credits == 0:
            return False
        self._credits -= 1
        return True

    def record_logical_success(self) -> None:
        self._credits = min(self.capacity, self._credits + self.success_refill)


class CircuitState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass(frozen=True, slots=True)
class CircuitPermit:
    """Generation-tagged authority for exactly one transport attempt."""

    generation: int
    probe: bool


@dataclass(slots=True)
class CircuitBreaker:
    """Consecutive-failure breaker with one half-open recovery probe."""

    failure_threshold: int
    recovery_timeout_seconds: float
    clock: Clock
    _state: CircuitState = field(default=CircuitState.CLOSED, init=False)
    _failures: int = field(default=0, init=False)
    _generation: int = field(default=0, init=False)
    _open_until: float = field(default=0.0, init=False)
    _probe_in_flight: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        _positive_int(self.failure_threshold, "failure_threshold")
        _finite_number(
            self.recovery_timeout_seconds,
            "recovery_timeout_seconds",
            allow_zero=False,
        )
        if not callable(self.clock):
            raise TypeError("clock must be callable")

    @property
    def state(self) -> CircuitState:
        return self._state

    @property
    def consecutive_failures(self) -> int:
        return self._failures

    def acquire(self) -> CircuitPermit:
        """Return a permit, transition to half-open, or fail fast."""
        now = self.clock()
        if self._state is CircuitState.OPEN:
            if now < self._open_until:
                raise CircuitOpenError("dependency circuit is open")
            self._state = CircuitState.HALF_OPEN
            self._probe_in_flight = False

        if self._state is CircuitState.HALF_OPEN:
            if self._probe_in_flight:
                raise CircuitOpenError("dependency recovery probe is already running")
            self._probe_in_flight = True
            return CircuitPermit(self._generation, probe=True)

        return CircuitPermit(self._generation, probe=False)

    def record_success(self, permit: CircuitPermit) -> None:
        if permit.generation != self._generation:
            return
        if self._state is CircuitState.HALF_OPEN:
            if not permit.probe:
                return
            self._state = CircuitState.CLOSED
            self._probe_in_flight = False
            self._failures = 0
            self._generation += 1
            return
        if self._state is CircuitState.CLOSED:
            self._failures = 0

    def record_failure(self, permit: CircuitPermit) -> None:
        if permit.generation != self._generation:
            return
        if self._state is CircuitState.HALF_OPEN and permit.probe:
            self._open()
            return
        if self._state is CircuitState.CLOSED:
            self._failures += 1
            if self._failures >= self.failure_threshold:
                self._open()

    def record_abandoned(self, permit: CircuitPermit) -> None:
        """Release a cancelled half-open slot without counting caller cancellation."""
        if (
            permit.generation == self._generation
            and permit.probe
            and self._state is CircuitState.HALF_OPEN
        ):
            self._state = CircuitState.OPEN
            self._probe_in_flight = False
            self._open_until = self.clock()

    def _open(self) -> None:
        self._state = CircuitState.OPEN
        self._failures = self.failure_threshold
        self._probe_in_flight = False
        self._generation += 1
        self._open_until = self.clock() + self.recovery_timeout_seconds


class AttemptStatus(str, Enum):
    SUCCEEDED = "succeeded"
    TRANSIENT_FAILURE = "transient_failure"
    PERMANENT_FAILURE = "permanent_failure"
    CIRCUIT_OPEN = "circuit_open"
    DEADLINE_EXCEEDED = "deadline_exceeded"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class AttemptEvent:
    """Bounded evidence for one primary, retry, or hedge attempt."""

    number: int
    attempt_id: str
    hedged: bool
    status: AttemptStatus
    detail: str

    def __post_init__(self) -> None:
        _positive_int(self.number, "number")
        object.__setattr__(
            self, "attempt_id", _clean_identifier(self.attempt_id, "attempt_id")
        )
        if not isinstance(self.hedged, bool):
            raise TypeError("hedged must be a Boolean")
        if not isinstance(self.status, AttemptStatus):
            raise TypeError("status must be AttemptStatus")
        if not isinstance(self.detail, str):
            raise TypeError("detail must be text")
        object.__setattr__(self, "detail", self.detail[:160])


@dataclass(frozen=True, slots=True)
class _AttemptResult:
    number: int
    response: Response | None = None
    error: ClientError | None = None

    def __post_init__(self) -> None:
        if (self.response is None) == (self.error is None):
            raise ValueError("an attempt result requires exactly one response or error")


@dataclass(frozen=True, slots=True)
class ClientResult:
    """A successful response plus ordered evidence from all launched attempts."""

    response: Response
    attempts: tuple[AttemptEvent, ...]
    retry_credits_remaining: int

    @property
    def hedge_was_used(self) -> bool:
        return any(event.hedged for event in self.attempts)


class ResilientAsyncClient:
    """Deadline-aware retries, circuit breaking, and optional request hedging."""

    def __init__(
        self,
        transport: AsyncTransport,
        policy: RetryPolicy,
        retry_budget: RetryBudget,
        circuit: CircuitBreaker,
        *,
        sleeper: Sleeper = asyncio.sleep,
    ) -> None:
        if not hasattr(transport, "send"):
            raise TypeError("transport must provide send")
        if not isinstance(policy, RetryPolicy):
            raise TypeError("policy must be RetryPolicy")
        if not isinstance(retry_budget, RetryBudget):
            raise TypeError("retry_budget must be RetryBudget")
        if not isinstance(circuit, CircuitBreaker):
            raise TypeError("circuit must be CircuitBreaker")
        if not callable(sleeper):
            raise TypeError("sleeper must be callable")
        self._transport = transport
        self._policy = policy
        self._retry_budget = retry_budget
        self._circuit = circuit
        self._sleeper = sleeper

    async def _attempt(
        self,
        request: Request,
        deadline: Deadline,
        number: int,
        *,
        hedged: bool,
        events: list[AttemptEvent],
    ) -> _AttemptResult:
        attempt_id = f"{request.operation}-attempt-{number}"
        try:
            permit = self._circuit.acquire()
        except CircuitOpenError as error:
            events.append(
                AttemptEvent(
                    number,
                    attempt_id,
                    hedged,
                    AttemptStatus.CIRCUIT_OPEN,
                    _safe_message(error),
                )
            )
            return _AttemptResult(number, error=error)

        try:
            async with asyncio.timeout_at(deadline.expires_at):
                response = await self._transport.send(
                    request,
                    attempt_id=attempt_id,
                )
            if not isinstance(response, Response):
                raise TypeError("transport must return Response")
        except asyncio.CancelledError:
            self._circuit.record_abandoned(permit)
            events.append(
                AttemptEvent(
                    number,
                    attempt_id,
                    hedged,
                    AttemptStatus.CANCELLED,
                    "attempt cancelled by its owner",
                )
            )
            raise
        except TimeoutError as error:
            self._circuit.record_failure(permit)
            wrapped = TransientTransportError("attempt deadline expired")
            events.append(
                AttemptEvent(
                    number,
                    attempt_id,
                    hedged,
                    AttemptStatus.DEADLINE_EXCEEDED,
                    _safe_message(wrapped),
                )
            )
            return _AttemptResult(number, error=wrapped)
        except TransientTransportError as error:
            self._circuit.record_failure(permit)
            events.append(
                AttemptEvent(
                    number,
                    attempt_id,
                    hedged,
                    AttemptStatus.TRANSIENT_FAILURE,
                    _safe_message(error),
                )
            )
            return _AttemptResult(number, error=error)
        except PermanentTransportError as error:
            self._circuit.record_success(permit)
            events.append(
                AttemptEvent(
                    number,
                    attempt_id,
                    hedged,
                    AttemptStatus.PERMANENT_FAILURE,
                    _safe_message(error),
                )
            )
            return _AttemptResult(number, error=error)
        except Exception:
            self._circuit.record_failure(permit)
            raise

        if response.successful:
            self._circuit.record_success(permit)
            events.append(
                AttemptEvent(
                    number,
                    attempt_id,
                    hedged,
                    AttemptStatus.SUCCEEDED,
                    f"HTTP {response.status}",
                )
            )
            return _AttemptResult(number, response=response)

        if response.status in self._policy.transient_statuses:
            self._circuit.record_failure(permit)
            error = TransientResponseError(f"transient HTTP {response.status}")
            events.append(
                AttemptEvent(
                    number,
                    attempt_id,
                    hedged,
                    AttemptStatus.TRANSIENT_FAILURE,
                    _safe_message(error),
                )
            )
            return _AttemptResult(number, error=error)

        self._circuit.record_success(permit)
        error = PermanentResponseError(f"permanent HTTP {response.status}")
        events.append(
            AttemptEvent(
                number,
                attempt_id,
                hedged,
                AttemptStatus.PERMANENT_FAILURE,
                _safe_message(error),
            )
        )
        return _AttemptResult(number, error=error)

    async def _run_attempt_group(
        self,
        request: Request,
        deadline: Deadline,
        first_number: int,
        events: list[AttemptEvent],
    ) -> tuple[_AttemptResult, int]:
        """Run one attempt and optionally one delayed hedge under one owner."""
        primary = asyncio.create_task(
            self._attempt(
                request,
                deadline,
                first_number,
                hedged=False,
                events=events,
            ),
            name=f"day68-{request.operation}-{first_number}",
        )
        tasks: set[asyncio.Task[_AttemptResult]] = {primary}
        launched = 1

        try:
            hedge_delay = self._policy.hedge_delay_seconds
            hedge_allowed = (
                hedge_delay is not None
                and request.repeat_safe
                and first_number < self._policy.max_attempts
            )
            if hedge_allowed:
                done, _ = await asyncio.wait(
                    tasks,
                    timeout=min(hedge_delay, deadline.remaining()),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if not done and deadline.remaining() > 0.0:
                    if self._retry_budget.try_consume():
                        hedge_number = first_number + 1
                        hedge = asyncio.create_task(
                            self._attempt(
                                request,
                                deadline,
                                hedge_number,
                                hedged=True,
                                events=events,
                            ),
                            name=f"day68-{request.operation}-{hedge_number}-hedge",
                        )
                        tasks.add(hedge)
                        launched += 1

            final_result: _AttemptResult | None = None
            while tasks:
                done, tasks = await asyncio.wait(
                    tasks,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for completed in done:
                    result = completed.result()
                    final_result = result
                    if result.response is not None or isinstance(
                        result.error,
                        (PermanentTransportError, PermanentResponseError),
                    ):
                        for pending in tasks:
                            pending.cancel()
                        if tasks:
                            await asyncio.gather(*tasks, return_exceptions=True)
                        return result, launched

            if final_result is None:
                raise AssertionError("an attempt group must produce a result")
            return final_result, launched
        except BaseException:
            # Cleanup belongs to the task owner even when an unexpected bug,
            # KeyboardInterrupt, or caller cancellation crosses this boundary.
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            raise

    async def request(self, request: Request, deadline: Deadline) -> ClientResult:
        """Return the first success or raise a bounded, classified failure."""
        if not isinstance(request, Request):
            raise TypeError("request must be Request")
        if not isinstance(deadline, Deadline):
            raise TypeError("deadline must be Deadline")
        deadline.require_time()

        events: list[AttemptEvent] = []
        next_number = 1
        last_error: ClientError | None = None

        while next_number <= self._policy.max_attempts:
            if next_number > 1:
                if not request.repeat_safe:
                    error = UnsafeRepeatError(
                        "operation failed and is not safe to repeat"
                    ).attach_attempts(events)
                    raise error from last_error
                if not self._retry_budget.try_consume():
                    error = RetryBudgetExhausted(
                        "shared retry budget has no remaining credits"
                    ).attach_attempts(events)
                    raise error from last_error
                delay = self._policy.delay_before(next_number)
                if delay >= deadline.remaining():
                    error = RequestDeadlineExceeded(
                        "request deadline cannot accommodate retry backoff"
                    ).attach_attempts(events)
                    raise error from last_error
                if delay > 0.0:
                    async with asyncio.timeout_at(deadline.expires_at):
                        await self._sleeper(delay)

            result, launched = await self._run_attempt_group(
                request,
                deadline,
                next_number,
                events,
            )
            next_number += launched

            if result.response is not None:
                self._retry_budget.record_logical_success()
                return ClientResult(
                    result.response,
                    tuple(sorted(events, key=lambda event: event.number)),
                    self._retry_budget.remaining,
                )

            last_error = result.error
            if isinstance(
                last_error,
                (PermanentTransportError, PermanentResponseError),
            ):
                last_error.attach_attempts(events)
                raise last_error
            if isinstance(last_error, CircuitOpenError):
                last_error.attach_attempts(events)
                raise last_error
            if next_number > self._policy.max_attempts:
                break

        detail = _safe_message(last_error) if last_error is not None else "unknown"
        error = RetryExhausted(
            f"all {len(events)} launched attempts failed: {detail}"
        ).attach_attempts(events)
        raise error from last_error


@dataclass(frozen=True, slots=True)
class ScriptedStep:
    """One deterministic transport result for tests and examples."""

    delay_seconds: float = 0.0
    response: Response | None = None
    error: ClientError | None = None

    def __post_init__(self) -> None:
        _finite_number(self.delay_seconds, "delay_seconds")
        if (self.response is None) == (self.error is None):
            raise ValueError("provide exactly one response or error")


class ScriptedTransport:
    """A local transport that proves cancellation reaches cleanup."""

    def __init__(self, steps: Iterable[ScriptedStep]) -> None:
        self._steps = deque(steps)
        if not self._steps:
            raise ValueError("steps must not be empty")
        if any(not isinstance(step, ScriptedStep) for step in self._steps):
            raise TypeError("steps must contain ScriptedStep objects")
        self.attempt_ids: list[str] = []
        self.active = 0
        self.cleaned = 0

    async def send(self, request: Request, *, attempt_id: str) -> Response:
        del request
        if not self._steps:
            raise AssertionError("scripted transport ran out of steps")
        step = self._steps.popleft()
        self.attempt_ids.append(attempt_id)
        self.active += 1
        try:
            await asyncio.sleep(step.delay_seconds)
            if step.error is not None:
                raise step.error
            if step.response is None:
                raise AssertionError("validated step must contain a response")
            return step.response
        finally:
            self.active -= 1
            self.cleaned += 1


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = _finite_number(start, "start")

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += _finite_number(seconds, "seconds")


def make_client(
    transport: AsyncTransport,
    *,
    policy: RetryPolicy | None = None,
    budget: RetryBudget | None = None,
    circuit: CircuitBreaker | None = None,
    clock: Clock | None = None,
) -> ResilientAsyncClient:
    """Build a client with explicit defaults for the local demonstrations."""
    selected_clock = clock or asyncio.get_running_loop().time
    return ResilientAsyncClient(
        transport,
        policy or RetryPolicy(),
        budget or RetryBudget(capacity=8, initial_credits=4),
        circuit
        or CircuitBreaker(
            failure_threshold=3,
            recovery_timeout_seconds=0.05,
            clock=selected_clock,
        ),
    )


async def run_self_checks() -> None:
    """Verify retry, budget, circuit, hedge, deadline, and cancellation edges."""
    direct_transport = ScriptedTransport(
        (ScriptedStep(response=Response(200, b"direct")),)
    )
    direct_budget = RetryBudget(capacity=3, initial_credits=1)
    direct = make_client(
        direct_transport,
        policy=RetryPolicy(max_attempts=1),
        budget=direct_budget,
    )
    direct_result = await direct.request(Request("direct"), Deadline.after(0.2))
    assert direct_result.response.body == b"direct"
    assert len(direct_result.attempts) == 1
    assert direct_budget.remaining == 2

    retry_transport = ScriptedTransport(
        (
            ScriptedStep(error=TransientTransportError("connection reset")),
            ScriptedStep(response=Response(200, b"recovered")),
        )
    )
    retry_budget = RetryBudget(capacity=2, initial_credits=1, success_refill=0)
    retrying = make_client(
        retry_transport,
        policy=RetryPolicy(max_attempts=2, base_delay_seconds=0.0),
        budget=retry_budget,
    )
    retry_result = await retrying.request(
        Request("retry-once"), Deadline.after(0.2)
    )
    assert retry_result.response.body == b"recovered"
    assert tuple(event.status for event in retry_result.attempts) == (
        AttemptStatus.TRANSIENT_FAILURE,
        AttemptStatus.SUCCEEDED,
    )
    assert retry_budget.remaining == 0

    empty_budget_transport = ScriptedTransport(
        (ScriptedStep(response=Response(503)),)
    )
    empty_budget_client = make_client(
        empty_budget_transport,
        policy=RetryPolicy(max_attempts=2, base_delay_seconds=0.0),
        budget=RetryBudget(capacity=1, initial_credits=0),
    )
    try:
        await empty_budget_client.request(
            Request("budget-stops-retry"), Deadline.after(0.2)
        )
    except RetryBudgetExhausted as error:
        assert len(error.attempts) == 1
        assert error.attempts[0].status is AttemptStatus.TRANSIENT_FAILURE
    else:
        raise AssertionError("an empty retry budget must stop amplification")
    assert len(empty_budget_transport.attempt_ids) == 1

    unsafe_transport = ScriptedTransport(
        (ScriptedStep(error=TransientTransportError("write outcome unknown")),)
    )
    unsafe_client = make_client(
        unsafe_transport,
        policy=RetryPolicy(
            max_attempts=2,
            base_delay_seconds=0.0,
            hedge_delay_seconds=0.001,
        ),
    )
    try:
        await unsafe_client.request(
            Request("create-order", method="POST"), Deadline.after(0.2)
        )
    except UnsafeRepeatError:
        pass
    else:
        raise AssertionError("a POST without an idempotency key must not repeat")
    assert len(unsafe_transport.attempt_ids) == 1

    safe_write_transport = ScriptedTransport(
        (
            ScriptedStep(error=TransientTransportError("connection dropped")),
            ScriptedStep(response=Response(201, b"created-once")),
        )
    )
    safe_write_client = make_client(
        safe_write_transport,
        policy=RetryPolicy(max_attempts=2, base_delay_seconds=0.0),
    )
    safe_write_result = await safe_write_client.request(
        Request(
            "create-order-safely",
            method="POST",
            idempotency_key="order-command-42",
        ),
        Deadline.after(0.2),
    )
    assert safe_write_result.response.status == 201
    assert len(safe_write_transport.attempt_ids) == 2

    permanent_transport = ScriptedTransport(
        (ScriptedStep(response=Response(404)),)
    )
    permanent_circuit = CircuitBreaker(2, 1.0, asyncio.get_running_loop().time)
    permanent_client = make_client(
        permanent_transport,
        policy=RetryPolicy(max_attempts=3),
        circuit=permanent_circuit,
    )
    try:
        await permanent_client.request(
            Request("missing-record"), Deadline.after(0.2)
        )
    except PermanentResponseError:
        pass
    else:
        raise AssertionError("a permanent response must fail without retry")
    assert permanent_circuit.state is CircuitState.CLOSED
    assert len(permanent_transport.attempt_ids) == 1

    fake_clock = FakeClock()
    breaker = CircuitBreaker(2, 5.0, fake_clock)
    failing_transport = ScriptedTransport(
        (
            ScriptedStep(error=TransientTransportError("failure one")),
            ScriptedStep(error=TransientTransportError("failure two")),
            ScriptedStep(response=Response(200, b"probe succeeded")),
        )
    )
    breaker_client = make_client(
        failing_transport,
        policy=RetryPolicy(max_attempts=1),
        circuit=breaker,
        clock=fake_clock,
    )
    for operation in ("first-failure", "second-failure"):
        try:
            await breaker_client.request(Request(operation), Deadline.after(0.2))
        except RetryExhausted:
            pass
        else:
            raise AssertionError("scripted failures must fail their requests")
    assert breaker.state is CircuitState.OPEN
    try:
        await breaker_client.request(
            Request("short-circuited"), Deadline.after(0.2)
        )
    except CircuitOpenError:
        pass
    else:
        raise AssertionError("an open circuit must fail before transport")
    assert len(failing_transport.attempt_ids) == 2
    fake_clock.advance(5.0)
    recovered = await breaker_client.request(
        Request("recovery-probe"), Deadline.after(0.2)
    )
    assert recovered.response.body == b"probe succeeded"
    assert breaker.state is CircuitState.CLOSED

    race_clock = FakeClock()
    race_breaker = CircuitBreaker(1, 2.0, race_clock)
    early_failure = race_breaker.acquire()
    stale_success = race_breaker.acquire()
    race_breaker.record_failure(early_failure)
    assert race_breaker.state is CircuitState.OPEN
    race_breaker.record_success(stale_success)
    assert race_breaker.state is CircuitState.OPEN
    race_clock.advance(2.0)
    recovery_probe = race_breaker.acquire()
    assert recovery_probe.probe
    try:
        race_breaker.acquire()
    except CircuitOpenError:
        pass
    else:
        raise AssertionError("only one half-open probe may run")
    race_breaker.record_success(recovery_probe)
    assert race_breaker.state is CircuitState.CLOSED

    hedge_transport = ScriptedTransport(
        (
            ScriptedStep(delay_seconds=0.05, response=Response(200, b"slow")),
            ScriptedStep(delay_seconds=0.001, response=Response(200, b"fast")),
        )
    )
    hedge_budget = RetryBudget(capacity=2, initial_credits=2, success_refill=0)
    hedge_client = make_client(
        hedge_transport,
        policy=RetryPolicy(
            max_attempts=2,
            base_delay_seconds=0.0,
            hedge_delay_seconds=0.003,
        ),
        budget=hedge_budget,
    )
    hedge_result = await hedge_client.request(
        Request("tail-latency"), Deadline.after(0.2)
    )
    assert hedge_result.response.body == b"fast"
    assert hedge_result.hedge_was_used
    assert hedge_budget.remaining == 1
    assert hedge_transport.active == 0
    assert hedge_transport.cleaned == 2
    assert {event.status for event in hedge_result.attempts} == {
        AttemptStatus.SUCCEEDED,
        AttemptStatus.CANCELLED,
    }

    deadline_transport = ScriptedTransport(
        (ScriptedStep(delay_seconds=0.05, response=Response(200)),)
    )
    deadline_client = make_client(
        deadline_transport,
        policy=RetryPolicy(max_attempts=1),
    )
    try:
        await deadline_client.request(
            Request("deadline"), Deadline.after(0.003)
        )
    except RetryExhausted as error:
        assert len(error.attempts) == 1
        assert error.attempts[0].status is AttemptStatus.DEADLINE_EXCEEDED
    else:
        raise AssertionError("a timed-out final attempt must fail")
    assert deadline_transport.active == 0
    assert deadline_transport.cleaned == 1

    cancellation_transport = ScriptedTransport(
        (ScriptedStep(delay_seconds=10.0, response=Response(200)),)
    )
    cancellation_client = make_client(
        cancellation_transport,
        policy=RetryPolicy(max_attempts=1),
    )
    parent = asyncio.create_task(
        cancellation_client.request(
            Request("caller-cancellation"), Deadline.after(20.0)
        )
    )
    for _ in range(100):
        if cancellation_transport.active == 1:
            break
        await asyncio.sleep(0)
    assert cancellation_transport.active == 1
    parent.cancel()
    try:
        await parent
    except asyncio.CancelledError:
        pass
    else:
        raise AssertionError("caller cancellation must propagate")
    assert cancellation_transport.active == 0
    assert cancellation_transport.cleaned == 1

    class BuggyTransport:
        def __init__(self) -> None:
            self.active = 0
            self.cleaned = 0

        async def send(self, request: Request, *, attempt_id: str) -> Response:
            del request
            self.active += 1
            try:
                if attempt_id.endswith("-1"):
                    await asyncio.sleep(0.003)
                    raise AssertionError("unexpected transport bug")
                await asyncio.sleep(10.0)
                return Response(200)
            finally:
                self.active -= 1
                self.cleaned += 1

    buggy_transport = BuggyTransport()
    buggy_client = make_client(
        buggy_transport,
        policy=RetryPolicy(max_attempts=2, hedge_delay_seconds=0.001),
    )
    try:
        await buggy_client.request(Request("bug-cleanup"), Deadline.after(1.0))
    except AssertionError as error:
        assert str(error) == "unexpected transport bug"
    else:
        raise AssertionError("unexpected transport bugs must propagate")
    assert buggy_transport.active == 0
    assert buggy_transport.cleaned == 2

    invalid_factories: tuple[Callable[[], object], ...] = (
        lambda: RetryPolicy(max_attempts=0),
        lambda: RetryBudget(capacity=1, initial_credits=2),
        lambda: CircuitBreaker(0, 1.0, fake_clock),
        lambda: Request(""),
        lambda: Response(99),
        lambda: ScriptedStep(response=Response(200), error=ClientError("both")),
    )
    for invalid_factory in invalid_factories:
        try:
            invalid_factory()
        except (TypeError, ValueError):
            pass
        else:
            raise AssertionError("invalid input must raise a specific error")


async def demo() -> None:
    await run_self_checks()

    transport = ScriptedTransport(
        (
            ScriptedStep(delay_seconds=0.04, response=Response(200, b"primary")),
            ScriptedStep(delay_seconds=0.002, response=Response(200, b"hedge")),
        )
    )
    client = make_client(
        transport,
        policy=RetryPolicy(max_attempts=2, hedge_delay_seconds=0.005),
    )
    result = await client.request(
        Request("catalog-read"),
        Deadline.after(0.2),
    )
    print(f"Response: {result.response.body.decode('ascii')}")
    for event in result.attempts:
        print(
            f"attempt={event.number} hedged={event.hedged} "
            f"status={event.status.value} detail={event.detail}"
        )
    print(f"Retry credits remaining: {result.retry_credits_remaining}")
    print("Self-checks passed.")


# Solutions / clear guidance
# --------------------------
# 1. Inject a random-number source. Compute full or equal jitter from the capped
#    exponential delay, then compare the selected delay with deadline.remaining().
#    Seed only local test generators; do not mutate process-global randomness.
# 2. Acquire credits in a fixed order: global, downstream, then tenant. If a later
#    pool refuses the retry, return earlier credits before any await. Bound tenant
#    entries with an allow-list or eviction policy so identifiers cannot grow memory.
# 3. Store a bounded ring of classified terminal outcomes. Open only after both the
#    minimum sample count and failure-rate threshold are reached. Define whether
#    timeouts, 429s, caller cancellations, and local overload count as failures.
# 4. Include a schema version, logical operation, repeat-safety decision, attempt
#    number, hedge flag, bounded status category, safe duration, and circuit
#    generation. Validate exact keys and sizes; exclude bodies, URLs, and secrets.
# 5. Build thresholds from compatible successful traffic with a minimum sample
#    count and a conservative percentile. Cap them by the request deadline and a
#    configured floor/ceiling; never learn thresholds from already hedged attempts.
# 6. Keep every attempt in an owning TaskGroup or explicit task set. Close ingress,
#    cancel outstanding tasks, await them with return_exceptions=True, and assert
#    that transport leases, sockets, and half-open probe slots reach zero.


# Expert challenge / mini-project
# --------------------------------
# Build a production-grade async dependency gateway for several backend services:
#
# * Define typed operations with per-attempt timeouts, one ingress deadline,
#   idempotency requirements, response-size limits, and safe error categories.
# * Add global, per-downstream, and per-tenant concurrency limits plus bounded
#   queues. Reject stale work before it starts and expose overload separately from
#   dependency failure so callers do not create a retry storm.
# * Implement token-bucket retry budgets replenished by logical successes. Persist
#   only aggregate state if required; document restart behavior and prevent one
#   tenant or endpoint from consuming every retry credit.
# * Build rolling-window circuit breakers with minimum samples, failure-rate and
#   latency thresholds, one or a few controlled half-open probes, generation-safe
#   late results, operator overrides, and an auditable state-transition stream.
# * Hedge only measured, idempotent reads. Use per-operation latency thresholds,
#   count every extra attempt against capacity and retry budgets, cancel losers,
#   and prove the downstream can tolerate duplicate in-flight reads.
# * Honor Retry-After without exceeding the caller deadline. Add capped jitter and
#   distinguish connect, TLS, response-header, body-read, and pool-wait timeouts.
# * Instrument attempts, logical requests, budget refusals, circuit transitions,
#   queue age, hedge wins, loser cancellation, and deadline exhaustion with bounded
#   labels. Keep sampled traces redacted and apply access and retention controls.
# * Test simultaneous failures, stale successes after a circuit opens, concurrent
#   half-open callers, cancellation at every await, retry-credit races, exhausted
#   deadlines, pool starvation, slow cleanup, shutdown, and dependency recovery.
# * Run controlled load and fault experiments to prove the gateway reduces user
#   latency without increasing downstream peak load beyond its resilience budget.
#
# A strong solution treats retrying, breaking, hedging, admission, and deadlines as
# one load-control system. It preserves caller intent, bounds amplification, makes
# recovery observable, and never converts an outage into unlimited extra traffic.


if __name__ == "__main__":
    asyncio.run(demo())
