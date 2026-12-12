"""Day 60: Process isolation, subprocess supervision, and secure worker protocols.

A separate process can contain crashes, global state, and some resource leaks, but
process separation is not automatically a security boundary. A production
supervisor still needs a narrow protocol, explicit limits, least-privilege startup,
deadlines, exit-status checks, and reliable cleanup.

This lesson builds a one-shot calculation worker using only the standard library.
The parent sends one bounded JSON line over stdin. The worker validates every field,
executes an allowlisted operation, and returns one bounded JSON line over stdout.
stderr remains a diagnostic channel.

This standard-library lesson targets Python 3.10+.

Learning goals
--------------
1. Launch subprocesses with an argument vector instead of a shell command.
2. Design a small, versioned, bounded, and strictly validated worker protocol.
3. Separate transport errors, worker crashes, timeouts, and rejected jobs.
4. Limit inherited environment state and isolate Python startup with -I.
5. Terminate a slow worker, escalate to kill, reap it, and preserve diagnostics.
6. Explain what process isolation does and does not protect.
7. Test protocol edges without depending on timing for normal behavior.

Teaching notes
--------------
- Never concatenate untrusted text into a shell command. Pass a sequence such as
  [sys.executable, "-I", script, "--worker"] and keep shell=False.
- JSON is data, not authority. Validate types, required keys, unknown keys, sizes,
  numeric domains, and operation names after decoding.
- Do not use pickle across a trust boundary. Unpickling attacker-controlled bytes
  can execute code.
- Bound messages before parsing them. A maximum applied after json.loads is too
  late to prevent an oversized allocation at the protocol boundary.
- stdout carries exactly one machine-readable response. Human diagnostics belong
  on stderr so logging cannot corrupt the protocol.
- A timeout is incomplete until the child has been terminated or killed and reaped.
  Otherwise the caller can leak processes and file descriptors.
- A minimal environment reduces accidental secret inheritance. It is not a complete
  sandbox, because the child still has the user's OS identity and ambient access.
- Python's -I flag ignores PYTHON* environment variables and the user site directory.
  It does not apply CPU, memory, filesystem, network, or system-call restrictions.
- For hostile code, combine a protocol like this with OS-level controls: a dedicated
  account, containers or sandboxes, resource limits, read-only filesystems, network
  policy, and audited capability grants.
- communicate() is appropriate here because the trusted worker emits one tiny,
  bounded response. For an arbitrary executable, stream and cap output while it is
  running so a malicious child cannot make the parent buffer unlimited data.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Final


PROTOCOL_VERSION: Final = 1
MAX_MESSAGE_BYTES: Final = 8_192
MAX_VALUES: Final = 1_000
MAX_DIAGNOSTIC_BYTES: Final = 2_048
ALLOWED_OPERATIONS: Final = frozenset({"sum", "mean", "minimum", "maximum"})


class WorkerError(RuntimeError):
    """Base class for failures at the supervised worker boundary."""


class ProtocolError(WorkerError):
    """The request or response did not satisfy the protocol."""


class WorkerTimeout(WorkerError):
    """The worker exceeded its deadline and was stopped."""


class WorkerCrashed(WorkerError):
    """The worker exited unsuccessfully or emitted no valid response."""


class WorkerRejected(WorkerError):
    """The worker understood a request but rejected the job."""


def _strict_object(
    value: object,
    *,
    required: frozenset[str],
    optional: frozenset[str] = frozenset(),
) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise ProtocolError("message must be a JSON object")
    keys = set(value)
    missing = required - keys
    unknown = keys - required - optional
    if missing:
        raise ProtocolError(f"missing fields: {sorted(missing)}")
    if unknown:
        raise ProtocolError(f"unknown fields: {sorted(unknown)}")
    return value


def _clean_identifier(value: object, field: str) -> str:
    if not isinstance(value, str):
        raise ProtocolError(f"{field} must be a string")
    cleaned = value.strip()
    if not cleaned or len(cleaned) > 64:
        raise ProtocolError(f"{field} must contain 1 to 64 characters")
    if not all(character.isalnum() or character in "-_" for character in cleaned):
        raise ProtocolError(f"{field} contains unsupported characters")
    return cleaned


def _finite_number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProtocolError(f"{field} must be a number")
    converted = float(value)
    if not math.isfinite(converted):
        raise ProtocolError(f"{field} must be finite")
    return converted


def encode_json_line(value: Mapping[str, object]) -> bytes:
    """Encode one compact UTF-8 JSON line and enforce the wire-size limit."""
    try:
        payload = json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise ProtocolError("message is not JSON serializable") from error
    framed = payload + b"\n"
    if len(framed) > MAX_MESSAGE_BYTES:
        raise ProtocolError("encoded message exceeds the protocol limit")
    return framed


def _reject_duplicate_keys(
    pairs: list[tuple[str, object]],
) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ProtocolError(f"duplicate field: {key}")
        result[key] = value
    return result


def decode_json_line(raw: bytes) -> object:
    """Decode exactly one newline-terminated JSON message."""
    if not isinstance(raw, bytes):
        raise TypeError("raw message must be bytes")
    if not raw:
        raise ProtocolError("message is empty")
    if len(raw) > MAX_MESSAGE_BYTES:
        raise ProtocolError("message exceeds the protocol limit")
    if not raw.endswith(b"\n"):
        raise ProtocolError("message must end with a newline")
    if b"\n" in raw[:-1] or b"\r" in raw[:-1]:
        raise ProtocolError("only one JSON line is allowed")
    try:
        text = raw[:-1].decode("utf-8", errors="strict")
    except UnicodeDecodeError as error:
        raise ProtocolError("message must be valid UTF-8") from error
    try:
        return json.loads(text, object_pairs_hook=_reject_duplicate_keys)
    except json.JSONDecodeError as error:
        raise ProtocolError("message is not valid JSON") from error


@dataclass(frozen=True, slots=True)
class JobRequest:
    """A validated calculation request."""

    request_id: str
    operation: str
    values: tuple[float, ...]
    version: int = PROTOCOL_VERSION

    def __post_init__(self) -> None:
        if self.version != PROTOCOL_VERSION:
            raise ProtocolError(f"unsupported protocol version: {self.version}")
        object.__setattr__(
            self,
            "request_id",
            _clean_identifier(self.request_id, "request_id"),
        )
        if self.operation not in ALLOWED_OPERATIONS:
            raise ProtocolError(f"unsupported operation: {self.operation!r}")
        if len(self.values) > MAX_VALUES:
            raise ProtocolError(f"at most {MAX_VALUES} values are allowed")
        checked = tuple(
            _finite_number(value, f"values[{index}]")
            for index, value in enumerate(self.values)
        )
        object.__setattr__(self, "values", checked)

    @classmethod
    def from_message(cls, value: object) -> JobRequest:
        message = _strict_object(
            value,
            required=frozenset({"version", "request_id", "operation", "values"}),
        )
        version = message["version"]
        if isinstance(version, bool) or not isinstance(version, int):
            raise ProtocolError("version must be an integer")
        operation = message["operation"]
        if not isinstance(operation, str):
            raise ProtocolError("operation must be a string")
        values = message["values"]
        if not isinstance(values, list):
            raise ProtocolError("values must be a JSON array")
        return cls(
            request_id=message["request_id"],  # type: ignore[arg-type]
            operation=operation,
            values=tuple(values),  # type: ignore[arg-type]
            version=version,
        )

    def to_line(self) -> bytes:
        return encode_json_line(
            {
                "version": self.version,
                "request_id": self.request_id,
                "operation": self.operation,
                "values": self.values,
            }
        )


@dataclass(frozen=True, slots=True)
class JobReply:
    """A validated success or error response from the worker."""

    request_id: str
    ok: bool
    result: float | None = None
    error: str | None = None
    version: int = PROTOCOL_VERSION

    def __post_init__(self) -> None:
        if self.version != PROTOCOL_VERSION:
            raise ProtocolError(f"unsupported response version: {self.version}")
        object.__setattr__(
            self,
            "request_id",
            _clean_identifier(self.request_id, "request_id"),
        )
        if not isinstance(self.ok, bool):
            raise ProtocolError("ok must be a boolean")
        if self.ok:
            if self.error is not None:
                raise ProtocolError("a successful reply cannot contain an error")
            if self.result is None:
                raise ProtocolError("a successful reply requires a result")
            object.__setattr__(
                self,
                "result",
                _finite_number(self.result, "result"),
            )
        else:
            if self.result is not None:
                raise ProtocolError("an error reply cannot contain a result")
            if not isinstance(self.error, str) or not self.error.strip():
                raise ProtocolError("an error reply requires a message")
            if len(self.error) > 240:
                raise ProtocolError("error message is too long")

    @classmethod
    def success(cls, request_id: str, result: float) -> JobReply:
        return cls(request_id=request_id, ok=True, result=result)

    @classmethod
    def failure(cls, request_id: str, error: str) -> JobReply:
        cleaned = " ".join(error.split())[:240] or "request rejected"
        return cls(request_id=request_id, ok=False, error=cleaned)

    @classmethod
    def from_message(cls, value: object) -> JobReply:
        message = _strict_object(
            value,
            required=frozenset({"version", "request_id", "ok"}),
            optional=frozenset({"result", "error"}),
        )
        version = message["version"]
        if isinstance(version, bool) or not isinstance(version, int):
            raise ProtocolError("version must be an integer")
        return cls(
            request_id=message["request_id"],  # type: ignore[arg-type]
            ok=message["ok"],  # type: ignore[arg-type]
            result=message.get("result"),  # type: ignore[arg-type]
            error=message.get("error"),  # type: ignore[arg-type]
            version=version,
        )

    def to_line(self) -> bytes:
        message: dict[str, object] = {
            "version": self.version,
            "request_id": self.request_id,
            "ok": self.ok,
        }
        if self.ok:
            message["result"] = self.result
        else:
            message["error"] = self.error
        return encode_json_line(message)


def calculate(request: JobRequest) -> float:
    """Execute one allowlisted pure operation."""
    values = request.values
    if not values and request.operation != "sum":
        raise WorkerRejected(f"{request.operation} requires at least one value")
    try:
        if request.operation == "sum":
            return math.fsum(values)
        if request.operation == "mean":
            return math.fsum(values) / len(values)
        if request.operation == "minimum":
            return min(values)
        if request.operation == "maximum":
            return max(values)
    except OverflowError as error:
        raise WorkerRejected("calculation overflowed") from error
    raise AssertionError("validated operation is not implemented")


def read_bounded_line(stream: object) -> bytes:
    """Read one bounded line from a binary stream without an unbounded read."""
    raw = stream.readline(MAX_MESSAGE_BYTES + 1)  # type: ignore[attr-defined]
    if len(raw) > MAX_MESSAGE_BYTES:
        raise ProtocolError("incoming message exceeds the protocol limit")
    if not raw:
        raise ProtocolError("worker received no request")
    if not raw.endswith(b"\n"):
        raise ProtocolError("incoming message is not newline terminated")
    extra = stream.read(1)  # type: ignore[attr-defined]
    if extra:
        raise ProtocolError("worker accepts exactly one request")
    return raw


def worker_main() -> int:
    """Read, validate, execute, and reply to exactly one request."""
    request_id = "unknown"
    try:
        raw = read_bounded_line(sys.stdin.buffer)
        decoded = decode_json_line(raw)
        if isinstance(decoded, dict):
            candidate = decoded.get("request_id")
            if isinstance(candidate, str):
                try:
                    request_id = _clean_identifier(candidate, "request_id")
                except ProtocolError:
                    pass
        request = JobRequest.from_message(decoded)
        request_id = request.request_id
        reply = JobReply.success(request_id, calculate(request))
    except (ProtocolError, WorkerRejected) as error:
        reply = JobReply.failure(request_id, str(error))
    except Exception as error:
        # Do not disclose tracebacks or internal state over the data protocol.
        print(f"worker internal error: {type(error).__name__}", file=sys.stderr)
        reply = JobReply.failure(request_id, "internal worker error")

    sys.stdout.buffer.write(reply.to_line())
    sys.stdout.buffer.flush()
    return 0


def minimal_environment(
    inherited: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Copy a small portability allowlist instead of the whole environment."""
    source = os.environ if inherited is None else inherited
    allowed = (
        "PATH",
        "SYSTEMROOT",
        "WINDIR",
        "TMP",
        "TEMP",
        "TMPDIR",
        "LANG",
        "LC_ALL",
    )
    return {name: source[name] for name in allowed if name in source}


def _stop_process(process: subprocess.Popen[bytes], grace: float) -> None:
    """Terminate, then kill if necessary, and always reap the child."""
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def _diagnostic_text(raw: bytes) -> str:
    clipped = raw[:MAX_DIAGNOSTIC_BYTES]
    text = clipped.decode("utf-8", errors="replace").strip()
    if len(raw) > len(clipped):
        text += " …[truncated]"
    return text


@dataclass(frozen=True, slots=True)
class SupervisedResult:
    """A successful reply plus bounded operational metadata."""

    request_id: str
    result: float
    elapsed_seconds: float
    stderr: str


def run_worker(
    request: JobRequest,
    *,
    timeout: float = 2.0,
    shutdown_grace: float = 0.25,
    script: str | Path | None = None,
    python_executable: str = sys.executable,
    command: Sequence[str] | None = None,
) -> SupervisedResult:
    """Run one isolated worker and classify every completion path."""
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        raise TypeError("timeout must be a number")
    if timeout <= 0:
        raise ValueError("timeout must be positive")
    if (
        isinstance(shutdown_grace, bool)
        or not isinstance(shutdown_grace, (int, float))
    ):
        raise TypeError("shutdown_grace must be a number")
    if shutdown_grace <= 0:
        raise ValueError("shutdown_grace must be positive")

    if command is None:
        worker_script = Path(__file__ if script is None else script).resolve()
        if not worker_script.is_file():
            raise FileNotFoundError(f"worker script does not exist: {worker_script}")
        checked_command = [
            python_executable,
            "-I",
            str(worker_script),
            "--worker",
        ]
    else:
        if script is not None:
            raise ValueError("script and command are mutually exclusive")
        if (
            isinstance(command, (str, bytes))
            or not command
            or not all(isinstance(part, str) and part for part in command)
        ):
            raise TypeError("command must be a non-empty sequence of strings")
        checked_command = list(command)

    started = time.monotonic()
    process = subprocess.Popen(
        checked_command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=minimal_environment(),
        shell=False,
    )
    try:
        try:
            stdout, stderr = process.communicate(
                input=request.to_line(),
                timeout=float(timeout),
            )
        except subprocess.TimeoutExpired as error:
            _stop_process(process, float(shutdown_grace))
            # communicate after reaping drains any final bounded diagnostics.
            _, final_stderr = process.communicate()
            detail = _diagnostic_text(final_stderr)
            suffix = f": {detail}" if detail else ""
            raise WorkerTimeout(
                f"worker exceeded {timeout:.3f} seconds{suffix}"
            ) from error
    finally:
        if process.poll() is None:
            _stop_process(process, float(shutdown_grace))

    elapsed = time.monotonic() - started
    diagnostics = _diagnostic_text(stderr)
    if len(stdout) > MAX_MESSAGE_BYTES:
        raise ProtocolError("worker response exceeds the protocol limit")
    if process.returncode != 0:
        suffix = f": {diagnostics}" if diagnostics else ""
        raise WorkerCrashed(
            f"worker exited with status {process.returncode}{suffix}"
        )
    if not stdout:
        raise WorkerCrashed("worker exited without a response")

    reply = JobReply.from_message(decode_json_line(stdout))
    if reply.request_id != request.request_id:
        raise ProtocolError("response request_id does not match the request")
    if not reply.ok:
        raise WorkerRejected(reply.error or "worker rejected the request")
    assert reply.result is not None
    return SupervisedResult(
        request_id=reply.request_id,
        result=reply.result,
        elapsed_seconds=elapsed,
        stderr=diagnostics,
    )


def run_self_checks() -> None:
    """Exercise schema, bounds, calculations, and the real subprocess path."""
    request = JobRequest("job-60", "mean", (2, 4.0, 6))
    assert request.values == (2.0, 4.0, 6.0)
    assert calculate(request) == 4.0
    assert JobRequest.from_message(decode_json_line(request.to_line())) == request
    assert calculate(JobRequest("empty-sum", "sum", ())) == 0.0

    try:
        JobRequest("bad", "execute", (1,))
    except ProtocolError:
        pass
    else:
        raise AssertionError("operations must be allowlisted")

    try:
        JobRequest.from_message(
            {
                "version": 1,
                "request_id": "bad",
                "operation": "sum",
                "values": [True],
            }
        )
    except ProtocolError:
        pass
    else:
        raise AssertionError("booleans must not pass as numbers")

    try:
        JobRequest.from_message(
            {
                "version": 1,
                "request_id": "bad",
                "operation": "sum",
                "values": [],
                "surprise": "field",
            }
        )
    except ProtocolError:
        pass
    else:
        raise AssertionError("unknown fields must be rejected")

    try:
        decode_json_line(b"{}")
    except ProtocolError:
        pass
    else:
        raise AssertionError("messages must be newline terminated")

    try:
        decode_json_line(b'{"version":1,"version":1}\n')
    except ProtocolError:
        pass
    else:
        raise AssertionError("duplicate JSON fields must be rejected")

    try:
        calculate(JobRequest("overflow", "sum", (1e308, 1e308)))
    except WorkerRejected:
        pass
    else:
        raise AssertionError("numeric overflow must become a rejected job")

    try:
        encode_json_line({"payload": "x" * MAX_MESSAGE_BYTES})
    except ProtocolError:
        pass
    else:
        raise AssertionError("oversized outgoing messages must be rejected")

    error_reply = JobReply.failure("job-60", " invalid   values ")
    assert error_reply.error == "invalid values"
    assert JobReply.from_message(decode_json_line(error_reply.to_line())) == error_reply

    # This check launches this same file in isolated mode. The command parameter
    # also provides a safe argument-vector seam for tests; shell remains disabled.
    # No network, user input, random data, or timing assertion is involved.
    result = run_worker(JobRequest("integration", "maximum", (-3, 5, 2)))
    assert result.request_id == "integration"
    assert result.result == 5.0
    assert result.stderr == ""


def demo() -> None:
    """Run two supervised calculations and print bounded metadata."""
    jobs = (
        JobRequest("total", "sum", (10.5, 2, -0.5)),
        JobRequest("average", "mean", (5, 10, 15, 20)),
    )
    for job in jobs:
        outcome = run_worker(job)
        print(
            f"{outcome.request_id}: result={outcome.result:g}, "
            f"elapsed={outcome.elapsed_seconds:.4f}s"
        )


# Practice exercises
# ------------------
# 1. Add a "weighted_mean" operation. Define its request schema explicitly rather
#    than overloading values with alternating numbers. Test empty data, mismatched
#    lengths, zero total weight, negative weights, NaN, and the exact size limit.
# 2. Add a startup handshake containing protocol version and worker capabilities.
#    The parent must reject duplicate, missing, or unsupported capability names.
# 3. Add an optional maximum stderr size that is enforced while the worker runs.
#    Avoid deadlock when stdout and stderr are both active.
# 4. Add a retry policy for WorkerCrashed only. Use an attempt budget and jittered
#    backoff, preserve one logical request_id, and never retry WorkerRejected.
# 5. On POSIX, add a preexec resource-limit function for CPU time and address space.
#    Document why preexec_fn is unsafe in a threaded parent and evaluate a wrapper
#    executable, container policy, or service manager as a production alternative.

# Solutions / clear guidance
# --------------------------
# 1. Introduce a second request dataclass or a tagged union of strict request types.
#    Keep per-operation validation near the data model and use math.fsum for stable
#    accumulation. Do not accept ambiguous arrays whose meaning depends on position.
# 2. Make the first worker message a strict object such as
#    {"version": 1, "kind": "ready", "capabilities": ["sum", "mean"]}. Bound it,
#    validate it exactly, then send work. Give startup and job execution separate
#    deadlines so a stuck import is distinguishable from a slow job.
# 3. Read both pipes concurrently with selectors on POSIX or dedicated reader
#    threads portably. Stop at the configured byte count, terminate the process,
#    join reader threads, close descriptors, and report a classified limit error.
# 4. Retry only failures proven transient. Use monotonic deadlines so backoff cannot
#    extend the caller's total budget. Attach attempt numbers to diagnostics, while
#    keeping the job id stable so downstream effects can be idempotent.
# 5. resource.setrlimit can constrain a child on supported POSIX systems, but the
#    interval between fork and exec is dangerous in a multi-threaded program.
#    Prefer launching through a small audited wrapper or letting the operating
#    environment apply cgroups, job objects, profiles, and privilege separation.

# Expert challenge / mini-project
# --------------------------------
# Build a production-oriented local worker pool for untrusted documents:
#
# * Define versioned request, progress, result, cancellation, heartbeat, and shutdown
#   messages. Bound every frame and reject unknown fields and message sequences.
# * Start workers with an argument vector, isolated Python mode, a minimal
#   environment, a dedicated temporary directory, and explicit capabilities.
# * Apply platform-appropriate CPU, memory, process-count, filesystem, and network
#   restrictions. Document which controls are enforcement and which are conventions.
# * Give startup, heartbeat, job, cancellation, and shutdown separate deadlines.
#   Escalate from cooperative cancellation to terminate and kill, then always reap.
# * Stream stdout and stderr without deadlock, cap diagnostics, redact secrets, and
#   correlate events with stable job and worker identifiers.
# * Use a bounded queue and backpressure. Model worker states explicitly and replace
#   crashed or unhealthy workers without exceeding a restart budget.
# * Make retries idempotent. A timed-out worker may have completed an external side
#   effect, so require idempotency keys or a durable result ledger before retrying.
# * Test malformed UTF-8, oversized frames, duplicate keys, unsupported versions,
#   NaN/infinity, partial writes, noisy stderr, silent exits, signals, hangs,
#   cancellation races, restart storms, and clean application shutdown.
# * Benchmark cold-start latency, steady-state throughput, p50/p95/p99 job latency,
#   memory per worker, failure-recovery time, and queue saturation behavior.
#
# A strong solution makes the protocol state machine auditable, treats every process
# completion path as data, proves that limits are enforced before expensive work,
# and clearly separates Python-level validation from real OS security boundaries.


if __name__ == "__main__":
    if "--worker" in sys.argv[1:]:
        raise SystemExit(worker_main())
    run_self_checks()
    demo()
