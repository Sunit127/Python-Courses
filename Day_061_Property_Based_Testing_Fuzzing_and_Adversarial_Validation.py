"""Day 61: Property-based testing, fuzzing, and adversarial validation.

Example-based tests prove behavior for cases you remembered to write. Property-
based tests describe invariants and search a much larger input space. Fuzzing pushes
malformed or mutated data through a boundary to find crashes, hangs, and validation
gaps. Used together, they turn assumptions into executable evidence.

This lesson builds a tiny deterministic property runner, a counterexample shrinker,
a checksummed packet codec, metamorphic tests, and a model-based stack test. The
standard-library implementation teaches the mechanics; production projects should
usually use a mature engine such as Hypothesis and a dedicated coverage-guided
fuzzer where appropriate.

This standard-library lesson targets Python 3.10+.

Learning goals
--------------
1. Express general invariants instead of enumerating only expected examples.
2. Generate valid, boundary-heavy, and malformed inputs reproducibly.
3. Preserve a seed, trial number, original case, and minimized counterexample.
4. Shrink failures without changing whether the property still fails.
5. Test round trips, canonical encodings, metamorphic relations, and state models.
6. Fuzz a parser while bounding input size, work, and accepted exception types.
7. Distinguish randomized testing from security-grade randomness and formal proof.

Teaching notes
--------------
- A useful property is specific and falsifiable: decode(encode(value)) == value,
  normalization is idempotent, or an implementation agrees with a simple model.
- Generators should create both ordinary and difficult values: empty collections,
  exact limits, repeated values, zero, negative numbers, and unusual byte patterns.
- A fixed seed makes a run reproducible. Log it with the zero-based trial index and
  serialized case. Randomized tests without replay information create flaky bugs.
- Shrinking is part of the debugging experience. A three-item counterexample is
  much more useful than a thousand-item failure, but the shrinker must re-run the
  same property and keep only candidates that still fail.
- Round-trip tests alone can let paired bugs cancel out. Add a reference oracle,
  canonical representation, independent invariant, or metamorphic relationship.
- A fuzz target should be deterministic, fast, isolated from the network and real
  credentials, and strict about resources. Bound bytes before parsing.
- Expected validation errors are normal fuzz outcomes. Unexpected exception types,
  process crashes, excessive allocation, and timeouts are findings.
- random.Random is ideal for deterministic teaching and test generation. It is not
  suitable for passwords, tokens, or other security decisions.
- Passing many trials raises confidence; it does not prove correctness. Combine
  properties with examples, static analysis, code review, and targeted regression
  tests for every discovered bug.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
import random
import struct
from typing import Generic, TypeVar
import zlib


T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class PropertyReport:
    """Metadata from a successful deterministic property run."""

    name: str
    trials: int
    seed: int


class PropertyFailure(AssertionError, Generic[T]):
    """A reproducible property failure with its smallest discovered case."""

    def __init__(
        self,
        *,
        name: str,
        seed: int,
        trial: int,
        original: T,
        minimal: T,
    ) -> None:
        self.name = name
        self.seed = seed
        self.trial = trial
        self.original = original
        self.minimal = minimal
        super().__init__(
            f"{name!r} failed at trial {trial} with seed {seed}; "
            f"minimal counterexample: {minimal!r}"
        )


def _property_fails(predicate: Callable[[T], object], value: T) -> bool:
    """Treat False or an ordinary exception as a falsified property."""
    try:
        return predicate(value) is False
    except Exception:
        # Do not catch BaseException: cancellation and interpreter exits are not
        # ordinary counterexamples.
        return True


def minimize_failure(
    value: T,
    predicate: Callable[[T], object],
    shrink: Callable[[T], Iterable[T]],
    *,
    max_candidates: int = 10_000,
) -> T:
    """Greedily keep simpler candidates that preserve the failure."""
    if max_candidates <= 0:
        raise ValueError("max_candidates must be positive")
    if not _property_fails(predicate, value):
        raise ValueError("the starting value does not fail the property")

    current = value
    examined = 0
    while examined < max_candidates:
        improved = False
        seen: set[str] = set()
        for candidate in shrink(current):
            examined += 1
            marker = repr(candidate)
            if marker in seen or candidate == current:
                continue
            seen.add(marker)
            if _property_fails(predicate, candidate):
                current = candidate
                improved = True
                break
            if examined >= max_candidates:
                break
        if not improved:
            return current
    return current


def check_property(
    name: str,
    generate: Callable[[random.Random], T],
    predicate: Callable[[T], object],
    *,
    trials: int = 100,
    seed: int = 0,
    shrink: Callable[[T], Iterable[T]] | None = None,
) -> PropertyReport:
    """Generate cases, fail reproducibly, and optionally shrink the first failure."""
    if not name.strip():
        raise ValueError("name must not be empty")
    if isinstance(trials, bool) or not isinstance(trials, int) or trials <= 0:
        raise ValueError("trials must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")

    rng = random.Random(seed)
    for trial in range(trials):
        value = generate(rng)
        if _property_fails(predicate, value):
            minimal = (
                minimize_failure(value, predicate, shrink)
                if shrink is not None
                else value
            )
            raise PropertyFailure(
                name=name,
                seed=seed,
                trial=trial,
                original=value,
                minimal=minimal,
            )
    return PropertyReport(name=name, trials=trials, seed=seed)


def integer_lists(
    rng: random.Random,
    *,
    max_size: int = 40,
    minimum: int = -1_000,
    maximum: int = 1_000,
) -> list[int]:
    """Generate lists with an explicit bias toward useful boundaries."""
    if max_size < 0 or minimum > maximum:
        raise ValueError("invalid generator bounds")
    interesting = (minimum, -1, 0, 1, maximum)
    size = rng.choice((0, 1, 2, 3, max_size, rng.randint(0, max_size)))
    return [
        rng.choice(interesting) if rng.random() < 0.35 else rng.randint(minimum, maximum)
        for _ in range(size)
    ]


def shrink_int(value: int) -> Iterator[int]:
    """Yield progressively simpler integers, generally moving toward zero."""
    if value == 0:
        return
    yield 0
    candidate = value
    while abs(candidate) > 1:
        candidate = int(candidate / 2)
        yield candidate
    yield 1 if value > 0 else -1


def shrink_int_list(values: list[int]) -> Iterator[list[int]]:
    """Remove chunks, then simplify individual values."""
    if values:
        yield []
    chunk = max(1, len(values) // 2)
    while chunk:
        for start in range(0, len(values), chunk):
            yield values[:start] + values[start + chunk :]
        chunk //= 2
    for index, value in enumerate(values):
        for smaller in shrink_int(value):
            candidate = values.copy()
            candidate[index] = smaller
            yield candidate


def intentionally_buggy_total(values: Sequence[int]) -> int:
    """A demonstration bug: long inputs accidentally omit their final item."""
    if len(values) >= 3:
        return sum(values[:-1])
    return sum(values)


def total_matches_reference(values: list[int]) -> None:
    """An independent reference-oracle property used to expose the demo bug."""
    assert intentionally_buggy_total(values) == sum(values)


class PacketError(ValueError):
    """A byte string is not one canonical packet."""


MAGIC = b"PC"
VERSION = 1
MAX_PAYLOAD_BYTES = 256
HEADER = struct.Struct(">2sBBH")
CHECKSUM = struct.Struct(">I")


@dataclass(frozen=True, slots=True)
class Packet:
    """A small value object used by the codec properties."""

    kind: int
    payload: bytes

    def __post_init__(self) -> None:
        if isinstance(self.kind, bool) or not isinstance(self.kind, int):
            raise TypeError("kind must be an integer")
        if not 0 <= self.kind <= 255:
            raise ValueError("kind must fit in one unsigned byte")
        if not isinstance(self.payload, bytes):
            raise TypeError("payload must be bytes")
        if len(self.payload) > MAX_PAYLOAD_BYTES:
            raise ValueError("payload exceeds the packet limit")


def encode_packet(packet: Packet) -> bytes:
    """Encode one canonical, length-delimited, checksummed packet."""
    header = HEADER.pack(MAGIC, VERSION, packet.kind, len(packet.payload))
    body = header + packet.payload
    return body + CHECKSUM.pack(zlib.crc32(body))


def decode_packet(raw: bytes) -> Packet:
    """Decode exactly one bounded packet and reject all trailing bytes."""
    if not isinstance(raw, bytes):
        raise TypeError("raw packet must be bytes")
    maximum_size = HEADER.size + MAX_PAYLOAD_BYTES + CHECKSUM.size
    if len(raw) > maximum_size:
        raise PacketError("packet exceeds the wire-size limit")
    if len(raw) < HEADER.size + CHECKSUM.size:
        raise PacketError("packet is truncated")

    magic, version, kind, payload_length = HEADER.unpack_from(raw)
    if magic != MAGIC:
        raise PacketError("bad packet magic")
    if version != VERSION:
        raise PacketError("unsupported packet version")
    if payload_length > MAX_PAYLOAD_BYTES:
        raise PacketError("declared payload exceeds the limit")

    expected_size = HEADER.size + payload_length + CHECKSUM.size
    if len(raw) != expected_size:
        raise PacketError("packet length does not match its header")
    payload_end = HEADER.size + payload_length
    expected_checksum = CHECKSUM.unpack_from(raw, payload_end)[0]
    actual_checksum = zlib.crc32(raw[:payload_end])
    if expected_checksum != actual_checksum:
        raise PacketError("packet checksum does not match")
    return Packet(kind=kind, payload=raw[HEADER.size:payload_end])


def packets(rng: random.Random) -> Packet:
    """Generate valid packets, emphasizing empty and maximum payloads."""
    size = rng.choice(
        (0, 1, 2, MAX_PAYLOAD_BYTES - 1, MAX_PAYLOAD_BYTES, rng.randrange(0, 33))
    )
    return Packet(kind=rng.randrange(256), payload=rng.randbytes(size))


def packet_round_trip(packet: Packet) -> None:
    encoded = encode_packet(packet)
    assert decode_packet(encoded) == packet
    assert len(encoded) <= HEADER.size + MAX_PAYLOAD_BYTES + CHECKSUM.size


def arbitrary_bytes(rng: random.Random) -> bytes:
    """Generate raw byte strings around parser boundaries."""
    maximum_size = HEADER.size + MAX_PAYLOAD_BYTES + CHECKSUM.size
    size = rng.choice(
        (0, 1, HEADER.size - 1, HEADER.size, maximum_size, maximum_size + 1, rng.randrange(maximum_size + 17))
    )
    return rng.randbytes(size)


def decoder_accepts_only_canonical_packets(raw: bytes) -> None:
    """Malformed bytes may be rejected, but accepted bytes must be canonical."""
    try:
        packet = decode_packet(raw)
    except PacketError:
        return
    assert encode_packet(packet) == raw


def mutate_bytes(raw: bytes, rng: random.Random) -> bytes:
    """Apply one bounded mutation to a known-valid seed input."""
    operation = rng.choice(("flip", "delete", "insert", "truncate"))
    data = bytearray(raw)
    if operation == "flip" and data:
        index = rng.randrange(len(data))
        data[index] ^= 1 << rng.randrange(8)
    elif operation == "delete" and data:
        del data[rng.randrange(len(data))]
    elif operation == "insert" and len(data) < 300:
        data.insert(rng.randrange(len(data) + 1), rng.randrange(256))
    elif operation == "truncate" and data:
        del data[rng.randrange(len(data)) :]
    return bytes(data)


def fuzz_decoder(*, seed: int, trials: int = 500) -> PropertyReport:
    """Mix raw bytes with mutations of valid packets in a reproducible fuzz run."""
    def generate(rng: random.Random) -> bytes:
        if rng.random() < 0.5:
            return arbitrary_bytes(rng)
        return mutate_bytes(encode_packet(packets(rng)), rng)

    return check_property(
        "packet decoder accepts only canonical packets",
        generate,
        decoder_accepts_only_canonical_packets,
        trials=trials,
        seed=seed,
    )


def normalize_tags(tags: Iterable[str]) -> tuple[str, ...]:
    """Return a canonical, case-insensitive set of non-empty tags."""
    cleaned = {tag.strip().casefold() for tag in tags if tag.strip()}
    return tuple(sorted(cleaned))


def tag_cases(rng: random.Random) -> list[str]:
    alphabet = ("Python", " TESTING ", "security", "API", "", "  ", "PyThOn")
    return [rng.choice(alphabet) for _ in range(rng.randrange(20))]


def tag_normalization_is_metamorphic(tags: list[str]) -> None:
    """Check idempotence plus transformations that should preserve the result."""
    normalized = normalize_tags(tags)
    assert normalize_tags(normalized) == normalized
    assert normalize_tags(reversed(tags)) == normalized
    decorated = [f"  {tag.swapcase()}  " for tag in tags]
    assert normalize_tags(decorated) == normalized


@dataclass(frozen=True, slots=True)
class StackOperation:
    action: str
    value: int | None = None


class BoundedStack:
    """A stateful system tested against a simpler list model."""

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self._capacity = capacity
        self._items: list[int] = []

    def push(self, value: int) -> bool:
        if len(self._items) == self._capacity:
            return False
        self._items.append(value)
        return True

    def pop(self) -> int | None:
        return self._items.pop() if self._items else None

    def snapshot(self) -> tuple[int, ...]:
        return tuple(self._items)


def operation_sequences(rng: random.Random) -> list[StackOperation]:
    operations: list[StackOperation] = []
    for _ in range(rng.randrange(80)):
        if rng.random() < 0.6:
            operations.append(StackOperation("push", rng.randint(-20, 20)))
        else:
            operations.append(StackOperation("pop"))
    return operations


def stack_matches_model(operations: list[StackOperation]) -> None:
    """Apply every command to the implementation and an obviously simple model."""
    capacity = 5
    stack = BoundedStack(capacity)
    model: list[int] = []

    for operation in operations:
        if operation.action == "push":
            assert operation.value is not None
            expected = len(model) < capacity
            actual = stack.push(operation.value)
            assert actual is expected
            if expected:
                model.append(operation.value)
        elif operation.action == "pop":
            expected_value = model.pop() if model else None
            assert stack.pop() == expected_value
        else:
            raise AssertionError(f"unknown generated operation: {operation.action}")
        assert stack.snapshot() == tuple(model)


def run_self_checks() -> tuple[PropertyReport, ...]:
    """Run deterministic properties, fuzz cases, shrinking, and model checks."""
    reports = (
        check_property(
            "packet round trip",
            packets,
            packet_round_trip,
            trials=250,
            seed=61_001,
        ),
        fuzz_decoder(seed=61_002, trials=600),
        check_property(
            "tag normalization metamorphic relations",
            tag_cases,
            tag_normalization_is_metamorphic,
            trials=200,
            seed=61_003,
            shrink=lambda values: (values[:index] + values[index + 1 :] for index in range(len(values))),
        ),
        check_property(
            "bounded stack agrees with list model",
            operation_sequences,
            stack_matches_model,
            trials=250,
            seed=61_004,
        ),
    )

    # Deliberately test the teaching bug and verify that replay + shrinking work.
    try:
        check_property(
            "buggy total agrees with sum",
            integer_lists,
            total_matches_reference,
            trials=500,
            seed=61_005,
            shrink=shrink_int_list,
        )
    except PropertyFailure as failure:
        assert failure.seed == 61_005
        assert len(failure.minimal) == 3
        assert failure.minimal[-1] != 0
        assert _property_fails(total_matches_reference, failure.minimal)
    else:
        raise AssertionError("the demonstration property should expose the known bug")

    # Exact regression examples remain valuable after randomized discovery.
    packet = Packet(kind=0, payload=b"")
    assert decode_packet(encode_packet(packet)) == packet
    try:
        decode_packet(encode_packet(Packet(7, b"safe")) + b"trailing")
    except PacketError:
        pass
    else:
        raise AssertionError("trailing bytes must be rejected")

    return reports


def demo() -> None:
    """Print successful runs and one minimized, reproducible finding."""
    for report in run_self_checks():
        print(f"PASS {report.name}: {report.trials} trials, seed={report.seed}")

    try:
        check_property(
            "demonstration buggy total",
            integer_lists,
            total_matches_reference,
            trials=100,
            seed=61_006,
            shrink=shrink_int_list,
        )
    except PropertyFailure as failure:
        print(
            "EXPECTED FINDING "
            f"seed={failure.seed} trial={failure.trial} minimal={failure.minimal!r}"
        )


# Practice exercises
# ------------------
# 1. Add a property for a currency parser. Generate signs, leading zeroes, boundary
#    values, whitespace, invalid separators, and very long inputs. Compare it with
#    an integer-cents reference model; do not use binary floating point as an oracle.
# 2. Improve shrink_int_list so it chooses the smallest candidate by an explicit
#    complexity measure instead of accepting the first failing candidate.
# 3. Add a packet mutation that changes two coordinated fields. Confirm that a
#    checksum-only property is insufficient, then add semantic field invariants.
# 4. Extend the model-based test with peek and clear operations. Introduce a defect
#    in BoundedStack, capture the seed, minimize the command sequence, then preserve
#    that sequence as a named regression test.
# 5. Run the packet target with a mature property engine or coverage-guided fuzzer.
#    Compare discovered cases, shrinking quality, execution speed, and replay data.

# Solutions / clear guidance
# --------------------------
# 1. Generate a structured amount first, render valid and invalid textual variants,
#    and compare successful parses to signed integer cents. Bound the text before
#    parsing and reject ambiguous or locale-dependent forms explicitly.
# 2. Define complexity as (len(values), sum(abs(value)), repr(values)). Explore
#    candidates with a priority queue, remember visited cases, and keep the smallest
#    failing value. Cap evaluations so shrinking itself cannot exhaust resources.
# 3. Mutate length and payload together, then recompute the checksum. The frame is
#    structurally valid, so only domain rules for kind and payload can reject it.
#    Checksums detect accidental corruption; they do not authenticate hostile data.
# 4. Keep the list model boring. Generate commands independently, check state after
#    every transition, and shrink by deleting command chunks before simplifying
#    values. Add the final minimized sequence as a deterministic unit test.
# 5. Expose a function that accepts bytes and has no I/O or global state. Configure
#    strict size and time limits, save the corpus, record tool versions and seeds,
#    and turn each confirmed finding into a small permanent regression test.

# Expert challenge / mini-project
# --------------------------------
# Build an adversarial validation harness for the secure worker protocol from Day 60:
#
# * Model valid request and reply schemas as typed values, then generate canonical
#   JSON frames plus malformed UTF-8, duplicate keys, unknown fields, wrong types,
#   unsupported versions, NaN spellings, oversized values, and partial frames.
# * Define independent properties for round trips, canonical encoding, strict
#   rejection, request/reply correlation, allowlisted operations, and bounded errors.
# * Generate stateful sequences covering startup, ready, request, cancellation,
#   response, shutdown, crash, timeout, and restart. Compare the supervisor with a
#   small protocol-state model after every action.
# * Add controlled child behaviors: slow reads, partial writes, large stderr, silent
#   exits, invalid JSON, wrong request IDs, nonzero exits, and ignored termination.
#   Use subprocess deadlines and always reap children.
# * Preserve every seed, trial, mutation, platform, Python version, and minimized
#   input. Store a bounded corpus and replay it in CI before randomized trials.
# * Isolate fuzz workers from credentials and networks. Apply OS resource controls,
#   cap processes and files, and distinguish a Python exception from a native crash,
#   timeout, memory limit, or sanitizer finding.
# * Measure executions per second, unique paths or behaviors, corpus growth, time to
#   first failure, shrink cost, and flaky reproduction rate.
#
# A strong solution makes failures deterministic and small, proves limits before
# expensive parsing, uses independent oracles so paired bugs cannot hide, and turns
# every confirmed discovery into a readable permanent regression test.


if __name__ == "__main__":
    demo()
