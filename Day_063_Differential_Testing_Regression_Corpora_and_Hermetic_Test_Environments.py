"""Day 63: Differential testing, regression corpora, and hermetic environments.

Example-based, property-based, and mutation tests ask different questions. A
differential test adds another powerful question: do two independent ways of
computing the same result agree? The second implementation might be an older
version, a simple reference model, another library, another language, or a
service already trusted for a carefully defined input domain.

This lesson compares independent checkout quote implementations, turns a found
boundary failure into a durable JSON Lines regression corpus, and runs tests in
an explicit temporary environment. The examples use only the standard library,
perform no network access, and leave no files behind.

This standard-library lesson targets Python 3.10+.

Learning goals
--------------
1. Choose an independent differential oracle and define its trusted domain.
2. Compare structured results and failures, not unstable text or object identity.
3. Generate deterministic boundary-heavy cases and shrink a mismatch.
4. Promote every confirmed defect into a reviewed, versioned regression corpus.
5. Validate corpus schemas, stable case IDs, provenance, and expected outcomes.
6. Isolate time, randomness, configuration, filesystem state, and process globals.
7. Detect oracle disagreement without automatically declaring either side correct.

Teaching notes
--------------
- Differential agreement is evidence, not proof. Two implementations can share a
  bug, copy the same algorithm, or interpret an ambiguous requirement differently.
- Independence matters. A tiny, obviously correct reference model is often more
  valuable than a second optimized implementation built from the same helpers.
- Compare normalized public outcomes. Ignore documented nondeterminism such as
  generated IDs, ordering of explicitly unordered values, or diagnostic wording.
- Compare failures too. If one implementation rejects an input and another accepts
  it, that is a meaningful mismatch even when neither returned a value.
- Start with boundary partitions and a deterministic seed. Record the seed and the
  exact input, but save a minimized concrete regression case instead of depending
  forever on the generator that happened to discover it.
- A regression corpus is executable evidence. Give each case a stable content ID,
  expected result, source, reason, and specification version. Review changes to an
  expected result as carefully as production code.
- Never bless the candidate's output automatically. Reproduce the mismatch, consult
  the specification or a domain owner, then record the adjudicated expectation.
- Hermetic tests own their inputs and outputs. Inject a clock, random generator,
  configuration mapping, and temporary root rather than reading ambient machine
  state. Network access should be disabled or replaced with a local fake.
- A fixed seed alone is not hermetic if tests share one mutable random generator.
  Build a fresh environment per test so execution order cannot change the result.
- Run the trusted corpus on every change. Run broader differential exploration in
  CI or scheduled jobs, and retain enough provenance to replay every failure.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import tempfile
from types import MappingProxyType


SPECIFICATION_VERSION = 1
ALLOWED_COUNTRIES = frozenset({"NP", "IN"})
ALLOWED_COUPONS = frozenset({None, "SAVE10", "FLAT500"})


class QuoteInputError(ValueError):
    """The quote request is outside the documented comparison domain."""


@dataclass(frozen=True, slots=True)
class QuoteRequest:
    """Validated input shared by both independently implemented calculators."""

    subtotal_cents: int
    item_count: int
    is_member: bool
    country: str = "NP"
    coupon: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.subtotal_cents, bool) or not isinstance(
            self.subtotal_cents, int
        ):
            raise QuoteInputError("subtotal_cents must be an integer")
        if self.subtotal_cents < 0:
            raise QuoteInputError("subtotal_cents must not be negative")
        if isinstance(self.item_count, bool) or not isinstance(self.item_count, int):
            raise QuoteInputError("item_count must be an integer")
        if self.item_count <= 0:
            raise QuoteInputError("item_count must be positive")
        if not isinstance(self.is_member, bool):
            raise QuoteInputError("is_member must be a Boolean")
        if not isinstance(self.country, str):
            raise QuoteInputError("country must be a string")
        if self.country not in ALLOWED_COUNTRIES:
            raise QuoteInputError(f"unsupported country: {self.country!r}")
        if self.coupon is not None and not isinstance(self.coupon, str):
            raise QuoteInputError("coupon must be a string or None")
        if self.coupon not in ALLOWED_COUPONS:
            raise QuoteInputError(f"unsupported coupon: {self.coupon!r}")


@dataclass(frozen=True, slots=True)
class Quote:
    discount_cents: int
    shipping_cents: int
    total_cents: int

    def __post_init__(self) -> None:
        for field_name, value in (
            ("discount_cents", self.discount_cents),
            ("shipping_cents", self.shipping_cents),
            ("total_cents", self.total_cents),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{field_name} must be an integer")
            if value < 0:
                raise ValueError(f"{field_name} must not be negative")


QuoteFunction = Callable[[QuoteRequest], Quote]


def reference_quote(request: QuoteRequest) -> Quote:
    """Small specification model: clarity is more important than cleverness."""
    member_discount = request.subtotal_cents * 5 // 100 if request.is_member else 0
    if request.coupon is None:
        coupon_discount = 0
    elif request.coupon == "SAVE10":
        coupon_discount = request.subtotal_cents * 10 // 100
    else:  # FLAT500
        coupon_discount = min(500, request.subtotal_cents)

    # Discounts do not stack. Free shipping uses the pre-discount subtotal.
    discount = max(member_discount, coupon_discount)
    if request.subtotal_cents >= 5_000:
        shipping = 0
    else:
        shipping = 700 + 120 * (request.item_count - 1)
        if request.country == "IN":
            shipping += 300
    total = request.subtotal_cents - discount + shipping
    return Quote(discount, shipping, total)


def candidate_quote(request: QuoteRequest) -> Quote:
    """Equivalent table-oriented implementation intended for production use."""
    percentages = [5 if request.is_member else 0]
    fixed_discount = 0
    if request.coupon == "SAVE10":
        percentages.append(10)
    elif request.coupon == "FLAT500":
        fixed_discount = 500

    percentage_discount = request.subtotal_cents * max(percentages) // 100
    discount = min(
        request.subtotal_cents,
        max(percentage_discount, fixed_discount),
    )
    domestic_surcharge = {"NP": 0, "IN": 300}[request.country]
    shipping = (
        0
        if request.subtotal_cents >= 5_000
        else 700 + 120 * (request.item_count - 1) + domestic_surcharge
    )
    return Quote(
        discount_cents=discount,
        shipping_cents=shipping,
        total_cents=request.subtotal_cents - discount + shipping,
    )


def legacy_buggy_quote(request: QuoteRequest) -> Quote:
    """Historical defect: the free-shipping threshold used discounted subtotal."""
    correct = candidate_quote(request)
    discounted_subtotal = request.subtotal_cents - correct.discount_cents
    if request.subtotal_cents >= 5_000 and discounted_subtotal < 5_000:
        shipping = 700 + 120 * (request.item_count - 1)
        if request.country == "IN":
            shipping += 300
        return Quote(
            discount_cents=correct.discount_cents,
            shipping_cents=shipping,
            total_cents=discounted_subtotal + shipping,
        )
    return correct


@dataclass(frozen=True, slots=True)
class Outcome:
    """A normalized public result or exception category."""

    kind: str
    value: tuple[int, int, int] | None = None
    error_type: str | None = None


def capture_outcome(function: QuoteFunction, request: QuoteRequest) -> Outcome:
    """Capture stable behavior without comparing exception messages."""
    try:
        quote = function(request)
    except Exception as error:  # Differential harnesses must observe both sides.
        return Outcome(kind="error", error_type=type(error).__name__)
    return Outcome(
        kind="value",
        value=(quote.discount_cents, quote.shipping_cents, quote.total_cents),
    )


@dataclass(frozen=True, slots=True)
class Mismatch:
    request: QuoteRequest
    reference: Outcome
    candidate: Outcome


@dataclass(frozen=True, slots=True)
class DifferentialReport:
    compared: int
    mismatches: tuple[Mismatch, ...]

    @property
    def agreed(self) -> bool:
        return not self.mismatches


def compare_implementations(
    requests: Iterable[QuoteRequest],
    reference: QuoteFunction,
    candidate: QuoteFunction,
    *,
    mismatch_limit: int = 100,
) -> DifferentialReport:
    """Compare deterministic normalized outcomes and retain bounded evidence."""
    if mismatch_limit <= 0:
        raise ValueError("mismatch_limit must be positive")
    compared = 0
    mismatches: list[Mismatch] = []
    for request in requests:
        compared += 1
        left = capture_outcome(reference, request)
        right = capture_outcome(candidate, request)
        if left != right and len(mismatches) < mismatch_limit:
            mismatches.append(Mismatch(request, left, right))
    return DifferentialReport(compared, tuple(mismatches))


def boundary_requests(seed: int = 63, random_cases: int = 80) -> tuple[QuoteRequest, ...]:
    """Return a stable boundary grid plus reproducible exploratory cases."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    if isinstance(random_cases, bool) or not isinstance(random_cases, int):
        raise TypeError("random_cases must be an integer")
    if random_cases < 0:
        raise ValueError("random_cases must not be negative")

    cases: list[QuoteRequest] = []
    for subtotal in (0, 1, 499, 500, 4_999, 5_000, 5_001, 10_000):
        for items in (1, 2, 5):
            for member in (False, True):
                for country in ("NP", "IN"):
                    for coupon in (None, "SAVE10", "FLAT500"):
                        cases.append(
                            QuoteRequest(subtotal, items, member, country, coupon)
                        )

    generator = random.Random(seed)
    coupons = (None, "SAVE10", "FLAT500")
    countries = tuple(sorted(ALLOWED_COUNTRIES))
    for _ in range(random_cases):
        cases.append(
            QuoteRequest(
                subtotal_cents=generator.randrange(0, 20_001),
                item_count=generator.randrange(1, 9),
                is_member=bool(generator.getrandbits(1)),
                country=generator.choice(countries),
                coupon=generator.choice(coupons),
            )
        )

    # Dict insertion order removes duplicates without sorting dataclass instances.
    return tuple(dict.fromkeys(cases))


def shrink_mismatch(
    mismatch: Mismatch,
    reference: QuoteFunction,
    candidate: QuoteFunction,
) -> QuoteRequest:
    """Greedily simplify one request while preserving the disagreement."""
    current = mismatch.request

    def still_fails(proposal: QuoteRequest) -> bool:
        return capture_outcome(reference, proposal) != capture_outcome(
            candidate, proposal
        )

    proposals = (
        QuoteRequest(current.subtotal_cents, 1, current.is_member, current.country, current.coupon),
        QuoteRequest(current.subtotal_cents, 1, current.is_member, "NP", current.coupon),
        QuoteRequest(current.subtotal_cents, 1, False, "NP", current.coupon),
        QuoteRequest(current.subtotal_cents, 1, False, "NP", "SAVE10"),
        QuoteRequest(5_000, 1, False, "NP", "SAVE10"),
    )
    for proposal in proposals:
        if still_fails(proposal):
            current = proposal
    return current


def _canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _request_data(request: QuoteRequest) -> dict[str, object]:
    return {
        "subtotal_cents": request.subtotal_cents,
        "item_count": request.item_count,
        "is_member": request.is_member,
        "country": request.country,
        "coupon": request.coupon,
    }


def _quote_data(quote: Quote) -> dict[str, int]:
    return {
        "discount_cents": quote.discount_cents,
        "shipping_cents": quote.shipping_cents,
        "total_cents": quote.total_cents,
    }


def stable_case_id(request: QuoteRequest, expected: Quote) -> str:
    """Identify behavior, independent of description and discovery metadata."""
    behavior = {
        "specification_version": SPECIFICATION_VERSION,
        "request": _request_data(request),
        "expected": _quote_data(expected),
    }
    digest = hashlib.sha256(_canonical_json(behavior).encode("ascii")).hexdigest()
    return f"quote-{digest[:16]}"


@dataclass(frozen=True, slots=True)
class RegressionCase:
    case_id: str
    request: QuoteRequest
    expected: Quote
    source: str
    reason: str

    @classmethod
    def create(
        cls,
        request: QuoteRequest,
        expected: Quote,
        *,
        source: str,
        reason: str,
    ) -> RegressionCase:
        for field_name, value in (("source", source), ("reason", reason)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must not be empty")
        return cls(
            case_id=stable_case_id(request, expected),
            request=request,
            expected=expected,
            source=source.strip(),
            reason=reason.strip(),
        )

    def __post_init__(self) -> None:
        if self.case_id != stable_case_id(self.request, self.expected):
            raise ValueError("case_id does not match the case behavior")
        if not isinstance(self.source, str) or not isinstance(self.reason, str):
            raise TypeError("case provenance must be strings")
        if not self.source.strip() or not self.reason.strip():
            raise ValueError("case provenance must not be empty")


def validate_corpus(cases: Iterable[RegressionCase]) -> tuple[RegressionCase, ...]:
    """Return a stable corpus after rejecting empty or duplicate evidence."""
    corpus = tuple(cases)
    if not corpus:
        raise ValueError("regression corpus must not be empty")
    seen: set[str] = set()
    for case in corpus:
        if case.case_id in seen:
            raise ValueError(f"duplicate regression case: {case.case_id}")
        seen.add(case.case_id)
    return corpus


def corpus_to_jsonl(cases: Iterable[RegressionCase]) -> str:
    """Serialize a reviewed corpus with one canonical record per line."""
    records: list[str] = []
    for case in validate_corpus(cases):
        records.append(
            _canonical_json(
                {
                    "case_id": case.case_id,
                    "expected": _quote_data(case.expected),
                    "reason": case.reason,
                    "request": _request_data(case.request),
                    "source": case.source,
                    "specification_version": SPECIFICATION_VERSION,
                }
            )
        )
    return "\n".join(records) + "\n"


_RECORD_KEYS = {
    "case_id",
    "expected",
    "reason",
    "request",
    "source",
    "specification_version",
}
_REQUEST_KEYS = {"subtotal_cents", "item_count", "is_member", "country", "coupon"}
_QUOTE_KEYS = {"discount_cents", "shipping_cents", "total_cents"}


def _exact_mapping(value: object, keys: set[str], label: str) -> Mapping[str, object]:
    if not isinstance(value, dict) or set(value) != keys:
        raise ValueError(f"{label} must contain exactly: {', '.join(sorted(keys))}")
    return value


def corpus_from_jsonl(text: str, *, max_cases: int = 10_000) -> tuple[RegressionCase, ...]:
    """Parse an exact, bounded schema rather than trusting repository data."""
    if not isinstance(text, str):
        raise TypeError("corpus text must be a string")
    if max_cases <= 0:
        raise ValueError("max_cases must be positive")
    cases: list[RegressionCase] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        if len(cases) >= max_cases:
            raise ValueError("regression corpus exceeds the case limit")
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid JSON on line {line_number}") from error
        record = _exact_mapping(raw, _RECORD_KEYS, "record")
        if (
            isinstance(record["specification_version"], bool)
            or not isinstance(record["specification_version"], int)
            or record["specification_version"] != SPECIFICATION_VERSION
        ):
            raise ValueError("unsupported specification version")
        request_data = _exact_mapping(record["request"], _REQUEST_KEYS, "request")
        quote_data = _exact_mapping(record["expected"], _QUOTE_KEYS, "expected")
        request = QuoteRequest(
            subtotal_cents=request_data["subtotal_cents"],  # type: ignore[arg-type]
            item_count=request_data["item_count"],  # type: ignore[arg-type]
            is_member=request_data["is_member"],  # type: ignore[arg-type]
            country=request_data["country"],  # type: ignore[arg-type]
            coupon=request_data["coupon"],  # type: ignore[arg-type]
        )
        expected = Quote(
            discount_cents=quote_data["discount_cents"],  # type: ignore[arg-type]
            shipping_cents=quote_data["shipping_cents"],  # type: ignore[arg-type]
            total_cents=quote_data["total_cents"],  # type: ignore[arg-type]
        )
        case = RegressionCase(
            case_id=record["case_id"],  # type: ignore[arg-type]
            request=request,
            expected=expected,
            source=record["source"],  # type: ignore[arg-type]
            reason=record["reason"],  # type: ignore[arg-type]
        )
        cases.append(case)
    return validate_corpus(cases)


def run_regression_corpus(
    cases: Iterable[RegressionCase], function: QuoteFunction
) -> tuple[str, ...]:
    """Return stable failure descriptions for every adjudicated case."""
    failures: list[str] = []
    for case in validate_corpus(cases):
        actual = function(case.request)
        if actual != case.expected:
            failures.append(
                f"{case.case_id}: expected {case.expected!r}, got {actual!r}"
            )
    return tuple(failures)


@dataclass(slots=True)
class TestEnvironment:
    """All ambient inputs a filesystem-producing test is allowed to use."""

    root: Path
    now: Callable[[], datetime]
    random: random.Random
    variables: Mapping[str, str]


@contextmanager
def hermetic_environment(seed: int = 63) -> Iterator[TestEnvironment]:
    """Provide fresh time, random, configuration, and filesystem state."""
    fixed_now = datetime(2026, 12, 16, 9, 0, tzinfo=timezone.utc)
    with tempfile.TemporaryDirectory(prefix="python-course-day-063-") as directory:
        yield TestEnvironment(
            root=Path(directory),
            now=lambda: fixed_now,
            random=random.Random(seed),
            variables=MappingProxyType({"APP_MODE": "test", "CURRENCY": "NPR"}),
        )


def write_quote_audit(
    environment: TestEnvironment,
    request: QuoteRequest,
    quote: Quote,
) -> Path:
    """Write deterministic audit output only beneath the injected temporary root."""
    if environment.variables.get("APP_MODE") != "test":
        raise RuntimeError("audit example may run only in test mode")
    event_id = f"evt-{environment.random.getrandbits(64):016x}"
    record = {
        "currency": environment.variables["CURRENCY"],
        "event_id": event_id,
        "generated_at": environment.now().isoformat(),
        "quote": _quote_data(quote),
        "request": _request_data(request),
    }
    output = environment.root / f"{event_id}.json"
    output.write_text(_canonical_json(record) + "\n", encoding="utf-8")
    return output


def run_self_checks() -> tuple[DifferentialReport, RegressionCase, str]:
    """Prove discovery, shrinking, corpus replay, and sandbox reproducibility."""
    requests = boundary_requests()
    buggy_report = compare_implementations(
        requests, reference_quote, legacy_buggy_quote
    )
    assert buggy_report.compared == len(requests)
    assert buggy_report.mismatches

    minimized = shrink_mismatch(
        buggy_report.mismatches[0], reference_quote, legacy_buggy_quote
    )
    assert minimized == QuoteRequest(5_000, 1, False, "NP", "SAVE10")
    expected = reference_quote(minimized)
    regression = RegressionCase.create(
        minimized,
        expected,
        source="differential seed=63; legacy versus specification model",
        reason="free shipping uses pre-discount subtotal at the 5,000-cent boundary",
    )

    serialized = corpus_to_jsonl((regression,))
    restored = corpus_from_jsonl(serialized)
    assert restored == (regression,)
    assert not run_regression_corpus(restored, candidate_quote)
    assert run_regression_corpus(restored, legacy_buggy_quote)

    fixed_report = compare_implementations(requests, reference_quote, candidate_quote)
    assert fixed_report.agreed

    first_text: str
    first_path: Path
    with hermetic_environment(seed=101) as environment:
        first_path = write_quote_audit(environment, minimized, expected)
        first_text = first_path.read_text(encoding="utf-8")
        assert first_path.parent == environment.root
    assert not first_path.exists()  # Temporary state is removed after the test.

    with hermetic_environment(seed=101) as environment:
        second_path = write_quote_audit(environment, minimized, expected)
        assert second_path.read_text(encoding="utf-8") == first_text

    return buggy_report, regression, first_text


def demo() -> None:
    buggy_report, regression, audit_text = run_self_checks()
    print(
        f"Compared {buggy_report.compared} cases; "
        f"found {len(buggy_report.mismatches)} historical mismatches."
    )
    print(f"Minimized regression: {regression.case_id}")
    print(f"Expected quote: {asdict(regression.expected)}")
    print(f"Hermetic audit: {audit_text.strip()}")


# Practice exercises
# ------------------
# 1. Compare invalid raw inputs too. Introduce a RawRequest boundary parser and
#    normalize failures into categories such as missing, wrong_type, and out_of_range.
# 2. Replace the greedy shrinker with a deterministic delta-debugging loop. Minimize
#    integers toward documented boundaries and simplify independent fields first.
# 3. Add corpus support for expected errors. Keep result and error records as an
#    explicit tagged union, and reject records containing fields from both variants.
# 4. Add a third implementation and report a vote only when exactly two independent
#    outcomes agree. Preserve all outcomes; majority agreement is still not truth.
# 5. Guard tests against accidental network access by replacing socket creation in
#    the test process with a failing fake, then explicitly allow a local fake server.
# 6. Run each differential side in an isolated child process with wall-clock and
#    output limits. Classify timeout, crash, protocol error, and ordinary exception.

# Solutions / clear guidance
# --------------------------
# 1. Do not construct QuoteRequest until each raw field has been validated. Compare
#    stable error codes, not prose messages, tracebacks, or library-specific classes.
# 2. Define a stable sequence of simplifications. Restart after every successful
#    reduction and stop at a fixed point. Cache outcomes so repeated proposals are
#    cheap, and preserve the original failure signature rather than any mismatch.
# 3. Use {"kind": "value", "quote": ...} and {"kind": "error", "code": ...}.
#    Validate exact keys for each kind, retain the specification version, and give
#    the complete expected behavior the same content-derived identity treatment.
# 4. Store implementation name, version, environment fingerprint, outcome, and
#    duration. Escalate three-way disagreement and any suspected shared lineage for
#    specification review instead of automatically updating the corpus.
# 5. Patch the narrow connection seam your application owns. A global socket patch
#    can surprise unrelated code; use a context manager, restore state in finally,
#    bind only loopback, select an ephemeral port, and close the server reliably.
# 6. Use spawn-style processes, a small versioned result protocol, monotonic
#    deadlines, bounded pipes, and deterministic cleanup. Terminate and reap timed-
#    out workers; never deserialize untrusted pickle data from the child.

# Expert challenge / mini-project
# --------------------------------
# Build a production-oriented compatibility laboratory for two versions of a data
# transformation service:
#
# * Define the exact shared input domain, normalization rules, acceptable numeric
#   tolerances, ordering semantics, and stable error taxonomy before comparison.
# * Combine specification examples, production-shaped sanitized cases, boundary
#   partitions, deterministic generators, and metamorphic transformations. Track
#   source, consent, privacy classification, retention, and schema version.
# * Execute versions in isolated workers with fixed locale, timezone, clock, random
#   seed, configuration, dependencies, CPU and memory budgets, filesystem roots,
#   disabled external networking, bounded output, and hard deadlines.
# * Minimize mismatches without changing their category. Save the original and the
#   minimized input, implementation fingerprints, seed, environment fingerprint,
#   normalized outcomes, logs, and tool version as a replay bundle.
# * Require human or specification-based adjudication before adding a regression.
#   Sign or checksum reviewed corpora, reject duplicate behavior IDs, and make
#   expected-output changes visible in code review.
# * Run a small trusted corpus on every commit, impacted partitions on pull requests,
#   and broader exploration on a schedule. Quarantine nondeterminism as a defect;
#   do not retry until disagreement disappears.
# * Test the laboratory with shared bugs, ambiguous requirements, NaN and infinity,
#   Unicode normalization, huge inputs, worker hangs, crashes, output floods,
#   malformed result protocols, expired corpora, and cleanup interrupted midway.
#
# A strong solution never confuses agreement with correctness. It makes independence,
# comparison scope, normalization, environment, provenance, and adjudication
# explicit, while turning every confirmed failure into small reproducible evidence.


if __name__ == "__main__":
    demo()
