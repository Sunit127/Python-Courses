"""Day 62: Mutation testing, coverage quality, and test-suite architecture.

Line coverage answers whether a line ran. It does not prove that a test checked
the line's effect. Mutation testing makes small, systematic defects and asks
whether the suite detects them. A surviving mutant exposes either a missing
assertion, an untested boundary, or occasionally an equivalent transformation.

This lesson builds a deliberately small mutation engine with ``ast``, measures
line coverage with ``sys.settrace``, compares a high-coverage smoke suite with a
behavior-focused suite, and models a layered test-selection policy. Production
projects should use maintained coverage and mutation tools in isolated workers;
the standard-library implementation here makes the mechanics visible.

This standard-library lesson targets Python 3.10+.

Learning goals
--------------
1. Distinguish statement coverage from evidence about observable behavior.
2. Run a passing baseline before generating or scoring mutants.
3. Interpret killed, survived, invalid, timed-out, and equivalent mutants.
4. Design tests around boundaries, invariants, failures, and public contracts.
5. Keep unit, integration, contract, and end-to-end responsibilities explicit.
6. Select fast and impacted tests deterministically without skipping full runs.
7. Use mutation results as diagnostic evidence rather than a vanity score.

Teaching notes
--------------
- Coverage is useful for finding code that never ran, but 100% line coverage can
  coexist with assertions that prove almost nothing. Branch and condition coverage
  add detail, yet they still cannot judge whether expected outcomes were checked.
- A mutation tool changes one behavior at a time: ``>=`` to ``>``, ``+`` to ``-``,
  or ``and`` to ``or``. A test kills the mutant when the changed program fails.
- Always prove that the unmodified baseline passes. Otherwise ordinary failures
  can be misreported as successful mutation kills.
- Exclude invalid mutants from the score. Review survivors: some reveal test gaps,
  while equivalent mutants have no observable semantic difference and cannot be
  killed by a legitimate test.
- Real mutation runners need subprocess isolation and per-mutant deadlines. A
  mutation can loop forever, consume memory, crash native code, or leak global
  state. This teaching engine mutates only a fixed, trusted source string.
- Prefer assertions on public results and documented effects. Tests coupled to
  private statements may kill mutants while making safe refactoring expensive.
- Unit tests give fast, local feedback. Integration tests verify adapters and real
  boundaries. Contract tests protect independently deployed collaborators. A few
  end-to-end tests verify critical journeys; they should not carry every edge case.
- Tagging tests by owned capability enables deterministic impacted-test selection,
  but dependency analysis can be wrong. Protected branches still need a complete
  suite, and risky changes should be able to request a full run explicitly.
- Mutation score is ``killed / (killed + survived)``. Track it with survivor age,
  changed-code scope, runtime, and flaky-test rate. Do not game it with brittle tests.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
import ast
import sys
from textwrap import dedent
from types import CodeType


TARGET_FILENAME = "<shipping_target>"

SHIPPING_SOURCE = dedent(
    """
    def shipping_cents(subtotal_cents, item_count, is_member):
        if isinstance(subtotal_cents, bool) or not isinstance(subtotal_cents, int):
            raise TypeError("subtotal_cents must be an integer")
        if isinstance(item_count, bool) or not isinstance(item_count, int):
            raise TypeError("item_count must be an integer")
        if subtotal_cents < 0 or item_count <= 0:
            raise ValueError("subtotal and item_count must be positive")
        if subtotal_cents >= 5_000:
            return 0
        base = 700 + 120 * (item_count - 1)
        if is_member:
            base = max(0, base - 200)
        return base
    """
).lstrip()


class TestLayer(Enum):
    """The architectural responsibility of a test."""

    UNIT = "unit"
    INTEGRATION = "integration"
    CONTRACT = "contract"
    END_TO_END = "end-to-end"


TestFunction = Callable[[Mapping[str, object]], None]


@dataclass(frozen=True, slots=True)
class TestCase:
    """One deterministic test and the capabilities it protects."""

    name: str
    layer: TestLayer
    capabilities: frozenset[str]
    run: TestFunction

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("test name must not be empty")
        if not self.capabilities:
            raise ValueError("a test must name at least one capability")
        for capability in self.capabilities:
            if not capability or capability != capability.strip():
                raise ValueError("capabilities must be normalized non-empty strings")


@dataclass(frozen=True, slots=True)
class TestFailure:
    test_name: str
    detail: str


@dataclass(frozen=True, slots=True)
class TestRun:
    selected: int
    failures: tuple[TestFailure, ...]

    @property
    def passed(self) -> bool:
        return not self.failures


def validate_test_inventory(tests: Iterable[TestCase]) -> tuple[TestCase, ...]:
    """Return a stable suite after rejecting duplicate test names."""
    collected = tuple(tests)
    if not collected:
        raise ValueError("test inventory must not be empty")
    counts = Counter(test.name for test in collected)
    duplicates = sorted(name for name, count in counts.items() if count > 1)
    if duplicates:
        raise ValueError(f"duplicate test names: {', '.join(duplicates)}")
    return collected


def select_tests(
    tests: Iterable[TestCase],
    changed_capabilities: Iterable[str] = (),
    *,
    full: bool = False,
) -> tuple[TestCase, ...]:
    """Select every unit test plus impacted slower tests, or the complete suite."""
    inventory = validate_test_inventory(tests)
    changed = frozenset(changed_capabilities)
    if any(not item or item != item.strip() for item in changed):
        raise ValueError("changed capabilities must be normalized")
    if full:
        return inventory
    return tuple(
        test
        for test in inventory
        if test.layer is TestLayer.UNIT or test.capabilities & changed
    )


def layer_counts(tests: Iterable[TestCase]) -> Mapping[TestLayer, int]:
    """Summarize a suite without exposing mutable counters."""
    counts = Counter(test.layer for test in validate_test_inventory(tests))
    return {layer: counts.get(layer, 0) for layer in TestLayer}


def compile_target(source: str) -> CodeType:
    """Compile trusted teaching source with a stable synthetic filename."""
    if not isinstance(source, str) or not source.strip():
        raise ValueError("source must not be empty")
    tree = ast.parse(source, filename=TARGET_FILENAME)
    return compile(tree, TARGET_FILENAME, "exec")


def target_namespace(code: CodeType) -> dict[str, object]:
    """Execute a previously compiled trusted target in a fresh namespace."""
    namespace: dict[str, object] = {"__builtins__": __builtins__}
    exec(code, namespace)
    return namespace


def run_suite(tests: Iterable[TestCase], namespace: Mapping[str, object]) -> TestRun:
    """Run every selected test, recording bounded and deterministic failures."""
    inventory = validate_test_inventory(tests)
    failures: list[TestFailure] = []
    for test in inventory:
        try:
            test.run(namespace)
        except Exception as error:  # A test failure may be any ordinary exception.
            detail = f"{type(error).__name__}: {error}"
            failures.append(TestFailure(test.name, detail[:240]))
    return TestRun(selected=len(inventory), failures=tuple(failures))


@dataclass(frozen=True, slots=True)
class CoverageReport:
    executable_lines: frozenset[int]
    hit_lines: frozenset[int]

    @property
    def missed_lines(self) -> frozenset[int]:
        return self.executable_lines - self.hit_lines

    @property
    def percent(self) -> float:
        if not self.executable_lines:
            return 100.0
        return 100.0 * len(self.executable_lines & self.hit_lines) / len(
            self.executable_lines
        )


def _function_statement_lines(source: str, function_name: str) -> frozenset[int]:
    tree = ast.parse(source, filename=TARGET_FILENAME)
    function = next(
        (
            node
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == function_name
        ),
        None,
    )
    if function is None:
        raise ValueError(f"function {function_name!r} was not found")
    return frozenset(
        node.lineno
        for node in ast.walk(function)
        if isinstance(node, ast.stmt)
        and not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    )


def measure_line_coverage(source: str, tests: Iterable[TestCase]) -> CoverageReport:
    """Measure statement lines reached by a passing suite for the target function."""
    inventory = validate_test_inventory(tests)
    executable = _function_statement_lines(source, "shipping_cents")
    hits: set[int] = set()

    def trace(frame: object, event: str, argument: object) -> object:
        del argument
        code = getattr(frame, "f_code", None)
        if event == "line" and code is not None and code.co_filename == TARGET_FILENAME:
            hits.add(getattr(frame, "f_lineno"))
        return trace

    previous_trace = sys.gettrace()
    sys.settrace(trace)
    try:
        result = run_suite(inventory, target_namespace(compile_target(source)))
    finally:
        sys.settrace(previous_trace)
    if not result.passed:
        raise AssertionError("coverage requires a passing baseline suite")
    return CoverageReport(executable, frozenset(hits) & executable)


_BINOP_REPLACEMENTS: Mapping[type[ast.operator], type[ast.operator]] = {
    ast.Add: ast.Sub,
    ast.Sub: ast.Add,
    ast.Mult: ast.FloorDiv,
}
_BOOLOP_REPLACEMENTS: Mapping[type[ast.boolop], type[ast.boolop]] = {
    ast.And: ast.Or,
    ast.Or: ast.And,
}
_COMPARE_REPLACEMENTS: Mapping[type[ast.cmpop], type[ast.cmpop]] = {
    ast.Lt: ast.LtE,
    ast.LtE: ast.Lt,
    ast.Gt: ast.GtE,
    ast.GtE: ast.Gt,
    ast.Eq: ast.NotEq,
    ast.NotEq: ast.Eq,
}
_SYMBOLS: Mapping[type[ast.AST], str] = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.FloorDiv: "//",
    ast.And: "and",
    ast.Or: "or",
    ast.Lt: "<",
    ast.LtE: "<=",
    ast.Gt: ">",
    ast.GtE: ">=",
    ast.Eq: "==",
    ast.NotEq: "!=",
}


@dataclass(frozen=True, slots=True)
class MutationSite:
    ordinal: int
    line: int
    description: str


class _MutationCollector(ast.NodeVisitor):
    def __init__(self) -> None:
        self.sites: list[MutationSite] = []

    def _add(self, node: ast.AST, before: ast.AST, after_type: type[ast.AST]) -> None:
        self.sites.append(
            MutationSite(
                ordinal=len(self.sites),
                line=node.lineno,
                description=f"replace {_SYMBOLS[type(before)]} with {_SYMBOLS[after_type]}",
            )
        )

    def visit_BinOp(self, node: ast.BinOp) -> None:
        replacement = _BINOP_REPLACEMENTS.get(type(node.op))
        if replacement is not None:
            self._add(node, node.op, replacement)
        self.generic_visit(node)

    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        replacement = _BOOLOP_REPLACEMENTS.get(type(node.op))
        if replacement is not None:
            self._add(node, node.op, replacement)
        self.generic_visit(node)

    def visit_Compare(self, node: ast.Compare) -> None:
        for operator in node.ops:
            replacement = _COMPARE_REPLACEMENTS.get(type(operator))
            if replacement is not None:
                self._add(node, operator, replacement)
        self.generic_visit(node)


class _SingleMutator(ast.NodeTransformer):
    def __init__(self, target_ordinal: int) -> None:
        self.target_ordinal = target_ordinal
        self.current_ordinal = 0
        self.changed = False

    def _replace(self, operator: ast.AST, replacements: Mapping[type, type]) -> ast.AST:
        replacement = replacements.get(type(operator))
        if replacement is None:
            return operator
        ordinal = self.current_ordinal
        self.current_ordinal += 1
        if ordinal == self.target_ordinal:
            self.changed = True
            return replacement()
        return operator

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        node.op = self._replace(node.op, _BINOP_REPLACEMENTS)  # type: ignore[assignment]
        return self.generic_visit(node)

    def visit_BoolOp(self, node: ast.BoolOp) -> ast.AST:
        node.op = self._replace(node.op, _BOOLOP_REPLACEMENTS)  # type: ignore[assignment]
        return self.generic_visit(node)

    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        node.ops = [
            self._replace(operator, _COMPARE_REPLACEMENTS)  # type: ignore[arg-type]
            for operator in node.ops
        ]  # type: ignore[list-item]
        return self.generic_visit(node)


def mutation_sites(source: str) -> tuple[MutationSite, ...]:
    """Return all supported one-change mutation sites in traversal order."""
    tree = ast.parse(source, filename=TARGET_FILENAME)
    collector = _MutationCollector()
    collector.visit(tree)
    return tuple(collector.sites)


def compile_mutant(source: str, site: MutationSite) -> CodeType:
    """Compile exactly one mutation from trusted source."""
    tree = ast.parse(source, filename=TARGET_FILENAME)
    mutator = _SingleMutator(site.ordinal)
    tree = mutator.visit(tree)
    if not mutator.changed:
        raise ValueError(f"mutation site {site.ordinal} no longer exists")
    ast.fix_missing_locations(tree)
    return compile(tree, TARGET_FILENAME, "exec")


class MutationStatus(Enum):
    KILLED = "killed"
    SURVIVED = "survived"
    INVALID = "invalid"


@dataclass(frozen=True, slots=True)
class MutationResult:
    site: MutationSite
    status: MutationStatus
    killed_by: str | None = None
    detail: str = ""


@dataclass(frozen=True, slots=True)
class MutationReport:
    baseline_tests: int
    results: tuple[MutationResult, ...]

    @property
    def killed(self) -> tuple[MutationResult, ...]:
        return tuple(item for item in self.results if item.status is MutationStatus.KILLED)

    @property
    def survivors(self) -> tuple[MutationResult, ...]:
        return tuple(
            item for item in self.results if item.status is MutationStatus.SURVIVED
        )

    @property
    def invalid(self) -> tuple[MutationResult, ...]:
        return tuple(item for item in self.results if item.status is MutationStatus.INVALID)

    @property
    def score(self) -> float:
        scorable = len(self.killed) + len(self.survivors)
        return 100.0 if scorable == 0 else 100.0 * len(self.killed) / scorable


def assess_mutations(source: str, tests: Iterable[TestCase]) -> MutationReport:
    """Require a green baseline, then run the suite against every single mutant."""
    inventory = validate_test_inventory(tests)
    baseline = run_suite(inventory, target_namespace(compile_target(source)))
    if not baseline.passed:
        names = ", ".join(failure.test_name for failure in baseline.failures)
        raise AssertionError(f"baseline suite failed: {names}")

    results: list[MutationResult] = []
    for site in mutation_sites(source):
        try:
            code = compile_mutant(source, site)
            run = run_suite(inventory, target_namespace(code))
        except (SyntaxError, ValueError) as error:
            results.append(
                MutationResult(site, MutationStatus.INVALID, detail=str(error)[:240])
            )
            continue
        if run.passed:
            results.append(MutationResult(site, MutationStatus.SURVIVED))
        else:
            first = run.failures[0]
            results.append(
                MutationResult(
                    site,
                    MutationStatus.KILLED,
                    killed_by=first.test_name,
                    detail=first.detail,
                )
            )
    return MutationReport(baseline_tests=len(inventory), results=tuple(results))


def _shipping(namespace: Mapping[str, object]) -> Callable[[int, int, bool], int]:
    candidate = namespace.get("shipping_cents")
    if not callable(candidate):
        raise AssertionError("shipping_cents is missing")
    return candidate  # type: ignore[return-value]


def _expect_error(
    error_type: type[Exception],
    function: Callable[..., object],
    *arguments: object,
) -> None:
    try:
        function(*arguments)
    except error_type:
        return
    except Exception as error:
        raise AssertionError(
            f"expected {error_type.__name__}, got {type(error).__name__}"
        ) from error
    raise AssertionError(f"expected {error_type.__name__}")


def smoke_reaches_every_line(namespace: Mapping[str, object]) -> None:
    """Reach every line while intentionally asserting no business result."""
    shipping = _shipping(namespace)
    shipping(1, 1, False)
    shipping(5_000, 10, False)
    shipping(1_000, 3, True)
    invalid_arguments = (
        (True, 1, False),
        (1_000, True, False),
        (-1, 1, False),
        (1, 0, False),
    )
    for arguments in invalid_arguments:
        try:
            shipping(*arguments)
        except Exception:
            pass


def exact_regular_prices(namespace: Mapping[str, object]) -> None:
    shipping = _shipping(namespace)
    assert shipping(1_000, 1, False) == 700
    assert shipping(1_000, 3, False) == 940
    assert shipping(1_000, 3, True) == 740


def free_shipping_boundary(namespace: Mapping[str, object]) -> None:
    shipping = _shipping(namespace)
    assert shipping(4_999, 1, False) == 700
    assert shipping(5_000, 99, True) == 0


def zero_subtotal_is_valid(namespace: Mapping[str, object]) -> None:
    assert _shipping(namespace)(0, 1, False) == 700


def invalid_domains_are_rejected(namespace: Mapping[str, object]) -> None:
    shipping = _shipping(namespace)
    _expect_error(ValueError, shipping, -1, 1, False)
    _expect_error(ValueError, shipping, 1_000, 0, False)
    _expect_error(TypeError, shipping, True, 1, False)
    _expect_error(TypeError, shipping, 1_000, True, False)


SMOKE_TESTS = (
    TestCase(
        "smoke reaches every line",
        TestLayer.UNIT,
        frozenset({"shipping"}),
        smoke_reaches_every_line,
    ),
)

STRONG_TESTS = (
    TestCase(
        "regular prices are exact",
        TestLayer.UNIT,
        frozenset({"shipping"}),
        exact_regular_prices,
    ),
    TestCase(
        "free shipping starts at its boundary",
        TestLayer.UNIT,
        frozenset({"shipping", "promotions"}),
        free_shipping_boundary,
    ),
    TestCase(
        "zero subtotal remains valid",
        TestLayer.UNIT,
        frozenset({"shipping", "validation"}),
        zero_subtotal_is_valid,
    ),
    TestCase(
        "invalid domains are rejected",
        TestLayer.UNIT,
        frozenset({"shipping", "validation"}),
        invalid_domains_are_rejected,
    ),
)


def run_self_checks() -> tuple[CoverageReport, MutationReport, MutationReport]:
    """Prove the coverage contrast, mutation engine, and selection policy."""
    smoke_coverage = measure_line_coverage(SHIPPING_SOURCE, SMOKE_TESTS)
    smoke_mutations = assess_mutations(SHIPPING_SOURCE, SMOKE_TESTS)
    strong_mutations = assess_mutations(SHIPPING_SOURCE, STRONG_TESTS)

    assert smoke_coverage.percent == 100.0
    assert smoke_mutations.survivors
    assert smoke_mutations.score < strong_mutations.score
    assert strong_mutations.score == 100.0
    assert not strong_mutations.survivors
    assert not strong_mutations.invalid

    architecture_inventory = (
        STRONG_TESTS[0],
        TestCase(
            "shipping repository adapter",
            TestLayer.INTEGRATION,
            frozenset({"shipping", "database"}),
            exact_regular_prices,
        ),
        TestCase(
            "carrier request contract",
            TestLayer.CONTRACT,
            frozenset({"carrier-api"}),
            exact_regular_prices,
        ),
        TestCase(
            "checkout delivery journey",
            TestLayer.END_TO_END,
            frozenset({"checkout", "shipping"}),
            exact_regular_prices,
        ),
    )
    impacted = select_tests(architecture_inventory, {"shipping"})
    assert tuple(test.name for test in impacted) == (
        "regular prices are exact",
        "shipping repository adapter",
        "checkout delivery journey",
    )
    assert select_tests(architecture_inventory, full=True) == architecture_inventory
    counts = layer_counts(architecture_inventory)
    assert all(counts[layer] == 1 for layer in TestLayer)

    try:
        validate_test_inventory((STRONG_TESTS[0], STRONG_TESTS[0]))
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate test names must be rejected")

    return smoke_coverage, smoke_mutations, strong_mutations


def demo() -> None:
    coverage, smoke, strong = run_self_checks()
    print(f"Smoke suite line coverage: {coverage.percent:.0f}%")
    print(
        f"Smoke suite mutation score: {smoke.score:.0f}% "
        f"({len(smoke.survivors)} survivors)"
    )
    for survivor in smoke.survivors:
        print(f"  SURVIVED line {survivor.site.line}: {survivor.site.description}")
    print(
        f"Strong suite mutation score: {strong.score:.0f}% "
        f"({len(strong.killed)} killed)"
    )


# Practice exercises
# ------------------
# 1. Add a mutation that flips True and False constants. Avoid mutating constants
#    used only as test data, and keep mutation-site ordering deterministic.
# 2. Add a MutationStatus.TIMED_OUT result. Move each mutant into a child process,
#    apply a deadline, terminate and reap the child, and bound captured output.
# 3. Build a kill matrix mapping every test to the mutants it kills. Use a greedy
#    set-cover approximation to propose a small diagnostic suite, then explain why
#    that suite must not replace the complete regression suite.
# 4. Add branch coverage for shipping_cents. Record each conditional's true and
#    false outcomes, then show that full branch coverage still does not guarantee
#    a high mutation score when assertions are missing.
# 5. Add historical survivor records with mutation ID, first-seen revision, owner,
#    disposition, and expiry. Fail a quality gate only for new unexplained survivors.

# Solutions / clear guidance
# --------------------------
# 1. Collect ast.Constant nodes whose value is exactly a bool, then replace with
#    ast.Constant(not value). Scope collection to production functions selected by
#    name or changed line; do not mutate the tests being used as the oracle.
# 2. A process boundary is required because a thread cannot safely stop arbitrary
#    Python code. Send only a small result through a pipe, use monotonic deadlines,
#    and classify timeout separately from an assertion kill or worker crash.
# 3. Run each test alone against each mutant and store a Boolean matrix. Repeatedly
#    select the test that kills the most remaining mutants, with stable tie-breaking.
#    The result diagnoses redundancy but may omit contracts and behaviors that the
#    current mutation operators never modeled.
# 4. Assign stable IDs to each ast.If condition and inject a trusted probe call for
#    both outcomes. Branch coverage observes control flow; the smoke test can still
#    visit both outcomes without checking a return value or documented exception.
# 5. Derive a stable ID from file, symbol, operator, and a normalized syntax context.
#    Require an owner and reason for accepted survivors, expire suppressions, and
#    review score changes alongside runtime and flaky-test evidence.

# Expert challenge / mini-project
# --------------------------------
# Build a production-oriented mutation quality gate for a small Python package:
#
# * Parse the changed-code diff and generate bounded mutants only for supported,
#   owned modules. Refuse generated files, migrations, vendored code, and tests.
# * Run a clean baseline first. Discover tests without importing untrusted plugins,
#   shard mutants deterministically, and isolate every worker in a subprocess with
#   CPU, wall-clock, memory, file, process, and output limits where supported.
# * Record killed, survived, invalid, timed-out, crashed, and suspected-equivalent
#   outcomes. Preserve the exact revision, Python version, dependencies, command,
#   test selection, operator version, duration, and first killing test.
# * Combine static import information, coverage context, and capability ownership to
#   choose likely tests, but periodically run the complete suite to measure misses.
# * Cache results only when source, tests, dependencies, tool version, and execution
#   policy fingerprints match. Treat flaky baselines and nondeterministic kills as
#   separate defects rather than retrying until a desired score appears.
# * Publish a review report focused on new survivors and changed critical code.
#   Support time-bounded, owned suppressions for reviewed equivalent mutants.
# * Test the gate itself with syntax errors, import failures, no tests, duplicate
#   test IDs, hangs, crashes, output floods, flaky tests, stale caches, cancellation,
#   and a worker killed while reporting its result.
#
# A strong solution improves confidence without forcing brittle implementation-
# detail assertions. It makes every exclusion visible, fails closed on ambiguous
# worker failures, preserves reproducible evidence, and keeps a periodic full-suite
# path so impacted-test selection never becomes an unexamined correctness boundary.


if __name__ == "__main__":
    demo()
