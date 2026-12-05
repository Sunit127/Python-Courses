"""Day 56: Advanced typing, overloads, ParamSpec, and type-safe plugin contracts.

Type hints become most valuable when they preserve relationships: the argument type
chosen by a caller determines the return type, a decorator keeps the wrapped
signature, and a plugin registry accepts implementations without erasing their
input and output contracts. This lesson builds those relationships with overloads,
ParamSpec, Concatenate, bounded TypeVars, Protocol variance, TypeGuard, TypedDict,
Literal, and assert_never.

The examples use only the standard library and run on Python 3.10+. Static type
checkers are separate development tools; the runtime checks in this file protect
untrusted configuration and dynamically discovered plugins.

Learning goals
--------------
1. Use overloads when one implementation has several precise call signatures.
2. Preserve callable parameters and return types through decorators with ParamSpec.
3. Bind a leading context argument with Concatenate without losing the rest of a
   function's signature.
4. Design structural plugin contracts with contravariant inputs and covariant
   outputs.
5. Narrow unknown runtime values with TypeGuard and validate dynamic boundaries.
6. Model tagged configuration with TypedDict, Literal, and exhaustive branches.
7. Know where static typing ends and runtime validation must begin.

Teaching notes
--------------
- An annotation is a contract for people and tools. Python does not automatically
  enforce it when a function is called.
- overload declarations describe caller-visible alternatives. Exactly one concrete
  implementation follows them and must handle every declared case.
- ParamSpec captures both positional and keyword parameters. Callable[..., R]
  preserves only the return type and permits any call, which often hides mistakes.
- Concatenate can add or remove leading parameters in a callable type. It cannot
  express arbitrary changes to parameters in the middle of a signature.
- TypeVar preserves a relationship between occurrences of a type. A bound says
  every choice must implement a base interface; constraints select from a fixed
  set of exact alternatives.
- A Protocol is structural: an implementation need not inherit from it. Keep
  protocols small and describe capabilities needed by the consumer.
- Input positions are naturally contravariant: a plugin able to consume any object
  can stand in for one that only needs strings. Output positions are covariant: a
  plugin returning a specific report can stand in for one returning object.
- runtime_checkable Protocol checks only that named attributes exist. It does not
  validate complete signatures, generic arguments, or business invariants.
- TypeGuard connects a Boolean runtime predicate to static narrowing. The predicate
  must be conservative because a false promise can make the checker trust bad data.
- Tagged unions give each mapping a Literal discriminator. assert_never asks a
  checker to report an unhandled variant when the union grows.
- Any, casts, and type ignores spend type-safety budget. Isolate them at audited
  boundaries and convert unknown data into validated domain values quickly.

Suggested static checks
-----------------------
A checker can analyze this file without executing it. For example:

    python -m mypy --strict Day_056_Advanced_Typing_Overloads_ParamSpec_and_Type_Safe_Plugins.py
    python -m pyright Day_056_Advanced_Typing_Overloads_ParamSpec_and_Type_Safe_Plugins.py

Those tools are optional and are not imported by this lesson.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from functools import wraps
import re
from typing import (
    Generic,
    Literal,
    NotRequired,
    ParamSpec,
    Protocol,
    TypeGuard,
    TypedDict,
    TypeVar,
    assert_never,
    overload,
    runtime_checkable,
    Concatenate,
)


P = ParamSpec("P")
R = TypeVar("R")
CloseableT = TypeVar("CloseableT", bound="Closeable")


@overload
def read_setting(
    source: Mapping[str, object],
    key: str,
    expected: type[int],
    default: int,
) -> int:
    ...


@overload
def read_setting(
    source: Mapping[str, object],
    key: str,
    expected: type[str],
    default: str,
) -> str:
    ...


@overload
def read_setting(
    source: Mapping[str, object],
    key: str,
    expected: type[bool],
    default: bool,
) -> bool:
    ...


def read_setting(
    source: Mapping[str, object],
    key: str,
    expected: type[object],
    default: object,
) -> object:
    """Read one optional setting while preserving its declared concrete type.

    The strict type comparison intentionally rejects bool where int is expected:
    bool is an int subclass at runtime, but accepting it as a retry count is usually
    a configuration mistake.
    """
    if not isinstance(key, str) or not key:
        raise ValueError("key must be a non-empty string")
    value = source.get(key, default)
    if type(value) is not expected:
        raise TypeError(
            f"{key!r} must be exactly {expected.__name__}, "
            f"not {type(value).__name__}"
        )
    return value


def traced(events: list[str]) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Record calls while preserving the wrapped callable's full static type."""

    def decorate(function: Callable[P, R]) -> Callable[P, R]:
        @wraps(function)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            events.append(function.__qualname__)
            return function(*args, **kwargs)

        return wrapper

    return decorate


@dataclass(frozen=True, slots=True)
class RequestContext:
    request_id: str
    actor: str

    def __post_init__(self) -> None:
        if not self.request_id.strip():
            raise ValueError("request_id must not be blank")
        if not self.actor.strip():
            raise ValueError("actor must not be blank")


def bind_context(
    function: Callable[Concatenate[RequestContext, P], R],
    context: RequestContext,
) -> Callable[P, R]:
    """Bind a leading context parameter and preserve all remaining parameters."""

    @wraps(function)
    def bound(*args: P.args, **kwargs: P.kwargs) -> R:
        return function(context, *args, **kwargs)

    return bound


class Closeable(Protocol):
    def close(self) -> None:
        ...


def close_all(resources: Iterable[CloseableT]) -> tuple[CloseableT, ...]:
    """Close resources and return the same concrete resource type."""
    closed: list[CloseableT] = []
    for resource in resources:
        resource.close()
        closed.append(resource)
    return tuple(closed)


PluginInput = TypeVar("PluginInput", contravariant=True)
PluginOutput = TypeVar("PluginOutput", covariant=True)


@runtime_checkable
class Plugin(Protocol[PluginInput, PluginOutput]):
    """A narrow structural contract for one named transformation."""

    @property
    def name(self) -> str:
        ...

    @property
    def version(self) -> int:
        ...

    def run(self, value: PluginInput) -> PluginOutput:
        ...


RegistryInput = TypeVar("RegistryInput")
RegistryOutput = TypeVar("RegistryOutput")


class PluginContractError(ValueError):
    """A dynamically loaded object violates the registry contract."""


class DuplicatePluginError(PluginContractError):
    """A normalized plugin name is already registered."""


class UnknownPluginError(LookupError):
    """A requested plugin is not registered."""


_PLUGIN_NAME = re.compile(r"[a-z][a-z0-9-]{0,39}")


def normalize_plugin_name(name: object) -> str:
    """Validate an unknown plugin name and return its canonical spelling."""
    if not isinstance(name, str):
        raise PluginContractError("plugin name must be a string")
    normalized = name.strip().lower()
    if _PLUGIN_NAME.fullmatch(normalized) is None:
        raise PluginContractError(
            "plugin name must start with a letter and contain only "
            "lowercase letters, digits, or hyphens"
        )
    return normalized


def is_text(value: object) -> TypeGuard[str]:
    """Narrow an unknown plugin result to a non-empty string."""
    return isinstance(value, str) and bool(value.strip())


class PluginRegistry(Generic[RegistryInput, RegistryOutput]):
    """Register structural plugins and validate dynamically produced outputs."""

    def __init__(
        self,
        output_guard: Callable[[object], TypeGuard[RegistryOutput]],
    ) -> None:
        self._output_guard = output_guard
        self._plugins: dict[
            str, tuple[int, Plugin[RegistryInput, RegistryOutput]]
        ] = {}

    def register(
        self,
        plugin: Plugin[RegistryInput, RegistryOutput],
    ) -> None:
        """Register a plugin after explicit runtime boundary checks."""
        if not isinstance(plugin, Plugin):
            raise PluginContractError(
                "plugin must expose name, version, and a callable run method"
            )
        name = normalize_plugin_name(plugin.name)
        version = plugin.version
        if type(version) is not int or version < 1:
            raise PluginContractError("plugin version must be a positive integer")
        if not callable(plugin.run):
            raise PluginContractError("plugin run attribute must be callable")
        if name in self._plugins:
            raise DuplicatePluginError(f"plugin {name!r} is already registered")
        self._plugins[name] = (version, plugin)

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._plugins))

    def version_of(self, name: str) -> int:
        normalized = normalize_plugin_name(name)
        try:
            version, _ = self._plugins[normalized]
        except KeyError as error:
            raise UnknownPluginError(normalized) from error
        return version

    def run(self, name: str, value: RegistryInput) -> RegistryOutput:
        normalized = normalize_plugin_name(name)
        try:
            _, plugin = self._plugins[normalized]
        except KeyError as error:
            raise UnknownPluginError(normalized) from error
        result: object = plugin.run(value)
        if not self._output_guard(result):
            raise PluginContractError(
                f"plugin {normalized!r} returned an invalid output"
            )
        return result


@dataclass(frozen=True, slots=True)
class UppercasePlugin:
    name: str = "uppercase"
    version: int = 1

    def run(self, value: str) -> str:
        return value.upper()


@dataclass(frozen=True, slots=True)
class SlugPlugin:
    name: str = "slug"
    version: int = 2

    def run(self, value: str) -> str:
        words = re.findall(r"[a-z0-9]+", value.casefold())
        return "-".join(words) or "empty"


class UppercaseJob(TypedDict):
    kind: Literal["uppercase"]
    text: str
    prefix: NotRequired[str]


class SlugJob(TypedDict):
    kind: Literal["slug"]
    text: str
    maximum_length: int


TextJob = UppercaseJob | SlugJob


def execute_job(job: TextJob) -> str:
    """Execute a statically exhaustive tagged union."""
    kind = job["kind"]
    if kind == "uppercase":
        return job.get("prefix", "") + job["text"].upper()
    if kind == "slug":
        if job["maximum_length"] < 1:
            raise ValueError("maximum_length must be positive")
        words = re.findall(r"[a-z0-9]+", job["text"].casefold())
        return "-".join(words)[: job["maximum_length"]]
    assert_never(kind)


def is_text_job(value: object) -> TypeGuard[TextJob]:
    """Validate unknown mappings before treating them as TextJob.

    Avoid bool-as-int surprises by requiring the exact int type.
    """
    if not isinstance(value, Mapping):
        return False
    kind = value.get("kind")
    text = value.get("text")
    if not isinstance(text, str):
        return False
    if kind == "uppercase":
        prefix = value.get("prefix", "")
        return isinstance(prefix, str) and set(value) <= {"kind", "text", "prefix"}
    if kind == "slug":
        maximum = value.get("maximum_length")
        return (
            type(maximum) is int
            and maximum > 0
            and set(value) == {"kind", "text", "maximum_length"}
        )
    return False


@dataclass(slots=True)
class DemoResource:
    label: str
    closed: bool = False

    def close(self) -> None:
        self.closed = True


def run_self_checks() -> None:
    """Exercise success paths, invalid boundaries, and type-related edge cases."""
    assert read_setting({"workers": 4}, "workers", int, 1) == 4
    assert read_setting({}, "mode", str, "safe") == "safe"
    assert read_setting({"enabled": False}, "enabled", bool, True) is False
    try:
        read_setting({"workers": True}, "workers", int, 1)
    except TypeError:
        pass
    else:
        raise AssertionError("bool must not be accepted as an exact int")

    events: list[str] = []

    @traced(events)
    def total(left: int, right: int = 0) -> int:
        return left + right

    assert total(2, right=3) == 5
    assert events == [total.__qualname__]
    assert total.__name__ == "total"

    def describe(context: RequestContext, item: str, *, count: int = 1) -> str:
        return f"{context.request_id}:{context.actor}:{item}:{count}"

    context = RequestContext("req-56", "student")
    describe_for_request = bind_context(describe, context)
    assert describe_for_request("typing", count=2) == (
        "req-56:student:typing:2"
    )

    first = DemoResource("first")
    second = DemoResource("second")
    returned = close_all([first, second])
    assert returned == (first, second)
    assert all(resource.closed for resource in returned)

    registry = PluginRegistry[str, str](is_text)
    registry.register(UppercasePlugin())
    registry.register(SlugPlugin())
    assert registry.names() == ("slug", "uppercase")
    assert registry.version_of(" SLUG ") == 2
    assert registry.run("uppercase", "typed plugins") == "TYPED PLUGINS"
    assert registry.run("slug", "Type Safe Plugins!") == "type-safe-plugins"
    try:
        registry.register(UppercasePlugin())
    except DuplicatePluginError:
        pass
    else:
        raise AssertionError("duplicate normalized names must fail")
    try:
        registry.run("missing", "value")
    except UnknownPluginError:
        pass
    else:
        raise AssertionError("unknown plugins must fail")

    @dataclass(frozen=True)
    class EmptyPlugin:
        name: str = "empty-output"
        version: int = 1

        def run(self, value: str) -> str:
            return ""

    registry.register(EmptyPlugin())
    try:
        registry.run("empty-output", "value")
    except PluginContractError:
        pass
    else:
        raise AssertionError("the output guard must reject invalid results")

    raw_jobs: list[object] = [
        {"kind": "uppercase", "text": "boundary", "prefix": "SAFE:"},
        {"kind": "slug", "text": "Advanced Typing", "maximum_length": 12},
        {"kind": "slug", "text": "bad", "maximum_length": True},
        {"kind": "unknown", "text": "bad"},
    ]
    accepted = [job for job in raw_jobs if is_text_job(job)]
    assert [execute_job(job) for job in accepted] == [
        "SAFE:BOUNDARY",
        "advanced-typ",
    ]


def demo() -> None:
    """Print a deterministic tour through the advanced typing relationships."""
    events: list[str] = []

    @traced(events)
    def price(quantity: int, unit_price: float, *, discount: float = 0.0) -> float:
        return quantity * unit_price * (1.0 - discount)

    result = price(3, 10.0, discount=0.1)
    registry = PluginRegistry[str, str](is_text)
    registry.register(UppercasePlugin())
    registry.register(SlugPlugin())

    unknown_job: object = {
        "kind": "uppercase",
        "text": "runtime boundary",
        "prefix": "VALIDATED:",
    }

    print("Configured workers:", read_setting({"workers": 6}, "workers", int, 2))
    print("Preserved decorator result:", result)
    print("Trace events:", events)
    print("Plugins:", registry.names())
    print("Plugin result:", registry.run("slug", "Advanced Type Contracts"))
    if is_text_job(unknown_job):
        print("Validated job:", execute_job(unknown_job))


# Practice exercises
# ------------------
# 1. Add overloads to parse_identifier so bytes input returns bytes and str input
#    returns str. Reject empty identifiers in the shared implementation.
# 2. Write a timed decorator using ParamSpec. Inject a monotonic clock and an event
#    sink so tests can assert elapsed time without sleeping.
# 3. Write bind_actor for a callable whose leading parameters are RequestContext
#    and actor_id. Decide which parameter(s) Concatenate can safely bind.
# 4. Define a Serializer[InputT, OutputT] Protocol. Explain and declare the correct
#    variance for values accepted by dumps and values returned by loads.
# 5. Add a "replace" job to TextJob. Run a strict checker and use its assert_never
#    error to find the branch that must be implemented.
# 6. Extend PluginRegistry with a minimum-version requirement. Validate bool, zero,
#    negative values, missing names, duplicate names, and invalid plugin outputs.
# 7. Inspect a few intentionally malformed objects with isinstance(obj, Plugin).
#    Record which pass the structural check, then explain why explicit validation
#    is still required.

# Solutions / clear guidance
# --------------------------
# 1. Declare two overloads followed by one implementation accepting bytes | str.
#    Do not place runtime logic in overload bodies. Check len(value) once and return
#    the original value so the input/output relationship is preserved.
# 2. Capture P and R, accept Callable[P, R], and return Callable[P, R]. The wrapper
#    uses *args: P.args and **kwargs: P.kwargs. Read the clock before and in a
#    finally block after the call so failures are measured too.
# 3. Concatenate describes leading parameters only. You can bind both context and
#    actor together, or bind context while leaving actor as the first captured
#    parameter. Do not claim it can remove an arbitrary middle parameter.
# 4. Serializer input is contravariant and output is covariant when the protocol
#    only consumes InputT and produces OutputT. Mutable attributes using either
#    variable can force invariance; prefer read-only properties and methods.
# 5. Add a ReplaceJob TypedDict with kind: Literal["replace"], text, old, and new.
#    Include it in TextJob, validate its exact keys, and add the execution branch.
#    The old assert_never call should become reachable to the checker until every
#    branch is handled.
# 6. Treat bool as invalid even though it subclasses int. Compare the requested
#    version with the registered positive integer before running the plugin. Keep
#    errors specific so discovery failures are diagnosable.
# 7. runtime_checkable checks attribute presence, not parameter annotations,
#    return types, or semantic rules. A plugin may pass and still have version=True,
#    a blank name, or a run method returning the wrong type. Validate those at the
#    dynamic boundary and test the validator.

# Expert challenge / mini-project
# --------------------------------
# Build a production-oriented, type-safe document processing plugin platform:
#
# * Define narrow Protocols for parsers, validators, transformers, and exporters.
#   Choose variance deliberately and document every generic parameter.
# * Discover installed plugins through importlib.metadata entry points. Treat every
#   discovered object as unknown: validate name, semantic version, capabilities,
#   callable attributes, and declared media types before registration.
# * Preserve signatures for tracing, retries, authorization, and metrics decorators
#   with ParamSpec. Keep sync and async contracts separate instead of returning a
#   vague union that callers must guess how to execute.
# * Represent pipeline configuration as a versioned tagged union of TypedDicts.
#   Validate JSON into that union, reject unknown keys, and use exhaustive matching
#   or assert_never when compiling configuration into a pipeline.
# * Add generic Result or discriminated outcome types for expected failures. Do not
#   replace actionable exceptions or unexpected programming errors with one broad
#   success flag.
# * Run strict static analysis in CI for supported Python versions. Add small
#   compile-time examples that must pass and examples expected to fail, so the
#   public typing contract is tested as deliberately as runtime behavior.
# * Test duplicate discovery, incompatible versions, deceptive runtime Protocol
#   matches, invalid outputs, decorator metadata, plugin exceptions, cancellation,
#   and deterministic ordering. Do not import or execute untrusted code in-process.
#
# A strong solution keeps Any at the discovery edge, converts unknown data into
# validated typed values, exposes precise public signatures, and pairs every static
# promise with the runtime validation appropriate to its trust boundary.


if __name__ == "__main__":
    run_self_checks()
    demo()
