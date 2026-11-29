"""Day 55: Bytecode inspection, ASTs, import hooks, and metaprogramming.

Python can inspect and transform programs at several layers. Source becomes an
abstract syntax tree (AST), the compiler turns that tree into a code object, and
the interpreter executes bytecode instructions from that object. Python's
import machinery and class-creation hooks expose similarly powerful extension
points.

This lesson uses those hooks for small, auditable tools: a version-tolerant
bytecode report, a return-value AST instrumenter, a bounded literal parser, a
temporary in-memory module finder, and a metaclass-backed plugin registry.
Everything uses the standard library and restores global import state.

Learning goals
--------------
1. Relate source text, AST nodes, code objects, and bytecode instructions.
2. Inspect bytecode without depending on one CPython release's exact opcodes.
3. transform an AST while preserving locations and compiling it safely.
4. Explain the finder, module spec, loader, and module-cache import pipeline.
5. Use class-creation hooks deliberately and prefer simpler tools when possible.
6. State the trust boundary: parsing is not execution, but compile and exec are.

Teaching notes
--------------
- ast.parse validates Python grammar and builds data; it does not run the input.
  ast.literal_eval accepts only Python literal structures, but hostile input can
  still consume memory or recursion, so this lesson applies explicit budgets.
- compile creates a code object. Executing that object can perform any action
  available to the process. Never compile or exec untrusted code as a sandbox.
- dis is a diagnostic interface. Opcode names, adaptive specialization, inline
  caches, and instruction counts can change across Python releases. Test the
  behavior of a transformation, not an exact bytecode listing.
- ast.NodeVisitor observes trees. ast.NodeTransformer may replace nodes. Call
  ast.fix_missing_locations after creating nodes so tracebacks and tools have
  useful line information.
- Imports consult sys.modules first. Finders on sys.meta_path may return a
  ModuleSpec; its loader creates and initializes the module. A custom finder
  should own a narrow namespace and must not silently intercept unrelated names.
- Import hooks mutate process-global state. Install them for the shortest
  possible scope, restore sys.meta_path in a finally block, and clean synthetic
  modules from sys.modules in tests.
- A metaclass controls class creation. __init_subclass__ or a class decorator is
  usually easier for one hierarchy; use a metaclass when class construction
  itself needs a shared, enforceable policy.
- Metaprogramming moves work away from the call site. Good metaprogramming keeps
  generated behavior inspectable, errors local, and public APIs unsurprising.

Run with Python 3.10+. Self-checks cover source budgets, AST statistics,
instrumented explicit and implicit returns, duplicate plugin keys, import-state
cleanup, module caching, and bytecode-report invariants.
"""

from __future__ import annotations

import ast
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
import dis
import importlib
import importlib.abc
import importlib.util
import inspect
import sys
import textwrap
from types import CodeType, ModuleType
from typing import Callable, Iterator, Mapping, Sequence


class MetaprogrammingError(Exception):
    """Base class for expected lesson failures."""


class SourceBudgetExceeded(MetaprogrammingError):
    """Source or its AST exceeds a configured inspection budget."""


class PluginRegistrationError(MetaprogrammingError):
    """A plugin class violates registry rules."""


@dataclass(frozen=True, slots=True)
class AstReport:
    """A compact structural report for parsed Python source."""

    total_nodes: int
    maximum_depth: int
    node_counts: tuple[tuple[str, int], ...]
    loaded_names: tuple[str, ...]
    defined_names: tuple[str, ...]


class StructureVisitor(ast.NodeVisitor):
    """Collect names while NodeVisitor handles recursive traversal."""

    def __init__(self) -> None:
        self.loaded_names: set[str] = set()
        self.defined_names: set[str] = set()

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load):
            self.loaded_names.add(node.id)
        elif isinstance(node.ctx, (ast.Store, ast.Del)):
            self.defined_names.add(node.id)
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.defined_names.add(node.name)
        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.defined_names.add(node.name)
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.defined_names.add(node.name)
        self.generic_visit(node)


def tree_depth(node: ast.AST) -> int:
    """Return the maximum AST depth, counting the root as depth one."""
    children = list(ast.iter_child_nodes(node))
    if not children:
        return 1
    return 1 + max(tree_depth(child) for child in children)


def inspect_source(
    source: str,
    *,
    max_chars: int = 20_000,
    max_nodes: int = 2_000,
    max_depth: int = 80,
) -> AstReport:
    """Parse source under explicit size, node-count, and depth budgets."""
    if not isinstance(source, str):
        raise TypeError("source must be a string")
    for value, name in (
        (max_chars, "max_chars"),
        (max_nodes, "max_nodes"),
        (max_depth, "max_depth"),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer")
        if value <= 0:
            raise ValueError(f"{name} must be positive")
    if len(source) > max_chars:
        raise SourceBudgetExceeded("source exceeds max_chars")

    tree = ast.parse(source, mode="exec")
    nodes = list(ast.walk(tree))
    if len(nodes) > max_nodes:
        raise SourceBudgetExceeded("source exceeds max_nodes")
    depth = tree_depth(tree)
    if depth > max_depth:
        raise SourceBudgetExceeded("source exceeds max_depth")

    visitor = StructureVisitor()
    visitor.visit(tree)
    counts = Counter(type(node).__name__ for node in nodes)
    return AstReport(
        total_nodes=len(nodes),
        maximum_depth=depth,
        node_counts=tuple(sorted(counts.items())),
        loaded_names=tuple(sorted(visitor.loaded_names)),
        defined_names=tuple(sorted(visitor.defined_names)),
    )


def parse_bounded_literal(
    text: str,
    *,
    max_chars: int = 2_000,
    max_nodes: int = 200,
    max_depth: int = 20,
) -> object:
    """Evaluate literal data only after applying structural resource budgets."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if len(text) > max_chars:
        raise SourceBudgetExceeded("literal exceeds max_chars")
    tree = ast.parse(text, mode="eval")
    nodes = list(ast.walk(tree))
    if len(nodes) > max_nodes:
        raise SourceBudgetExceeded("literal exceeds max_nodes")
    if tree_depth(tree) > max_depth:
        raise SourceBudgetExceeded("literal exceeds max_depth")
    try:
        return ast.literal_eval(tree)
    except (ValueError, TypeError, SyntaxError) as error:
        raise ValueError("text must contain literal data only") from error


class ReturnInstrumenter(ast.NodeTransformer):
    """Wrap every return value with tracer(value, source_line)."""

    def __init__(self, tracer_name: str) -> None:
        if not tracer_name.isidentifier():
            raise ValueError("tracer_name must be an identifier")
        self.tracer_name = tracer_name

    def visit_Return(self, node: ast.Return) -> ast.Return:
        self.generic_visit(node)
        value = node.value if node.value is not None else ast.Constant(None)
        call = ast.Call(
            func=ast.Name(id=self.tracer_name, ctx=ast.Load()),
            args=[value, ast.Constant(node.lineno)],
            keywords=[],
        )
        node.value = ast.copy_location(call, node)
        return node


@dataclass(frozen=True, slots=True)
class InstrumentedProgram:
    """Compiled transformed code plus an inspectable normalized source view."""

    code: CodeType
    transformed_source: str


def instrument_returns(
    source: str,
    *,
    filename: str = "<instrumented>",
    tracer_name: str = "_record_return",
) -> InstrumentedProgram:
    """Compile source after tracing explicit returns.

    The caller controls execution. This function is for trusted source only.
    """
    if not isinstance(source, str):
        raise TypeError("source must be a string")
    if not isinstance(filename, str) or not filename:
        raise ValueError("filename must be a non-empty string")

    tree = ast.parse(textwrap.dedent(source), filename=filename, mode="exec")
    transformed = ReturnInstrumenter(tracer_name).visit(tree)
    ast.fix_missing_locations(transformed)
    code = compile(transformed, filename, "exec")
    normalized = ast.unparse(transformed)
    return InstrumentedProgram(code=code, transformed_source=normalized)


def execute_instrumented_function(
    source: str,
    function_name: str,
    arguments: Sequence[object],
) -> tuple[object, tuple[tuple[int, object], ...]]:
    """Run one function from trusted teaching source and return its trace."""
    if not isinstance(function_name, str) or not function_name.isidentifier():
        raise ValueError("function_name must be an identifier")
    if isinstance(arguments, (str, bytes)) or not isinstance(arguments, Sequence):
        raise TypeError("arguments must be a non-string sequence")

    events: list[tuple[int, object]] = []

    def record_return(value: object, line: int) -> object:
        events.append((line, value))
        return value

    program = instrument_returns(source)
    namespace: dict[str, object] = {"_record_return": record_return}
    exec(program.code, namespace, namespace)
    function = namespace.get(function_name)
    if not callable(function):
        raise ValueError(f"{function_name!r} is not a callable in source")
    result = function(*arguments)
    return result, tuple(events)


@dataclass(frozen=True, slots=True)
class InstructionView:
    """Stable-enough fields for a human diagnostic report."""

    offset: int
    operation: str
    argument: str
    source_line: int | None


@dataclass(frozen=True, slots=True)
class BytecodeReport:
    """Code-object metadata and a version-specific instruction snapshot."""

    qualified_name: str
    positional_arguments: int
    local_names: tuple[str, ...]
    referenced_names: tuple[str, ...]
    constants: tuple[str, ...]
    instructions: tuple[InstructionView, ...]


def bytecode_report(function: Callable[..., object]) -> BytecodeReport:
    """Describe a Python function without asserting exact opcodes."""
    if not inspect.isfunction(function):
        raise TypeError("function must be a Python function")
    code = function.__code__
    instructions = tuple(
        InstructionView(
            offset=item.offset,
            operation=item.opname,
            argument=item.argrepr,
            source_line=item.starts_line,
        )
        for item in dis.get_instructions(function)
    )
    return BytecodeReport(
        qualified_name=function.__qualname__,
        positional_arguments=code.co_argcount,
        local_names=code.co_varnames,
        referenced_names=code.co_names,
        constants=tuple(repr(value) for value in code.co_consts),
        instructions=instructions,
    )


class PluginMeta(type):
    """Register concrete plugin classes under unique normalized keys."""

    _registry: dict[str, type["TextPlugin"]] = {}

    def __new__(
        metaclass,
        name: str,
        bases: tuple[type[object], ...],
        namespace: dict[str, object],
        **kwargs: object,
    ) -> PluginMeta:
        cls = super().__new__(metaclass, name, bases, namespace, **kwargs)
        declared = namespace.get("plugin_name")
        if declared is None:
            return cls
        if not isinstance(declared, str):
            raise PluginRegistrationError("plugin_name must be a string")
        key = declared.strip().lower()
        if not key or not key.replace("-", "").isalnum():
            raise PluginRegistrationError(
                "plugin_name must contain letters, digits, or hyphens"
            )
        existing = metaclass._registry.get(key)
        if existing is not None:
            raise PluginRegistrationError(
                f"plugin {key!r} is already registered by {existing.__name__}"
            )
        metaclass._registry[key] = cls
        cls.plugin_name = key
        return cls

    @classmethod
    def resolve(metaclass, key: str) -> type["TextPlugin"]:
        """Return a registered plugin class by normalized key."""
        if not isinstance(key, str):
            raise TypeError("key must be a string")
        normalized = key.strip().lower()
        try:
            return metaclass._registry[normalized]
        except KeyError as error:
            raise PluginRegistrationError(
                f"unknown plugin {normalized!r}"
            ) from error

    @classmethod
    def registered(metaclass) -> tuple[str, ...]:
        """Return deterministic public registry keys."""
        return tuple(sorted(metaclass._registry))


class TextPlugin(metaclass=PluginMeta):
    """Base interface; no key means the base class is not registered."""

    plugin_name: str | None = None

    def transform(self, text: str) -> str:
        raise NotImplementedError


class UppercasePlugin(TextPlugin):
    plugin_name = "uppercase"

    def transform(self, text: str) -> str:
        return text.upper()


class KebabPlugin(TextPlugin):
    plugin_name = "kebab-case"

    def transform(self, text: str) -> str:
        return "-".join(text.lower().split())


class VirtualValueLoader(importlib.abc.Loader):
    """Initialize one synthetic module without executing source text."""

    def __init__(self, value: object) -> None:
        self.value = value

    def create_module(self, spec: object) -> ModuleType | None:
        return None

    def exec_module(self, module: ModuleType) -> None:
        module.VALUE = self.value
        module.__all__ = ("VALUE", "describe")

        def describe() -> str:
            return f"{module.__name__}={self.value!r}"

        module.describe = describe


class VirtualModuleFinder(importlib.abc.MetaPathFinder):
    """Serve only exact, validated top-level module names from a mapping."""

    def __init__(self, modules: Mapping[str, object]) -> None:
        if not isinstance(modules, Mapping) or not modules:
            raise ValueError("modules must be a non-empty mapping")
        copied: dict[str, object] = {}
        for name, value in modules.items():
            if not isinstance(name, str) or not name.isidentifier():
                raise ValueError("virtual module names must be top-level identifiers")
            if name in sys.builtin_module_names:
                raise ValueError(f"cannot shadow built-in module {name!r}")
            copied[name] = value
        self.modules = copied

    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None,
        target: ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        if fullname not in self.modules:
            return None
        loader = VirtualValueLoader(self.modules[fullname])
        return importlib.util.spec_from_loader(fullname, loader, origin="virtual")


@contextmanager
def installed_finder(
    modules: Mapping[str, object],
) -> Iterator[VirtualModuleFinder]:
    """Install a narrow finder temporarily and restore import state."""
    finder = VirtualModuleFinder(modules)
    names = tuple(finder.modules)
    conflicts = [name for name in names if name in sys.modules]
    if conflicts:
        raise ImportError(f"module names already loaded: {conflicts}")
    sys.meta_path.insert(0, finder)
    try:
        yield finder
    finally:
        if finder in sys.meta_path:
            sys.meta_path.remove(finder)
        for name in names:
            loaded = sys.modules.get(name)
            if loaded is not None and loaded.__spec__ is not None:
                if loaded.__spec__.origin == "virtual":
                    sys.modules.pop(name, None)


def run_self_checks() -> None:
    """Exercise behavior and edge cases without pinning one opcode table."""
    report = inspect_source(
        """
def area(width, height):
    result = width * height
    return result
"""
    )
    assert "area" in report.defined_names
    assert {"width", "height", "result"} <= set(report.loaded_names)
    assert report.total_nodes > 0 and report.maximum_depth > 0
    try:
        inspect_source("x = 1", max_chars=4)
    except SourceBudgetExceeded:
        pass
    else:
        raise AssertionError("source budget must be enforced")

    literal = parse_bounded_literal("{'retries': 3, 'regions': ['a', 'b']}")
    assert literal == {"retries": 3, "regions": ["a", "b"]}
    try:
        parse_bounded_literal("__import__('os')")
    except ValueError:
        pass
    else:
        raise AssertionError("calls are not literal data")

    source = """
def classify(value):
    if value < 0:
        return "negative"
    if value > 0:
        return "positive"
    return None
"""
    result, events = execute_instrumented_function(source, "classify", (4,))
    assert result == "positive"
    assert len(events) == 1 and events[0][1] == "positive"
    none_result, none_events = execute_instrumented_function(
        source, "classify", (0,)
    )
    assert none_result is None and none_events[0][1] is None
    program = instrument_returns(source)
    assert "_record_return" in program.transformed_source

    def sample(left: int, right: int = 1) -> int:
        return left + right

    bytecode = bytecode_report(sample)
    assert bytecode.qualified_name.endswith("sample")
    assert bytecode.positional_arguments == 2
    assert bytecode.instructions
    assert all(item.operation for item in bytecode.instructions)
    try:
        bytecode_report(len)
    except TypeError:
        pass
    else:
        raise AssertionError("built-in callables must be rejected clearly")

    assert PluginMeta.resolve(" UPPERCASE ") is UppercasePlugin
    assert {"uppercase", "kebab-case"} <= set(PluginMeta.registered())
    assert KebabPlugin().transform("Import Hook Demo") == "import-hook-demo"
    try:
        class DuplicateUppercase(TextPlugin):
            plugin_name = "uppercase"

            def transform(self, text: str) -> str:
                return text
    except PluginRegistrationError:
        pass
    else:
        raise AssertionError("duplicate plugin names must fail at class creation")

    module_name = "course_virtual_settings"
    before = tuple(sys.meta_path)
    with installed_finder({module_name: {"mode": "test"}}) as finder:
        module = importlib.import_module(module_name)
        again = importlib.import_module(module_name)
        assert module is again
        assert module.VALUE == {"mode": "test"}
        assert module.describe() == "course_virtual_settings={'mode': 'test'}"
        assert sys.meta_path[0] is finder
    assert tuple(sys.meta_path) == before
    assert module_name not in sys.modules


def demo() -> None:
    """Print a deterministic tour through the four extension layers."""
    source = """
def shipping_total(subtotal, expedited=False):
    fee = 12 if expedited else 4
    return subtotal + fee
"""
    structure = inspect_source(source)
    result, events = execute_instrumented_function(
        source, "shipping_total", (30, True)
    )
    namespace: dict[str, object] = {}
    exec(compile(textwrap.dedent(source), "<demo>", "exec"), namespace, namespace)
    function = namespace["shipping_total"]
    if not callable(function):
        raise AssertionError("demo function must be callable")
    report = bytecode_report(function)

    print("AST nodes:", structure.total_nodes)
    print("Defined names:", structure.defined_names)
    print("Instrumented result and trace:", result, events)
    print("Bytecode operations:", tuple(i.operation for i in report.instructions))
    print("Plugins:", PluginMeta.registered())
    print("Plugin output:", PluginMeta.resolve("kebab-case")().transform("Safe Hooks"))

    with installed_finder({"course_virtual_demo": 55}):
        module = importlib.import_module("course_virtual_demo")
        print("Virtual module:", module.describe())


# Practice exercises
# ------------------
# 1. Extend StructureVisitor to report imports, function call names, and the line
#    number of each definition. Keep dynamic calls such as factory()() explicit
#    instead of guessing a dotted name.
# 2. Instrument assignments as well as returns. Record the target name, line,
#    and assigned value while preserving evaluation exactly once.
# 3. Add a class decorator version of PluginMeta. Compare error timing,
#    inheritance behavior, discoverability, and test isolation.
# 4. Extend VirtualModuleFinder to support one virtual package and its direct
#    children. Set submodule_search_locations correctly and test cache cleanup.
# 5. Compare bytecode reports on two installed Python versions. Explain observed
#    differences without treating either instruction sequence as an API.

# Solutions / clear guidance
# --------------------------
# 1. Visit Import and ImportFrom nodes directly. For Call, walk Name and
#    Attribute shapes conservatively; return "<dynamic>" for other expressions.
#    Use node.lineno and node.end_lineno when available.
# 2. Transform "name = expression" into a call that returns the original value,
#    then assign that result. For unpacking and attributes, decide whether one
#    aggregate event or several target events best matches the tool's contract.
#    Tests must prove the right-hand side runs once, including when it raises.
# 3. A decorator is local and visible beside the class declaration. A metaclass
#    automatically governs descendants and can reject a class before its name is
#    bound, but it can conflict with another metaclass. Prefer the decorator
#    unless hierarchy-wide construction policy is the real requirement.
# 4. Return a package spec with submodule_search_locations for the parent, then
#    recognize only exact child names. Do not claim arbitrary dotted prefixes.
#    Remove children before the parent during cleanup and test failed imports.
# 5. Record sys.version and implementation, compare code metadata and broad
#    control-flow intent, and test identical results. Do not assert one
#    instruction count or require specialized opcodes.

# Expert challenge / mini-project
# --------------------------------
# Build a local, trusted-source instrumentation toolkit:
#
# * Accept Python files below an explicit byte limit, parse them without
#   executing them, and produce a JSON-serializable report of definitions,
#   imports, calls, complexity signals, and source locations.
# * Add optional AST instrumentation for function entry, normal return, and
#   raised exceptions. Preserve signatures, evaluate expressions once, retain
#   useful tracebacks, and prove behavior with deterministic tests.
# * Define a plugin API for report exporters. Compare a metaclass, a class
#   decorator, and packaging entry points; document why the selected mechanism
#   fits both local development and installed distributions.
# * Provide a temporary import hook only for generated report modules under a
#   reserved namespace. Restore sys.meta_path and sys.modules after success,
#   import failure, and exporter failure.
# * Test on at least two supported Python versions without pinning opcode names.
#   Include malformed source, budget exhaustion, duplicate plugins, nested
#   returns, async functions, generators, and exception paths.
# * Document the security boundary prominently: this is instrumentation for
#   trusted code, not a sandbox. Run untrusted programs in an isolated process
#   or system designed for that threat model.
#
# A strong solution separates parsing, policy, transformation, execution,
# plugins, and reporting. Generated code remains inspectable, global state is
# scoped, failures are actionable, and tests assert semantics rather than one
# interpreter release's implementation details.

if __name__ == "__main__":
    run_self_checks()
    demo()
