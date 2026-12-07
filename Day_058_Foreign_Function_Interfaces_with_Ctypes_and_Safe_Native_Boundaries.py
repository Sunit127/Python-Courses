"""Day 58: Foreign function interfaces with ctypes and safe native boundaries.

Python can call C-compatible libraries without compiling an extension module. That
power also removes many of Python's usual safety guarantees: a wrong signature,
invalid pointer, stale callback, or mismatched allocator can corrupt memory or
terminate the process. This lesson builds small, checked wrappers around the
platform C runtime and keeps unsafe details behind narrow Python interfaces.

The examples use only the standard library and run on Python 3.10+ on conventional
CPython installations for Linux, macOS, and Windows.

Learning goals
--------------
1. Load a shared library deliberately and resolve required symbols.
2. Declare argtypes and restype before the first native call.
3. Translate Python values into bounded C-compatible representations.
4. Handle C strings, structures, pointers, errno, and callbacks safely.
5. Keep native storage and callbacks alive for every possible C use.
6. Test the Python boundary separately from the native implementation.
7. Recognize when an extension, subprocess, or different protocol is safer.

Teaching notes
--------------
- ctypes trusts the ABI declaration you provide. Without argtypes and restype,
  ctypes may apply conversions that truncate pointers or integers.
- C strings end at the first zero byte. A Python str has a known length, while a
  char pointer usually does not. Encode explicitly and reject embedded zero bytes
  unless prefix semantics are truly intended.
- A pointer carries no capacity, ownership, mutability, or lifetime information.
  Keep those facts in a Python wrapper and validate them before pointer arithmetic.
- Structure field order, width, alignment, and packing are ABI decisions. Never add
  _pack_ merely to make a size assertion pass; match the library's published ABI.
- Native functions may report failure through a return value, errno, a platform
  error code, or an output parameter. Configure use_errno or use_last_error before
  the call and read the documented channel immediately afterward.
- A CFUNCTYPE callback must remain strongly referenced while native code can call
  it. Exceptions cannot safely cross the C boundary, so callback bodies should
  catch failures and return a documented error value.
- CDLL calls normally release the GIL; callbacks into Python reacquire it. The GIL
  does not make native memory, library state, or reentrant callbacks thread-safe.
- Memory allocated by one library must be released by its matching allocator.
  Never guess that libc free can release memory returned by another component.
- ctypes is not a sandbox. Isolate untrusted or crash-prone native code in a
  subprocess and communicate through a validated, bounded protocol.
"""

from __future__ import annotations

import ctypes
import ctypes.util
from dataclasses import dataclass
import errno
import os


C_INT_BITS = ctypes.sizeof(ctypes.c_int) * 8
C_INT_MIN = -(1 << (C_INT_BITS - 1))
C_INT_MAX = (1 << (C_INT_BITS - 1)) - 1


def _load_c_runtime() -> ctypes.CDLL:
    """Load a C runtime that exports strlen, strtol, and qsort."""
    candidates: list[str | None] = []
    if os.name == "nt":
        found = ctypes.util.find_msvcrt()
        if found:
            candidates.append(found)
        candidates.extend(["ucrtbase.dll", "msvcrt.dll"])
    else:
        found = ctypes.util.find_library("c")
        if found:
            candidates.append(found)
        # The current process exposes libc symbols on common Unix-like systems.
        candidates.append(None)

    failures: list[str] = []
    seen: set[str | None] = set()
    for name in candidates:
        if name in seen:
            continue
        seen.add(name)
        try:
            library = ctypes.CDLL(name, use_errno=True)
            for symbol in ("strlen", "strtol", "qsort"):
                getattr(library, symbol)
            return library
        except (OSError, AttributeError) as error:
            failures.append(f"{name or '<current process>'}: {error}")
    detail = "; ".join(failures) or "no candidate libraries"
    raise RuntimeError(f"could not load a compatible C runtime: {detail}")


_COMPARE_INTS = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_void_p,
)


@_COMPARE_INTS
def _compare_ints(left: int, right: int) -> int:
    """Total-order two valid pointers supplied synchronously by qsort."""
    left_value = ctypes.cast(left, ctypes.POINTER(ctypes.c_int)).contents.value
    right_value = ctypes.cast(right, ctypes.POINTER(ctypes.c_int)).contents.value
    return (left_value > right_value) - (left_value < right_value)


class CRuntime:
    """A narrow, fully declared view of the C runtime functions used today."""

    def __init__(self, library: ctypes.CDLL | None = None) -> None:
        self._library = library if library is not None else _load_c_runtime()

        self.strlen = self._library.strlen
        self.strlen.argtypes = [ctypes.c_char_p]
        self.strlen.restype = ctypes.c_size_t

        self.strtol = self._library.strtol
        self.strtol.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.c_int,
        ]
        self.strtol.restype = ctypes.c_long

        self.qsort = self._library.qsort
        self.qsort.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            _COMPARE_INTS,
        ]
        self.qsort.restype = None


def native_utf8_length(text: str, runtime: CRuntime) -> int:
    """Return the UTF-8 byte length using strlen after validating C-string rules."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    encoded = text.encode("utf-8")
    if b"\x00" in encoded:
        raise ValueError("text cannot contain an embedded zero byte")
    return int(runtime.strlen(encoded))


def parse_c_long(text: str, runtime: CRuntime) -> int:
    """Parse one complete base-10 ASCII value using strtol and errno."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not text or text.isspace():
        raise ValueError("text must contain an integer")
    try:
        encoded = text.encode("ascii")
    except UnicodeEncodeError as error:
        raise ValueError("text must contain ASCII digits") from error
    if b"\x00" in encoded:
        raise ValueError("text cannot contain an embedded zero byte")

    end = ctypes.c_char_p()
    ctypes.set_errno(0)
    value = runtime.strtol(encoded, ctypes.byref(end), 10)
    error_number = ctypes.get_errno()

    if error_number == errno.ERANGE:
        raise OverflowError("integer is outside the C long range")
    unparsed = end.value
    if unparsed == encoded:
        raise ValueError("text does not start with an integer")
    if unparsed not in (b"", None):
        raise ValueError(f"trailing characters: {unparsed!r}")
    return int(value)


def sort_ints_native(values: list[int], runtime: CRuntime) -> list[int]:
    """Return C-int values sorted by qsort with a retained Python callback."""
    checked: list[int] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError("every value must be an integer")
        if not C_INT_MIN <= value <= C_INT_MAX:
            raise OverflowError(f"value is outside [{C_INT_MIN}, {C_INT_MAX}]")
        checked.append(value)

    if not checked:
        return []

    array_type = ctypes.c_int * len(checked)
    array = array_type(*checked)
    # _COMPARE_INTS is a module-level strong reference. qsort is synchronous, so
    # the array and callback both outlive every native access made by this call.
    runtime.qsort(
        array,
        len(array),
        ctypes.sizeof(ctypes.c_int),
        _compare_ints,
    )
    return list(array)


class BoundedNativeBuffer:
    """Own fixed native storage and validate every read, write, and address offset."""

    def __init__(self, capacity: int) -> None:
        if isinstance(capacity, bool) or not isinstance(capacity, int):
            raise TypeError("capacity must be an integer")
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self._capacity = capacity
        self._storage = ctypes.create_string_buffer(capacity)

    def __len__(self) -> int:
        return self._capacity

    def _validate_range(self, offset: int, size: int) -> None:
        if (
            isinstance(offset, bool)
            or not isinstance(offset, int)
            or isinstance(size, bool)
            or not isinstance(size, int)
        ):
            raise TypeError("offset and size must be integers")
        if offset < 0 or size < 0 or offset > self._capacity - size:
            raise ValueError("requested range is outside the buffer")

    def write(
        self,
        offset: int,
        data: bytes | bytearray | memoryview,
    ) -> None:
        """Copy bytes into owned native storage after checking capacity."""
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError("data must be bytes-like")
        payload = bytes(data)
        self._validate_range(offset, len(payload))
        if payload:
            destination = ctypes.addressof(self._storage) + offset
            ctypes.memmove(destination, payload, len(payload))

    def read(self, offset: int, size: int) -> bytes:
        """Copy a validated range out of the native buffer."""
        self._validate_range(offset, size)
        return ctypes.string_at(ctypes.addressof(self._storage) + offset, size)

    def clear(self) -> None:
        """Overwrite the complete buffer without exposing a raw pointer."""
        ctypes.memset(ctypes.addressof(self._storage), 0, self._capacity)


class CPoint(ctypes.Structure):
    """C ABI representation; field order and widths are part of the contract."""

    _fields_ = [
        ("x", ctypes.c_int),
        ("y", ctypes.c_int),
    ]


@dataclass(frozen=True, slots=True)
class Point:
    """Validated Python value independent of native storage lifetime."""

    x: int
    y: int

    def to_native(self) -> CPoint:
        for name, value in (("x", self.x), ("y", self.y)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if not C_INT_MIN <= value <= C_INT_MAX:
                raise OverflowError(f"{name} does not fit in a C int")
        return CPoint(self.x, self.y)

    @classmethod
    def from_native(cls, value: CPoint) -> Point:
        if not isinstance(value, CPoint):
            raise TypeError("value must be a CPoint")
        return cls(int(value.x), int(value.y))


def run_self_checks() -> None:
    """Exercise signatures, encoding, errno, callbacks, bounds, and layout."""
    runtime = CRuntime()

    assert native_utf8_length("Python", runtime) == 6
    assert native_utf8_length("नमस्ते", runtime) == len("नमस्ते".encode("utf-8"))
    try:
        native_utf8_length("unsafe\x00suffix", runtime)
    except ValueError:
        pass
    else:
        raise AssertionError("embedded zero bytes must be rejected")

    assert parse_c_long("0", runtime) == 0
    assert parse_c_long("-42", runtime) == -42
    assert parse_c_long("+17", runtime) == 17
    for invalid in ("", "abc", "12px", "9 "):
        try:
            parse_c_long(invalid, runtime)
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid integer must be rejected: {invalid!r}")
    try:
        parse_c_long("9" * 10_000, runtime)
    except OverflowError:
        pass
    else:
        raise AssertionError("C long overflow must be reported")

    assert sort_ints_native([], runtime) == []
    assert sort_ints_native([5, -2, 5, 0, C_INT_MIN, C_INT_MAX], runtime) == [
        C_INT_MIN,
        -2,
        0,
        5,
        5,
        C_INT_MAX,
    ]
    try:
        sort_ints_native([True], runtime)
    except TypeError:
        pass
    else:
        raise AssertionError("bool must not silently become a C int")

    buffer = BoundedNativeBuffer(8)
    buffer.write(2, b"ABCD")
    assert buffer.read(0, 8) == b"\x00\x00ABCD\x00\x00"
    buffer.write(6, memoryview(b"XY"))
    assert buffer.read(2, 6) == b"ABCDXY"
    try:
        buffer.write(7, b"too long")
    except ValueError:
        pass
    else:
        raise AssertionError("out-of-bounds writes must be rejected")
    buffer.clear()
    assert buffer.read(0, 8) == bytes(8)

    point = Point(3, -4)
    native = point.to_native()
    assert Point.from_native(native) == point
    assert ctypes.sizeof(CPoint) >= 2 * ctypes.sizeof(ctypes.c_int)
    assert CPoint.y.offset >= ctypes.sizeof(ctypes.c_int)


def demo() -> None:
    """Print a deterministic tour of checked native boundaries."""
    runtime = CRuntime()
    print("UTF-8 byte length:", native_utf8_length("café", runtime))
    print("Parsed C long:", parse_c_long("-2048", runtime))
    print("Native qsort:", sort_ints_native([8, 3, 5, 3, -1], runtime))

    buffer = BoundedNativeBuffer(12)
    buffer.write(1, b"bounded")
    print("Owned native buffer:", buffer.read(0, len(buffer)))

    point = Point(12, 58).to_native()
    print(
        "CPoint layout:",
        {"size": ctypes.sizeof(CPoint), "alignment": ctypes.alignment(CPoint)},
    )
    print("CPoint values:", point.x, point.y)


# Practice exercises
# ------------------
# 1. Bind memchr and write find_byte(data, target). Keep the Python buffer alive,
#    pass its exact length, handle a NULL result, and calculate the returned offset
#    only after proving the pointer lies within the original buffer.
# 2. Add base as a validated argument to parse_c_long. Support only 2 through 36,
#    reject bool, and test signs, prefixes, trailing text, overflow, and no digits.
# 3. Define CRectangle from two CPoint fields. Inspect sizeof, alignment, and field
#    offsets, then serialize it only after specifying an explicit external format;
#    an in-memory ABI layout is not automatically a portable file format.
# 4. Add a reverse sort option without storing mutable global state. Create a
#    separate retained callback or pass explicit context through an API designed
#    for it; do not let exceptions escape the callback.
# 5. Design an OwnedPointer wrapper for a library that documents create_item and
#    destroy_item. Make close idempotent, support a context manager, prevent use
#    after close, and keep allocation and deallocation in the same library.

# Solutions / clear guidance
# --------------------------
# 1. Declare memchr as (void pointer, int, size_t) -> void pointer. Use a ctypes
#    array or immutable bytes whose lifetime covers the call. NULL becomes None.
#    Convert addresses to integers, validate base <= result < base + length, and
#    return result - base. An empty input needs no dereference.
# 2. Validate base before calling. strtol accepts prefixes according to its base,
#    so define whether leading whitespace and a leading sign are allowed. Reset
#    errno, preserve the encoded bytes, and require the end pointer to reach the
#    terminating zero byte.
# 3. Nest CPoint in _fields_ and use field descriptors to inspect offsets. For a
#    wire or disk format, choose byte order and widths explicitly with struct
#    instead of copying native padding and platform endianness.
# 4. Build both callbacks once and retain them for the whole call. A comparator
#    should perform total, deterministic comparisons and return -1, 0, or 1. If
#    user code is involved, catch BaseException, record an error out of band, and
#    return a safe value; raise in Python only after qsort returns.
# 5. Store the typed pointer, destroy function, and closed state. close should call
#    destroy exactly once and then replace the pointer with a typed NULL value.
#    A finalizer can be a fallback, but deterministic context-manager cleanup is
#    easier to reason about and test.

# Expert challenge / mini-project
# --------------------------------
# Build a production-oriented wrapper for a small documented native library:
#
# * Record supported library versions, platforms, calling convention, symbol set,
#   integer widths, structure layouts, ownership rules, and thread-safety promises.
# * Centralize loading and symbol declaration. Fail early when a version or symbol
#   is incompatible instead of making a partly configured object available.
# * Expose Python value objects and bounded methods rather than raw addresses.
#   Validate lengths before allocation, define text encoding, and reject embedded
#   zero bytes whenever the C API uses zero-terminated strings.
# * Wrap every owned handle with idempotent cleanup and use-after-close checks.
#   Keep borrowed handles tied to their owner's lifetime and never free them.
# * Translate documented error codes immediately. Preserve useful native details
#   while presenting stable Python exception types.
# * Test the wrapper with a tiny compiled fixture library in CI, including NULL
#   results, allocation failure, maximum lengths, callbacks, reentrancy, repeated
#   close, concurrency, and deliberately missing symbols.
# * Run dangerous malformed-ABI and crash cases only in a subprocess. Assert on
#   exit status and captured diagnostics so the main test runner survives.
# * Benchmark conversion and copying overhead before optimizing. Document every
#   place where a copy intentionally improves ownership or isolation.
#
# A strong solution makes the unsafe surface small, explicit, and auditable. It
# never infers ownership from a pointer, never calls an undeclared symbol, keeps
# callbacks and buffers alive, pairs allocators correctly, and uses process
# isolation when a native failure must not take down the service.


if __name__ == "__main__":
    run_self_checks()
    demo()
