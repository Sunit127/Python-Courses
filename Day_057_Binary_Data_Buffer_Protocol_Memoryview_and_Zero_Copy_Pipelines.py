"""Day 57: Binary data, the buffer protocol, memoryview, and zero-copy pipelines.

Text protocols are convenient, but files, sockets, compression libraries, image
codecs, and native extensions frequently exchange bytes. This lesson builds a
small framed protocol while separating owned bytes from borrowed views. The goal
is not merely to parse binary data: it is to make copying, lifetime, endianness,
bounds, and integrity decisions explicit.

The examples use only the standard library and run on Python 3.10+.

Learning goals
--------------
1. Choose deliberately among immutable bytes, mutable bytearray, and memoryview.
2. Use the buffer protocol to inspect contiguous binary data without copying it.
3. Define portable binary layouts with struct and explicit network byte order.
4. Validate lengths, versions, enum values, checksums, and trailing data.
5. Manage borrowed-view lifetimes and understand why exported views block resize.
6. Build a bounded incremental decoder for fragmented stream input.
7. Recognize when ownership and safety justify a copy.

Teaching notes
--------------
- bytes owns an immutable byte sequence. bytearray owns mutable storage.
  memoryview borrows storage exported by another object; slicing a view creates
  view metadata but does not copy the payload.
- A read-only view prevents writes through that view. It does not freeze a mutable
  owner, so callers must still coordinate mutation while checksums or I/O are in
  progress.
- The buffer protocol is implemented in C by bytes-like objects. Application
  classes cannot implement the full protocol in pure Python before Python 3.12,
  so this lesson accepts bytes, bytearray, or memoryview explicitly.
- Binary formats must state byte order and field widths. The ">" prefix used here
  means big-endian, standard-size fields, often called network byte order.
- Never trust a length from untrusted input before checking a configured limit.
  Reject impossible headers early, then wait until the complete bounded frame is
  available.
- Zero-copy is a local property, not a universal badge. A parser can borrow a
  payload view, while an incremental decoder may copy completed frames so it can
  compact and reuse its mutable receive buffer safely.
- An exported memoryview pins a bytearray against resizing. Release short-lived
  views deterministically when buffer reuse matters.
- struct, memoryview, and zlib provide mechanics, not a security boundary.
  Authenticate hostile messages with an appropriate protocol; CRC32 detects
  accidental corruption but is not a cryptographic message authenticator.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import struct
import zlib


BinaryBuffer = bytes | bytearray | memoryview

MAGIC = b"PY57"
VERSION = 1
MAX_PAYLOAD = 1_048_576
HEADER = struct.Struct(">4sBBHIII")
# Fields: magic, version, kind, flags, sequence, payload length, CRC32.


class ProtocolError(ValueError):
    """Base class for malformed or unsupported frames."""


class IncompleteFrame(ProtocolError):
    """Raised when a complete header or payload has not arrived."""


class ChecksumMismatch(ProtocolError):
    """Raised when payload bytes do not match the transmitted CRC32."""


class FrameKind(IntEnum):
    DATA = 1
    HEARTBEAT = 2
    CONTROL = 3


@dataclass(frozen=True, slots=True)
class Frame:
    """An owned frame that remains valid independently of its input buffer."""

    kind: FrameKind
    sequence: int
    flags: int
    payload: bytes


@dataclass(frozen=True, slots=True)
class FrameView:
    """A decoded frame whose payload borrows the source object's storage."""

    kind: FrameKind
    sequence: int
    flags: int
    payload: memoryview

    def to_owned(self) -> Frame:
        """Copy the borrowed payload into an independently owned Frame."""
        return Frame(self.kind, self.sequence, self.flags, self.payload.tobytes())

    def release(self) -> None:
        """Release the exported payload view when the caller is finished."""
        self.payload.release()


def byte_view(data: BinaryBuffer) -> memoryview:
    """Return a one-dimensional unsigned-byte view without copying.

    Multi-dimensional C-contiguous buffers can be flattened. Strided buffers are
    rejected because protocol offsets assume adjacent bytes.
    """
    try:
        view = memoryview(data)
    except TypeError as error:
        raise TypeError("data must support the buffer protocol") from error

    if not view.c_contiguous:
        view.release()
        raise ValueError("data must be C-contiguous")

    try:
        return view.cast("B")
    except TypeError as error:
        view.release()
        raise ValueError("data cannot be viewed as unsigned bytes") from error


def _validate_unsigned(name: str, value: int, maximum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if not 0 <= value <= maximum:
        raise ValueError(f"{name} must be between 0 and {maximum}")


def _inspect_header(
    buffer: BinaryBuffer,
) -> tuple[FrameKind, int, int, int, int]:
    """Validate a header and return kind, sequence, flags, length, and checksum."""
    if len(buffer) < HEADER.size:
        raise IncompleteFrame(
            f"need {HEADER.size} header bytes, received {len(buffer)}"
        )

    magic, version, kind_value, flags, sequence, length, checksum = (
        HEADER.unpack_from(buffer)
    )
    if magic != MAGIC:
        raise ProtocolError("invalid frame magic")
    if version != VERSION:
        raise ProtocolError(f"unsupported version: {version}")
    try:
        kind = FrameKind(kind_value)
    except ValueError as error:
        raise ProtocolError(f"unknown frame kind: {kind_value}") from error
    if length > MAX_PAYLOAD:
        raise ProtocolError(
            f"payload length {length} exceeds limit {MAX_PAYLOAD}"
        )
    return kind, sequence, flags, length, checksum


def encode_frame(
    kind: FrameKind,
    sequence: int,
    payload: BinaryBuffer = b"",
    *,
    flags: int = 0,
) -> bytes:
    """Encode one owned frame with explicit bounds and byte order."""
    if not isinstance(kind, FrameKind):
        raise TypeError("kind must be a FrameKind")
    _validate_unsigned("sequence", sequence, 0xFFFFFFFF)
    _validate_unsigned("flags", flags, 0xFFFF)

    view = byte_view(payload)
    try:
        length = view.nbytes
        if length > MAX_PAYLOAD:
            raise ValueError(f"payload exceeds {MAX_PAYLOAD} bytes")
        checksum = zlib.crc32(view) & 0xFFFFFFFF
        header = HEADER.pack(
            MAGIC,
            VERSION,
            int(kind),
            flags,
            sequence,
            length,
            checksum,
        )
        # A single bytes result owns its data. The final copy is intentional:
        # callers can queue or retain it without coordinating payload mutation.
        return header + view.tobytes()
    finally:
        view.release()


def decode_frame_view(data: BinaryBuffer) -> FrameView:
    """Validate exactly one frame and borrow its payload without copying."""
    view = byte_view(data)
    try:
        kind, sequence, flags, length, expected_checksum = _inspect_header(view)
        total = HEADER.size + length
        if view.nbytes < total:
            raise IncompleteFrame(
                f"need {total} frame bytes, received {view.nbytes}"
            )
        if view.nbytes > total:
            raise ProtocolError(
                f"frame has {view.nbytes - total} trailing bytes"
            )

        payload = view[HEADER.size:total]
        actual_checksum = zlib.crc32(payload) & 0xFFFFFFFF
        if actual_checksum != expected_checksum:
            payload.release()
            raise ChecksumMismatch(
                f"expected CRC32 {expected_checksum:08x}, "
                f"calculated {actual_checksum:08x}"
            )

        # The payload slice has its own export; release the temporary whole-frame
        # view while preserving the returned borrowed slice.
        view.release()
        return FrameView(kind, sequence, flags, payload)
    except Exception:
        try:
            view.release()
        except ValueError:
            # The success path already released it before constructing FrameView.
            pass
        raise


def decode_frame(data: BinaryBuffer) -> Frame:
    """Decode exactly one frame and return an independently owned result."""
    borrowed = decode_frame_view(data)
    try:
        return borrowed.to_owned()
    finally:
        borrowed.release()


class FrameDecoder:
    """Incrementally decode bounded frames from arbitrarily split stream chunks."""

    def __init__(self, *, max_buffer: int = MAX_PAYLOAD * 2 + HEADER.size * 2):
        if isinstance(max_buffer, bool) or not isinstance(max_buffer, int):
            raise TypeError("max_buffer must be an integer")
        if max_buffer < HEADER.size + MAX_PAYLOAD:
            raise ValueError("max_buffer must hold at least one maximum frame")
        self._max_buffer = max_buffer
        self._buffer = bytearray()

    @property
    def buffered_bytes(self) -> int:
        return len(self._buffer)

    def feed(self, chunk: BinaryBuffer) -> list[Frame]:
        """Consume one chunk and return every complete frame now available."""
        incoming = byte_view(chunk)
        try:
            if len(self._buffer) + incoming.nbytes > self._max_buffer:
                raise ProtocolError("decoder buffer limit exceeded")
            self._buffer.extend(incoming)
        finally:
            incoming.release()

        frames: list[Frame] = []
        while len(self._buffer) >= HEADER.size:
            _, _, _, length, _ = _inspect_header(self._buffer)
            total = HEADER.size + length
            if len(self._buffer) < total:
                break

            # The decoder owns a movable bytearray. Copy one complete bounded
            # packet before compacting it; returned Frames must outlive this buffer.
            packet = bytes(self._buffer[:total])
            del self._buffer[:total]
            frames.append(decode_frame(packet))
        return frames


def split_chunks(data: bytes, widths: tuple[int, ...]) -> list[bytes]:
    """Split bytes deterministically; useful for fragmentation tests."""
    if not widths or any(width <= 0 for width in widths):
        raise ValueError("widths must contain positive integers")
    chunks: list[bytes] = []
    offset = 0
    index = 0
    while offset < len(data):
        width = widths[index % len(widths)]
        chunks.append(data[offset:offset + width])
        offset += width
        index += 1
    return chunks


def zero_copy_slice_demo() -> tuple[bytes, bytes]:
    """Show that a payload view observes same-size mutations in its owner."""
    owner = bytearray(b"abcdef")
    whole = byte_view(owner)
    middle = whole[1:4]
    try:
        before = middle.tobytes()
        owner[2] = ord("Z")
        after = middle.tobytes()
        return before, after
    finally:
        middle.release()
        whole.release()


def run_self_checks() -> None:
    """Exercise round trips, fragmentation, corruption, bounds, and lifetimes."""
    for payload in (b"", b"hello", bytes(range(256))):
        encoded = encode_frame(
            FrameKind.DATA,
            7,
            payload,
            flags=3,
        )
        decoded = decode_frame(encoded)
        assert decoded == Frame(FrameKind.DATA, 7, 3, payload)

    mutable = bytearray(b"borrowed")
    encoded = encode_frame(FrameKind.CONTROL, 9, mutable)
    borrowed = decode_frame_view(encoded)
    try:
        assert borrowed.payload.obj is encoded
        assert borrowed.payload.tobytes() == b"borrowed"
        assert borrowed.to_owned().payload == b"borrowed"
    finally:
        borrowed.release()

    combined = (
        encode_frame(FrameKind.DATA, 1, b"alpha")
        + encode_frame(FrameKind.HEARTBEAT, 2)
        + encode_frame(FrameKind.CONTROL, 3, b"omega")
    )
    decoder = FrameDecoder()
    received: list[Frame] = []
    for chunk in split_chunks(combined, (1, 2, 7, 3, 11)):
        received.extend(decoder.feed(chunk))
    assert [frame.sequence for frame in received] == [1, 2, 3]
    assert [frame.payload for frame in received] == [b"alpha", b"", b"omega"]
    assert decoder.buffered_bytes == 0

    truncated = encode_frame(FrameKind.DATA, 4, b"short")[:-1]
    try:
        decode_frame(truncated)
    except IncompleteFrame:
        pass
    else:
        raise AssertionError("truncated payload must be rejected")

    corrupted = bytearray(encode_frame(FrameKind.DATA, 5, b"integrity"))
    corrupted[-1] ^= 0x01
    try:
        decode_frame(corrupted)
    except ChecksumMismatch:
        pass
    else:
        raise AssertionError("corrupted payload must fail its checksum")

    with_trailing_data = encode_frame(FrameKind.DATA, 6, b"x") + b"!"
    try:
        decode_frame(with_trailing_data)
    except ProtocolError:
        pass
    else:
        raise AssertionError("an exact-frame parser must reject trailing data")

    invalid_length_header = HEADER.pack(
        MAGIC,
        VERSION,
        int(FrameKind.DATA),
        0,
        1,
        MAX_PAYLOAD + 1,
        0,
    )
    try:
        decode_frame(invalid_length_header)
    except ProtocolError:
        pass
    else:
        raise AssertionError("oversized declared payload must be rejected early")

    strided = memoryview(bytearray(b"abcdef"))[::2]
    try:
        try:
            byte_view(strided)
        except ValueError:
            pass
        else:
            raise AssertionError("strided protocol input must be rejected")
    finally:
        strided.release()

    pinned = bytearray(b"abc")
    exported = memoryview(pinned)
    try:
        try:
            pinned.extend(b"d")
        except BufferError:
            pass
        else:
            raise AssertionError("an exported view must prevent resizing")
    finally:
        exported.release()
    pinned.extend(b"d")
    assert pinned == b"abcd"

    assert zero_copy_slice_demo() == (b"bcd", b"bZd")


def demo() -> None:
    """Print a deterministic tour of owned and borrowed binary data."""
    message = encode_frame(
        FrameKind.DATA,
        57,
        bytearray(b"zero-copy parsing"),
        flags=1,
    )
    borrowed = decode_frame_view(message)
    try:
        print("Header size:", HEADER.size)
        print("Kind and sequence:", borrowed.kind.name, borrowed.sequence)
        print("Borrowed payload:", borrowed.payload.tobytes())
        print("Payload owner is encoded bytes:", borrowed.payload.obj is message)
    finally:
        borrowed.release()

    decoder = FrameDecoder()
    output: list[Frame] = []
    for chunk in split_chunks(message, (2, 5, 1)):
        output.extend(decoder.feed(chunk))
    print("Incremental decode:", output)
    print("Mutation through owner:", zero_copy_slice_demo())


# Practice exercises
# ------------------
# 1. Add a timestamp_ns unsigned 64-bit field. Recalculate HEADER.size, validate
#    its range, and prove old frames fail with a clear version error rather than
#    being silently misread.
# 2. Add decode_many(data) that borrows payload views for several adjacent frames.
#    Define who owns the source, how callers release views, and what happens when
#    a later frame is malformed.
# 3. Add an optional compression flag using zlib. Bound both compressed input and
#    decompressed output to defend against highly expanding data.
# 4. Use socket.socketpair and recv_into to receive one frame into a preallocated
#    bytearray. Handle partial reads, EOF, timeouts, and view release.
# 5. Benchmark bytes slicing against memoryview slicing for large payloads. Use
#    timeit, warm up both paths, verify equal results, and report allocation and
#    lifetime trade-offs instead of claiming one universal winner.

# Solutions / clear guidance
# --------------------------
# 1. Use Q in the struct format, bump VERSION, and update pack/unpack together.
#    A production protocol normally supports an explicit version dispatch table.
# 2. Walk an offset through one whole byte view. Validate each header and bound
#    before creating its payload slice. Either release all earlier views on
#    failure or document partial results; returning an all-or-nothing result is
#    usually easier for callers.
# 3. Check the transmitted length before decompression. Use a streaming
#    decompressobj with a strict output budget, reject unused or trailing data,
#    and checksum the representation specified by the protocol.
# 4. Track filled bytes separately from buffer capacity. Pass only the remaining
#    writable slice to recv_into, treat a zero-byte receive as EOF, and release
#    every temporary view before resizing or reusing the bytearray.
# 5. Keep setup outside the timed statement and test several payload sizes.
#    memoryview avoids payload copies but retains the entire owner and adds view
#    objects; bytes slices isolate ownership at the cost of copying.

# Expert challenge / mini-project
# --------------------------------
# Build a production-minded binary event log and replay tool:
#
# * Specify a versioned frame with event type, sequence, timestamp, payload
#   length, and integrity field. Publish byte order, limits, and compatibility
#   rules next to the code.
# * Append frames safely to a local file, flush at explicit durability
#   boundaries, and recover a final partial write without accepting corrupt data.
# * Replay with mmap or bounded reads. Offer borrowed views for synchronous
#   handlers and owned bytes for handlers that retain work after the callback.
# * Add a sparse sequence-to-offset index, rebuild it from the log, and validate
#   every offset before trusting it.
# * Test empty payloads, maximum payloads, unknown versions and event kinds,
#   corruption, truncated headers and bodies, multi-frame chunks, and mutations
#   attempted while views are exported.
# * Measure copies, allocations, and throughput with reproducible workloads.
#   Document when a defensive copy improves isolation and operational safety.
#
# A strong solution separates wire format, validation, storage, indexing, and
# handler lifetime policy. It never allocates from an unchecked length, treats
# CRC32 only as corruption detection, cleans up views and mappings deterministically,
# and makes compatibility failures explicit.

if __name__ == "__main__":
    run_self_checks()
    demo()
