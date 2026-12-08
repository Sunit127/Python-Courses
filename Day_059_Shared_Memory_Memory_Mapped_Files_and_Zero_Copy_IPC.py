"""Day 59: Shared memory, memory-mapped files, and zero-copy IPC.

Copying large payloads through queues and pipes can dominate the useful work of a
multi-process program. Python's buffer protocol, mmap, and
multiprocessing.shared_memory let processes exchange bulk bytes through shared
storage while a small control channel carries names, lengths, and status.

"Zero-copy" is a design goal, not magic: creating the data may allocate, writing it
into the shared region is a copy, and turning a view into bytes is another copy.
The examples keep reads as memoryview objects so callers choose when to copy.

This standard-library lesson targets Python 3.10+.

Learning goals
--------------
1. Separate a bulk-data plane from a small control plane.
2. define a versioned binary frame with bounds and integrity checks.
3. Read shared bytes through memoryview without copying them.
4. Use mmap for file-backed sharing and shared_memory for named IPC.
5. Coordinate lifetime, ownership, publication, and cleanup explicitly.
6. Supervise a worker and turn crashes or timeouts into Python errors.
7. Know when shared memory is unsafe or needlessly complex.

Teaching notes
--------------
- Shared memory shares bytes, not Python objects. Define byte order, field widths,
  versioning, maximum sizes, and validation just as you would for a network format.
- A memoryview keeps its exporter alive. Release every view before closing an mmap
  or SharedMemory object, otherwise close may raise BufferError.
- Exactly one component should own unlinking a named shared-memory segment. Peers
  close their handles but do not remove the name.
- Publication is a protocol. This lesson writes the payload first and header last,
  but that alone is not a general atomic commit. Concurrent writers/readers need a
  lock, semaphore, queue notification, or a sequence-lock protocol.
- A checksum detects torn or corrupted frames; it does not authenticate a writer.
  Do not treat a shared-memory name or CRC as an authorization mechanism.
- Unused capacity can retain old bytes. Never expose the full region when only a
  validated payload slice is intended.
- File-backed mmap persists according to normal filesystem rules. Flush requests
  dirty-page writeback, but crash durability may also require flushing the file
  descriptor and its parent directory.
- multiprocessing sends the segment name and a tiny result through a Pipe. The bulk
  payload never travels through the pipe.
- Shared memory increases failure coupling. For untrusted workers, prefer a narrow
  validated protocol plus OS isolation, resource limits, and least privilege.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import mmap
import multiprocessing as mp
from multiprocessing import shared_memory
from pathlib import Path
import struct
import tempfile
from types import TracebackType
from typing import Final
import zlib


MAGIC: Final = b"PY59"
VERSION: Final = 1
MAX_U32: Final = (1 << 32) - 1
# magic, version, flags, reserved, sequence, payload length, CRC32
HEADER: Final = struct.Struct("!4sBBHIII")


@dataclass(frozen=True, slots=True)
class FrameMetadata:
    """Validated control information stored before a payload."""

    sequence: int
    length: int
    checksum: int


class FrameView:
    """A releasable, zero-copy payload view with validated metadata."""

    __slots__ = ("metadata", "payload", "_closed")

    def __init__(self, metadata: FrameMetadata, payload: memoryview) -> None:
        self.metadata = metadata
        self.payload = payload
        self._closed = False

    def __enter__(self) -> FrameView:
        if self._closed:
            raise RuntimeError("frame view is closed")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        """Release the exported view; repeated close calls are harmless."""
        if not self._closed:
            self.payload.release()
            self._closed = True

    def to_bytes(self) -> bytes:
        """Make an explicit owned copy when the caller needs one."""
        if self._closed:
            raise RuntimeError("frame view is closed")
        return bytes(self.payload)


def _byte_view(value: object) -> memoryview:
    """Return a contiguous one-byte view or raise a stable validation error."""
    try:
        original = memoryview(value)
    except TypeError as error:
        raise TypeError("value must support the buffer protocol") from error

    if not original.c_contiguous:
        original.release()
        raise ValueError("buffer must be C-contiguous")
    if original.format == "B" and original.itemsize == 1:
        return original

    try:
        converted = original.cast("B")
    except (TypeError, ValueError) as error:
        original.release()
        raise ValueError("buffer cannot be viewed as bytes") from error
    original.release()
    return converted


def _checked_u32(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if not 0 <= value <= MAX_U32:
        raise ValueError(f"{name} must be between 0 and {MAX_U32}")
    return value


def encode_frame_into(
    target: object,
    payload: object,
    *,
    sequence: int,
) -> FrameMetadata:
    """Copy one payload into writable storage and publish its header last."""
    checked_sequence = _checked_u32("sequence", sequence)
    destination = _byte_view(target)
    source: memoryview | None = None
    try:
        if destination.readonly:
            raise TypeError("target buffer must be writable")
        source = _byte_view(payload)
        length = source.nbytes
        if length > MAX_U32:
            raise ValueError("payload is too large for the frame format")
        required = HEADER.size + length
        if required > destination.nbytes:
            raise ValueError(
                f"target needs {required} bytes but has {destination.nbytes}"
            )

        # Copy the bulk bytes first. The small header is the publication record.
        destination[HEADER.size:required] = source
        checksum = zlib.crc32(source) & MAX_U32
        HEADER.pack_into(
            destination,
            0,
            MAGIC,
            VERSION,
            0,  # flags
            0,  # reserved
            checked_sequence,
            length,
            checksum,
        )
        return FrameMetadata(checked_sequence, length, checksum)
    finally:
        if source is not None:
            source.release()
        destination.release()


def decode_frame_view(source: object) -> FrameView:
    """Validate a frame and return a zero-copy view of its payload."""
    region = _byte_view(source)
    payload_view: memoryview | None = None
    try:
        if region.nbytes < HEADER.size:
            raise ValueError("region is smaller than the frame header")

        magic, version, flags, reserved, sequence, length, checksum = (
            HEADER.unpack_from(region)
        )
        if magic != MAGIC:
            raise ValueError("invalid frame magic")
        if version != VERSION:
            raise ValueError(f"unsupported frame version: {version}")
        if flags != 0 or reserved != 0:
            raise ValueError("unsupported frame flags or reserved bits")

        end = HEADER.size + length
        if end > region.nbytes:
            raise ValueError("declared payload exceeds the shared region")
        payload_view = region[HEADER.size:end]
        actual_checksum = zlib.crc32(payload_view) & MAX_U32
        if actual_checksum != checksum:
            raise ValueError("payload checksum mismatch")

        metadata = FrameMetadata(sequence, length, checksum)
        result = FrameView(metadata, payload_view)
        payload_view = None  # FrameView now owns this exported view.
        return result
    finally:
        if payload_view is not None:
            payload_view.release()
        region.release()


class SharedFrame:
    """Own or attach to one named shared-memory frame."""

    __slots__ = ("_memory", "_owner", "_closed")

    def __init__(self, memory: shared_memory.SharedMemory, *, owner: bool) -> None:
        self._memory = memory
        self._owner = owner
        self._closed = False

    @classmethod
    def create(cls, capacity: int) -> SharedFrame:
        if isinstance(capacity, bool) or not isinstance(capacity, int):
            raise TypeError("capacity must be an integer")
        if capacity < HEADER.size:
            raise ValueError(f"capacity must be at least {HEADER.size}")
        memory = shared_memory.SharedMemory(create=True, size=capacity)
        return cls(memory, owner=True)

    @classmethod
    def attach(cls, name: str) -> SharedFrame:
        if not isinstance(name, str) or not name:
            raise ValueError("name must be a non-empty string")
        return cls(shared_memory.SharedMemory(name=name, create=False), owner=False)

    @property
    def name(self) -> str:
        if self._closed:
            raise RuntimeError("shared frame is closed")
        return self._memory.name

    @property
    def capacity(self) -> int:
        if self._closed:
            raise RuntimeError("shared frame is closed")
        return self._memory.size

    def write(self, payload: object, *, sequence: int) -> FrameMetadata:
        if self._closed:
            raise RuntimeError("shared frame is closed")
        return encode_frame_into(self._memory.buf, payload, sequence=sequence)

    def read_view(self) -> FrameView:
        if self._closed:
            raise RuntimeError("shared frame is closed")
        return decode_frame_view(self._memory.buf)

    def __enter__(self) -> SharedFrame:
        if self._closed:
            raise RuntimeError("shared frame is closed")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        """Close this handle and unlink only when this instance is the owner."""
        if self._closed:
            return
        # close() deliberately happens before unlink(). If an exported view still
        # exists, BufferError leaves the wrapper open so the caller can release the
        # view and retry instead of silently leaking a live mapping.
        self._memory.close()
        self._closed = True
        if self._owner:
            try:
                self._memory.unlink()
            except FileNotFoundError:
                pass


def mmap_round_trip(payload: bytes, *, sequence: int = 1) -> bytes:
    """Write and read a framed payload through a temporary file-backed mmap."""
    if not isinstance(payload, bytes):
        raise TypeError("payload must be bytes")
    total_size = HEADER.size + len(payload)

    with tempfile.TemporaryDirectory(prefix="python-day-59-") as directory:
        path = Path(directory) / "frame.bin"
        with path.open("w+b") as file:
            file.truncate(total_size)
            with mmap.mmap(
                file.fileno(),
                total_size,
                access=mmap.ACCESS_WRITE,
            ) as mapped:
                encode_frame_into(mapped, payload, sequence=sequence)
                mapped.flush()

        with path.open("rb") as file:
            with mmap.mmap(
                file.fileno(),
                0,
                access=mmap.ACCESS_READ,
            ) as mapped:
                with decode_frame_view(mapped) as frame:
                    if frame.metadata.sequence != sequence:
                        raise RuntimeError("unexpected mapped-frame sequence")
                    return frame.to_bytes()


def _digest_worker(
    name: str,
    send_connection: object,
) -> None:
    """Attach in a child, hash the shared payload, and send only metadata."""
    segment: SharedFrame | None = None
    try:
        segment = SharedFrame.attach(name)
        with segment.read_view() as frame:
            digest = hashlib.sha256(frame.payload).hexdigest()
            message = (
                "ok",
                frame.metadata.sequence,
                frame.metadata.length,
                digest,
            )
        send_connection.send(message)  # type: ignore[attr-defined]
    except BaseException as error:
        send_connection.send(  # type: ignore[attr-defined]
            ("error", type(error).__name__, str(error))
        )
    finally:
        try:
            send_connection.close()  # type: ignore[attr-defined]
        finally:
            if segment is not None:
                segment.close()


def shared_memory_digest(
    payload: bytes,
    *,
    sequence: int = 1,
    timeout: float = 5.0,
    start_method: str = "spawn",
) -> tuple[FrameMetadata, str]:
    """Hash shared bytes in a supervised process without piping the payload."""
    if not isinstance(payload, bytes):
        raise TypeError("payload must be bytes")
    if not isinstance(timeout, (int, float)) or isinstance(timeout, bool):
        raise TypeError("timeout must be a number")
    if timeout <= 0:
        raise ValueError("timeout must be positive")
    if start_method not in mp.get_all_start_methods():
        raise ValueError(f"unsupported start method: {start_method}")

    segment = SharedFrame.create(HEADER.size + len(payload))
    process: mp.Process | None = None
    receive_connection = None
    send_connection = None
    try:
        metadata = segment.write(payload, sequence=sequence)
        context = mp.get_context(start_method)
        receive_connection, send_connection = context.Pipe(duplex=False)
        process = context.Process(
            target=_digest_worker,
            args=(segment.name, send_connection),
            name="day-59-digest-worker",
        )
        process.start()
        send_connection.close()
        send_connection = None

        if not receive_connection.poll(timeout):
            process.terminate()
            process.join(timeout)
            raise TimeoutError("shared-memory worker timed out")
        message = receive_connection.recv()
        process.join(timeout)
        if process.is_alive():
            process.terminate()
            process.join(timeout)
            raise TimeoutError("shared-memory worker did not exit")
        if process.exitcode != 0:
            raise RuntimeError(
                f"shared-memory worker exited with code {process.exitcode}"
            )
        if not isinstance(message, tuple) or not message:
            raise RuntimeError("worker returned an invalid control message")
        if message[0] == "error":
            _, error_type, detail = message
            raise RuntimeError(f"worker {error_type}: {detail}")
        _, returned_sequence, returned_length, digest = message
        if (returned_sequence, returned_length) != (
            metadata.sequence,
            metadata.length,
        ):
            raise RuntimeError("worker metadata did not match the published frame")
        return metadata, digest
    finally:
        if send_connection is not None:
            send_connection.close()
        if receive_connection is not None:
            receive_connection.close()
        if process is not None and process.is_alive():
            process.terminate()
            process.join(timeout)
        segment.close()


def run_self_checks() -> None:
    """Exercise format validation, views, mmap, and shared-memory ownership."""
    storage = bytearray(HEADER.size + 12)
    metadata = encode_frame_into(storage, b"zero-copy", sequence=59)
    assert metadata.length == 9

    with decode_frame_view(storage) as frame:
        assert frame.metadata == metadata
        assert isinstance(frame.payload, memoryview)
        assert frame.payload.tobytes() == b"zero-copy"
    try:
        frame.to_bytes()
    except RuntimeError:
        pass
    else:
        raise AssertionError("a released frame view must not be readable")

    empty = bytearray(HEADER.size)
    encode_frame_into(empty, b"", sequence=0)
    with decode_frame_view(empty) as frame:
        assert frame.payload.nbytes == 0

    try:
        encode_frame_into(bytearray(HEADER.size), b"x", sequence=1)
    except ValueError:
        pass
    else:
        raise AssertionError("capacity checks must reject oversized payloads")

    try:
        encode_frame_into(bytes(HEADER.size), b"", sequence=1)
    except TypeError:
        pass
    else:
        raise AssertionError("read-only destinations must be rejected")

    corrupted = bytearray(storage)
    corrupted[HEADER.size] ^= 0xFF
    try:
        decode_frame_view(corrupted)
    except ValueError as error:
        assert "checksum" in str(error)
    else:
        raise AssertionError("corrupted payloads must be rejected")

    truncated = storage[: HEADER.size + 2]
    try:
        decode_frame_view(truncated)
    except ValueError:
        pass
    else:
        raise AssertionError("truncated frames must be rejected")

    assert mmap_round_trip(b"mapped bytes", sequence=8) == b"mapped bytes"

    # Some containers disable POSIX shared memory. That is an environment policy,
    # not a framing failure, so the portable mmap checks still remain meaningful.
    try:
        with SharedFrame.create(HEADER.size + 16) as owner:
            owner.write(b"named region", sequence=7)
            with SharedFrame.attach(owner.name) as peer:
                with peer.read_view() as frame:
                    assert frame.metadata.sequence == 7
                    assert frame.payload.tobytes() == b"named region"
    except PermissionError:
        pass


def demo() -> None:
    """Print deterministic examples of mapped and cross-process data flow."""
    payload = b"Python shared memory" * 1_000
    mapped = mmap_round_trip(payload, sequence=59)
    print("mmap round trip:", len(mapped), "bytes")

    try:
        metadata, digest = shared_memory_digest(payload, sequence=59)
    except PermissionError as error:
        print("named shared memory unavailable:", error)
    else:
        print("shared frame:", metadata)
        print("worker SHA-256:", digest)
        print("digest verified:", digest == hashlib.sha256(payload).hexdigest())


# Practice exercises
# ------------------
# 1. Add a maximum_payload argument to decode_frame_view and reject a declared
#    length before slicing. Test zero, the exact limit, and one byte over.
# 2. Store several fixed-capacity slots in one mmap. Validate every offset with
#    offset <= total_size - slot_size so integer arithmetic cannot escape the map.
# 3. Add a Lock passed through the control plane and support multiple writers.
#    Explain why the CRC alone cannot prevent two valid writes from interleaving.
# 4. Replace the one-shot worker with a reusable worker. Send only commands and
#    slot identifiers through a queue; keep bulk payloads in shared slots.
# 5. Benchmark bytes(frame.payload), frame.payload.tobytes(), and hashing the view
#    directly. Use warmups, many samples, and payload sizes from 1 KiB to 100 MiB.

# Solutions / clear guidance
# --------------------------
# 1. Validate maximum_payload as a non-negative integer. Compare length immediately
#    after unpacking the header and before computing end or making a slice.
# 2. Give each slot a header and payload capacity. Centralize checked offset math,
#    reject overlaps, and return a context-managed FrameView for one slot only.
# 3. Hold one inter-process lock across payload write and header publication. Readers
#    must use the same protocol. A CRC detects mismatch after the race; it does not
#    make the operation atomic or tell which writer won.
# 4. Preallocate bounded slots and model their states: FREE, WRITING, READY, READING.
#    Put tiny state transitions on the queue. Include generation numbers so a late
#    acknowledgement cannot free a slot that has already been reused.
# 5. Report distributions rather than one timing. Confirm results are consumed so
#    work is not optimized away. Track peak memory as well as elapsed time, and
#    explain exactly where each candidate copies.

# Expert challenge / mini-project
# --------------------------------
# Build a production-oriented shared-memory image pipeline:
#
# * Define a versioned frame for width, height, channels, pixel format, stride,
#   payload length, generation, and checksum. Reject impossible dimensions before
#   multiplication and enforce a configured byte limit.
# * Preallocate a bounded ring of slots. Use explicit slot states, generation
#   counters, backpressure, and a synchronization primitive with documented
#   happens-before behavior.
# * Keep commands, acknowledgements, errors, and heartbeats on a small control
#   channel. Never serialize the image through that channel.
# * Supervise workers with startup deadlines, per-job deadlines, clean shutdown,
#   crash detection, and reclamation rules for abandoned slots.
# * Make one process the unlink authority. Handle normal shutdown, repeated close,
#   partial startup, worker crashes, and stale names. Document resource-tracker
#   behavior for every supported Python version and operating system.
# * Treat workers as untrusted if they process hostile files: validate in both
#   processes, apply OS resource limits, drop privileges where available, and do
#   not use predictable shared-memory names as access control.
# * Test empty and maximum frames, corrupt headers, torn writes, generation wrap,
#   slow readers, crashed writers, full rings, timeout recovery, and cleanup.
# * Benchmark throughput, p50/p95/p99 latency, CPU time, copy count, and peak RSS
#   against Queue-based bytes transfer. Keep zero-copy only where measurements
#   justify its lifetime and synchronization complexity.
#
# A strong solution makes ownership and state transitions auditable, bounds every
# length and offset, releases views before closing storage, contains worker failure,
# and proves with tests and measurements that shared memory improves the workload.


if __name__ == "__main__":
    mp.freeze_support()
    run_self_checks()
    demo()
