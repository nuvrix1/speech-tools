"""Durable per-chunk recording resume without importing inference libraries.

The caller owns chunk boundaries and result structure. Only immutable model
revisions authorize recording; cached JSON bodies must match their checksums.
Call ``validate_source(full=True)`` immediately before exporting final results.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import tempfile
import threading
from typing import Any, Iterator


class RecordingCheckpointError(RuntimeError):
    """The source changed or a checkpoint cannot be safely read or committed."""


_LOCKS: dict[Path, threading.RLock] = {}
_LOCKS_GUARD = threading.Lock()
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_REVISION = re.compile(r"(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})\Z")


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _snapshot(value: Any, description: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise RecordingCheckpointError(f"{description} must be a JSON dictionary")
    try:
        return json.loads(_canonical(value))
    except (ValueError, TypeError, OverflowError, RecursionError) as exc:
        raise RecordingCheckpointError(f"Invalid {description}: {exc}") from exc


def _stat(path: Path) -> tuple[int, ...]:
    value = path.stat()
    if not stat.S_ISREG(value.st_mode):
        raise RecordingCheckpointError(f"Recording source is not a regular file: {path}")
    return value.st_size, value.st_mtime_ns, value.st_ctime_ns, value.st_ino, value.st_dev


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _valid_sha256(value: Any) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _known_revisions(request: dict[str, Any]) -> bool:
    model = request.get("model")
    if not isinstance(model, dict):
        return False
    revision = model.get("revision")
    if not isinstance(revision, str) or _REVISION.fullmatch(revision) is None:
        return False
    aligner = request.get("aligner")
    if aligner is not None and not isinstance(aligner, dict):
        return False
    if isinstance(aligner, dict) and aligner.get("id"):
        revision = aligner.get("revision")
        return isinstance(revision, str) and _REVISION.fullmatch(revision) is not None
    return True


def _profile_key(source_sha256: str, request_sha256: str) -> str:
    return _digest({"source_sha256": source_sha256, "request_sha256": request_sha256})


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate checkpoint JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"Non-finite checkpoint JSON value: {value}")


class RecordingCheckpoint:
    """Atomic JSON checkpoint with merged updates across threads/processes.

    ``request`` uses the same model/aligner revision dictionaries as
    ``build_batch_request``. ``chunk_key`` is a caller-generated canonical
    string identifying the chunk boundaries and PCM bytes. A returned result
    is a fresh JSON snapshot and may be modified without changing the cache.
    """

    def __init__(self, checkpoint_path: str | Path, source_path: str | Path) -> None:
        self.checkpoint_path = Path(checkpoint_path).expanduser().resolve()
        self.source_path = Path(source_path).expanduser().resolve()
        if self.checkpoint_path == self.source_path:
            raise RecordingCheckpointError("Checkpoint path must differ from recording source")
        try:
            self._input_stat = _stat(self.source_path)
            self._source_sha256 = _file_sha256(self.source_path)
            if _stat(self.source_path) != self._input_stat:
                raise RecordingCheckpointError("Recording source changed while fingerprinting")
            self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise RecordingCheckpointError(f"Cannot fingerprint recording source: {exc}") from exc
        with _LOCKS_GUARD:
            self._lock = _LOCKS.setdefault(self.checkpoint_path, threading.RLock())
        # Detect bad existing journals immediately, even before the first hit.
        with self._transaction():
            self._read()

    @property
    def input_signature(self) -> dict[str, Any]:
        return {"path": str(self.source_path), "sha256": self._source_sha256,
                "size": self._input_stat[0]}

    def validate_source(self, full: bool = True) -> None:
        """Reject changes; full verification additionally reads all source bytes."""
        try:
            if _stat(self.source_path) != self._input_stat:
                raise RecordingCheckpointError("Recording source changed after fingerprinting")
            if full:
                digest = _file_sha256(self.source_path)
                if digest != self._source_sha256 or _stat(self.source_path) != self._input_stat:
                    raise RecordingCheckpointError("Recording source content changed after fingerprinting")
        except OSError as exc:
            raise RecordingCheckpointError(f"Cannot validate recording source: {exc}") from exc

    @contextmanager
    def _transaction(self) -> Iterator[None]:
        import fcntl

        with self._lock:
            try:
                lock_path = self.checkpoint_path.with_name(self.checkpoint_path.name + ".lock")
                descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
                with os.fdopen(descriptor, "a+b") as stream:
                    fcntl.flock(stream, fcntl.LOCK_EX)
                    try:
                        yield
                    finally:
                        fcntl.flock(stream, fcntl.LOCK_UN)
            except OSError as exc:
                raise RecordingCheckpointError(f"Cannot access recording checkpoint: {exc}") from exc

    def _read(self) -> dict[str, Any]:
        try:
            with self.checkpoint_path.open("r", encoding="utf-8") as stream:
                payload = json.load(stream, object_pairs_hook=_unique_object,
                                    parse_constant=_reject_constant)
        except FileNotFoundError:
            return {"schema_version": 1, "profiles": {}}
        except (OSError, ValueError, RecursionError) as exc:
            raise RecordingCheckpointError(f"Cannot read recording checkpoint: {exc}") from exc
        if (not isinstance(payload, dict) or type(payload.get("schema_version")) is not int
                or payload["schema_version"] != 1 or not isinstance(payload.get("profiles"), dict)):
            raise RecordingCheckpointError("Unsupported or malformed recording checkpoint schema")
        try:
            for key, profile in payload["profiles"].items():
                if not isinstance(profile, dict):
                    raise ValueError("Malformed checkpoint profile")
                signature = profile.get("input_signature")
                request = profile.get("request")
                request_sha256 = profile.get("request_sha256")
                if (not isinstance(signature, dict) or not isinstance(signature.get("path"), str)
                        or not _valid_sha256(signature.get("sha256"))
                        or type(signature.get("size")) is not int or signature["size"] < 0
                        or not isinstance(request, dict) or request.get("cacheable") is False
                        or not _known_revisions(request) or not _valid_sha256(request_sha256)
                        or _digest(request) != request_sha256
                        or key != _profile_key(signature["sha256"], request_sha256)
                        or not isinstance(profile.get("chunks"), dict)):
                    raise ValueError("Malformed checkpoint profile identity")
                for chunk_key, entry in profile["chunks"].items():
                    if (not isinstance(chunk_key, str) or not chunk_key
                            or not isinstance(entry, dict) or not isinstance(entry.get("result"), dict)
                            or not _valid_sha256(entry.get("result_sha256"))
                            or _digest(entry["result"]) != entry["result_sha256"]):
                        raise ValueError("Malformed or modified checkpoint result")
        except (ValueError, TypeError, OverflowError, RecursionError) as exc:
            raise RecordingCheckpointError(f"Invalid recording checkpoint: {exc}") from exc
        return payload

    def _write(self, payload: dict[str, Any]) -> None:
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8",
                                             dir=self.checkpoint_path.parent,
                                             prefix=self.checkpoint_path.name + ".",
                                             suffix=".tmp", delete=False) as stream:
                temporary = Path(stream.name)
                os.fchmod(stream.fileno(), 0o600)
                stream.write(_canonical(payload) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.checkpoint_path)
            temporary = None
            descriptor = os.open(self.checkpoint_path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        except (OSError, ValueError, TypeError) as exc:
            raise RecordingCheckpointError(f"Cannot save recording checkpoint: {exc}") from exc
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    @staticmethod
    def _validate_chunk_key(chunk_key: str) -> None:
        if not isinstance(chunk_key, str) or not chunk_key:
            raise RecordingCheckpointError("Chunk key must be a nonempty canonical string")

    def lookup(self, request: dict[str, Any], chunk_key: str) -> dict[str, Any] | None:
        request_snapshot = _snapshot(request, "request")
        if request_snapshot.get("cacheable") is False or not _known_revisions(request_snapshot):
            return None
        self._validate_chunk_key(chunk_key)
        self.validate_source(full=False)
        request_sha256 = _digest(request_snapshot)
        with self._transaction():
            profile = self._read()["profiles"].get(_profile_key(self._source_sha256, request_sha256))
            self.validate_source(full=False)
            if profile is None:
                return None
            if profile["input_signature"]["size"] != self._input_stat[0]:
                raise RecordingCheckpointError("Checkpoint source size does not match source fingerprint")
            entry = profile["chunks"].get(chunk_key)
            return _snapshot(entry["result"], "cached result") if entry is not None else None

    def record(self, request: dict[str, Any], chunk_key: str,
               result_record: dict[str, Any]) -> None:
        request_snapshot = _snapshot(request, "request")
        if request_snapshot.get("cacheable") is False or not _known_revisions(request_snapshot):
            raise RecordingCheckpointError("Immutable model and active aligner revisions are required for checkpointing")
        self._validate_chunk_key(chunk_key)
        result_snapshot = _snapshot(result_record, "result record")
        self.validate_source(full=False)
        request_sha256 = _digest(request_snapshot)
        key = _profile_key(self._source_sha256, request_sha256)
        with self._transaction():
            # Reload while locked so independent instances never discard chunks.
            payload = self._read()
            self.validate_source(full=False)
            profile = payload["profiles"].setdefault(key, {
                "input_signature": self.input_signature, "request": request_snapshot,
                "request_sha256": request_sha256, "chunks": {},
            })
            if profile["input_signature"]["size"] != self._input_stat[0]:
                raise RecordingCheckpointError("Checkpoint source size does not match source fingerprint")
            profile["chunks"][chunk_key] = {"result": result_snapshot,
                                            "result_sha256": _digest(result_snapshot)}
            self._write(payload)
