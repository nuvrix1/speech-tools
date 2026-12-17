"""Durable per-file batch resume; journal inspection never loads ASR models."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import tempfile
import threading
from typing import Any, Iterator


class JournalError(RuntimeError):
    pass


class InputChangedError(JournalError):
    pass


@dataclass(frozen=True)
class BatchTicket:
    audio_path: Path
    input_sha256: str
    input_stat: tuple[int, ...]
    request: dict[str, Any]
    request_sha256: str
    key: str


@dataclass(frozen=True)
class CachedOutputs:
    txt_path: Path
    srt_path: Path | None


_LOCKS: dict[Path, threading.RLock] = {}
_LOCKS_GUARD = threading.Lock()


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _stat(path: Path) -> tuple[int, ...]:
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino, stat.st_dev


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_folder(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def discover_media(folder: str | Path) -> list[Path]:
    from output_utils import MEDIA_EXTENSIONS

    root = normalize_folder(folder)
    if not root.is_dir():
        raise ValueError(f"Media folder does not exist: {root}")
    return sorted(path for path in root.iterdir() if path.is_file() and path.suffix.lower() in MEDIA_EXTENSIONS)


def _cache_revision(model_id: str) -> str | None:
    if os.getenv("HF_HUB_CACHE"):
        root = Path(os.environ["HF_HUB_CACHE"])
    elif os.getenv("HF_HOME"):
        root = Path(os.environ["HF_HOME"]) / "hub"
    else:
        root = Path(os.getenv("XDG_CACHE_HOME", str(Path.home() / ".cache"))) / "huggingface" / "hub"
    ref = root / ("models--" + model_id.replace("/", "--")) / "refs" / "main"
    try:
        commit = ref.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return commit if re.fullmatch(r"[0-9a-fA-F]{40}", commit) else None


def _loaded_revision(model: Any) -> str | None:
    # Original Qwen, native HF, graph wrapper and forced aligner expose configs
    # at different depths. Prefer the commit of the actual loaded instance.
    queue = [model]
    seen: set[int] = set()
    while queue:
        current = queue.pop(0)
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        config = getattr(current, "config", None)
        commit = getattr(config, "_commit_hash", None)
        if isinstance(commit, str) and re.fullmatch(r"[0-9a-fA-F]{40}", commit):
            return commit
        for name in ("official_model", "model", "thinker"):
            candidate = getattr(current, name, None)
            if candidate is not None:
                queue.append(candidate)
    return None


def _immutable_revision(value: Any) -> str | None:
    return value if isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{40}|[0-9a-fA-F]{64}", value) else None


def build_batch_request(
    config: Any, model_label: str, language: str, timestamps: bool = True,
    context: str = "", speech_filter: bool | None = None, *,
    model_revision: str | None = None, aligner_revision: str | None = None,
    engine: Any = None,
) -> dict[str, Any]:
    """Describe all output-affecting settings without storing the context text.

    Unknown model revisions disable resume. Call again after inference to capture
    newly downloaded revisions or the commit of the actual loaded model.
    """
    from asr_backend import ALIGNER_ID, MODEL_IDS
    from language import valid_language

    if model_label not in MODEL_IDS or not valid_language(language):
        raise ValueError("Unknown batch model or language")
    if not is_dataclass(config):
        raise ValueError("Batch resume requires an ASRConfig dataclass")
    values = asdict(config)
    if speech_filter is not None:
        values["speech_filter"] = "silero" if speech_filter else "off"
    model_id = MODEL_IDS[model_label]
    backend = ("faster-whisper" if model_id.startswith("Systran/") else
               "onnx" if model_id.startswith(("csukuang/", "csukuangfj2/")) else values["backend"])
    if backend == "native" and model_id.startswith("Qwen/"):
        model_id += "-hf"
    aligner_id = (ALIGNER_ID + ("-hf" if backend == "native" else "")) if timestamps and backend not in {"faster-whisper", "onnx"} else None
    loaded_matches = engine is not None and getattr(engine, "loaded_model", None) == model_label
    pinned_revision = None
    if backend == "onnx":
        # This optional CPU loader requests one immutable snapshot explicitly;
        # reading its constants imports no model, Sherpa runtime, or Torch.
        try:
            import onnx_backend
            if model_id == onnx_backend.ONNX_MODEL_ID:
                pinned_revision = _immutable_revision(getattr(onnx_backend, "MODEL_REVISION", onnx_backend.ONNX_REVISION))
        except ImportError:
            pass
    reported_revision = None
    if loaded_matches and callable(getattr(engine, "status", None)):
        reported_revision = _immutable_revision(engine.status().get("model_revision"))
    recognizer_commit = (_immutable_revision(model_revision) or
                         (_loaded_revision(getattr(engine, "_model", None)) if loaded_matches else None) or
                         reported_revision or pinned_revision or _cache_revision(model_id))
    aligner_commit = _immutable_revision(aligner_revision) or (_loaded_revision(getattr(engine, "_aligner", None)) if loaded_matches else None) or (_cache_revision(aligner_id) if aligner_id else None)
    packages = {}
    for package in ("torch", "qwen-asr", "faster-qwen-asr", "transformers", "faster-whisper", "ctranslate2", "silero-vad", "soundfile", "numpy", "sherpa-onnx"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    root = Path(__file__).parent
    sources = {name: file_sha256(root / name) for name in (
        "asr_backend.py", "audio_pipeline.py", "graph_runtime.py", "gpu_features.py",
        "language.py", "speech_activity.py", "subtitle_alignment.py", "long_audio.py", "review_flags.py", "onnx_backend.py", "output_utils.py", "batch_runner.py",
    ) if (root / name).is_file()}
    return {
        "model": {"id": model_id, "revision": recognizer_commit},
        "aligner": {"id": aligner_id, "revision": aligner_commit},
        "config": values, "effective_backend": backend, "language": language, "timestamps": bool(timestamps),
        "context_sha256": hashlib.sha256((context or "").encode("utf-8")).hexdigest(),
        "packages": packages, "sources_sha256": sources,
        "cacheable": bool(recognizer_commit and (not aligner_id or aligner_commit)),
    }


class BatchJournal:
    """A small atomic JSON checkpoint, serialized across processes.

    Exports must be direct children of output_directory. Existing artifacts are
    never overwritten. Corrupt journals raise a warning-worthy error rather
    than authorizing a skip; callers may continue transcription without resume.
    """

    def __init__(self, output_directory: str | Path, journal_path: str | Path | None = None) -> None:
        self.output_directory = Path(output_directory).expanduser().resolve()
        self.journal_path = (Path(journal_path).expanduser().resolve() if journal_path is not None
                             else self.output_directory / ".stt-jobs.json")
        if not self.output_directory.is_dir() or not self.journal_path.parent.is_dir():
            raise JournalError("Journal/output directory does not exist")
        with _LOCKS_GUARD:
            self._lock = _LOCKS.setdefault(self.journal_path, threading.RLock())

    @contextmanager
    def _transaction(self) -> Iterator[None]:
        # Use an advisory lock and atomic replacement for concurrent clients.
        import fcntl

        with self._lock:
            try:
                with (self.journal_path.with_name(self.journal_path.name + ".lock")).open("a+b") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    try:
                        yield
                    finally:
                        fcntl.flock(lock, fcntl.LOCK_UN)
            except OSError as exc:
                raise JournalError(f"Cannot access batch journal: {exc}") from exc

    def _read(self) -> dict[str, Any]:
        if not self.journal_path.exists():
            return {"schema_version": 1, "records": {}}
        try:
            payload = json.loads(self.journal_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise JournalError(f"Cannot read batch journal: {exc}") from exc
        if not isinstance(payload, dict) or payload.get("schema_version") != 1 or not isinstance(payload.get("records"), dict):
            raise JournalError("Unsupported or malformed batch journal")
        return payload

    def _write(self, payload: dict[str, Any]) -> None:
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.journal_path.parent,
                                             prefix=self.journal_path.name + ".", suffix=".tmp", delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(_canonical(payload) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.journal_path)
            temporary = None
            descriptor = os.open(self.journal_path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        except (OSError, ValueError) as exc:
            raise JournalError(f"Cannot save batch journal: {exc}") from exc
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def prepare(self, audio_path: str | Path, request: dict[str, Any]) -> BatchTicket:
        path = Path(audio_path).expanduser().resolve()
        if not path.is_file():
            raise JournalError(f"Audio file does not exist: {path}")
        try:
            before = _stat(path)
            content = file_sha256(path)
            if _stat(path) != before:
                raise InputChangedError(f"Audio changed while fingerprinting: {path.name}")
            # Snapshot caller-owned nested data so later config mutations cannot
            # accidentally alter the meaning of an existing ticket.
            request = json.loads(_canonical(request))
            request_hash = _digest(request)
            key = _digest({"audio_path": str(path), "input_sha256": content, "request_sha256": request_hash})
        except (OSError, ValueError, TypeError) as exc:
            raise JournalError(f"Cannot fingerprint batch input: {exc}") from exc
        return BatchTicket(path, content, before, request, request_hash, key)

    def _artifact(self, artifact: Any, extension: str) -> Path | None:
        if not isinstance(artifact, dict) or not isinstance(artifact.get("name"), str):
            return None
        name = artifact["name"]
        if Path(name).name != name or Path(name).suffix != extension or name in {".", ".."}:
            return None
        path = self.output_directory / name
        if path.is_symlink() or not path.is_file() or path.resolve().parent != self.output_directory:
            return None
        try:
            before = _stat(path)
            if file_sha256(path) != artifact.get("sha256") or _stat(path) != before:
                return None
        except OSError:
            return None
        return path

    def lookup(self, ticket: BatchTicket) -> CachedOutputs | None:
        if _digest(ticket.request) != ticket.request_sha256:
            raise JournalError("Batch ticket request was modified after fingerprinting")
        if ticket.request.get("cacheable") is False:
            return None
        if _stat(ticket.audio_path) != ticket.input_stat:
            raise InputChangedError(f"Audio changed after fingerprinting: {ticket.audio_path.name}")
        with self._transaction():
            entry = self._read()["records"].get(ticket.key)
            if not isinstance(entry, dict) or entry.get("input_sha256") != ticket.input_sha256 or entry.get("request_sha256") != ticket.request_sha256:
                return None
            txt = self._artifact(entry.get("txt"), ".txt")
            srt_record = entry.get("srt")
            srt = self._artifact(srt_record, ".srt") if srt_record is not None else None
            if txt is None or (srt_record is not None and srt is None):
                return None
            if srt is not None and srt.stem != txt.stem:
                return None
            return CachedOutputs(txt, srt)

    def record_success(self, ticket: BatchTicket, txt_path: str | Path, srt_path: str | Path | None,
                       *, request: dict[str, Any] | None = None) -> CachedOutputs:
        if _stat(ticket.audio_path) != ticket.input_stat:
            raise InputChangedError(f"Audio changed during transcription; result not checkpointed: {ticket.audio_path.name}")
        # Verify full contents again: restored timestamps or same-size edits
        # must not checkpoint a transcript against the wrong input bytes.
        if file_sha256(ticket.audio_path) != ticket.input_sha256 or _stat(ticket.audio_path) != ticket.input_stat:
            raise InputChangedError(f"Audio content changed during transcription: {ticket.audio_path.name}")
        if _digest(ticket.request) != ticket.request_sha256:
            raise JournalError("Batch ticket request was modified after fingerprinting")
        if request is not None:
            current = json.loads(_canonical(request))
            request_hash = _digest(current)
            ticket = BatchTicket(ticket.audio_path, ticket.input_sha256, ticket.input_stat, current, request_hash,
                                 _digest({"audio_path": str(ticket.audio_path), "input_sha256": ticket.input_sha256,
                                          "request_sha256": request_hash}))
        txt = Path(txt_path).expanduser().absolute()
        srt = Path(srt_path).expanduser().absolute() if srt_path is not None else None
        records = []
        for path, extension in ((txt, ".txt"), (srt, ".srt")):
            if path is None:
                records.append(None)
                continue
            if path.is_symlink() or not path.is_file() or path.resolve().parent != self.output_directory or path.suffix != extension:
                raise JournalError("Checkpoint artifacts must be direct output-directory files with matching extensions")
            before = _stat(path)
            digest = file_sha256(path)
            if _stat(path) != before:
                raise JournalError("Output changed while checkpointing")
            records.append({"name": path.name, "sha256": digest})
        if srt is not None and srt.stem != txt.stem:
            raise JournalError("TXT/SRT output filenames must match")
        if ticket.request.get("cacheable") is False:
            raise JournalError("Model revisions are unresolved; outputs saved without a resume checkpoint")
        entry = {"input_sha256": ticket.input_sha256, "request_sha256": ticket.request_sha256,
                 "request": ticket.request, "txt": records[0], "srt": records[1],
                 "completed_at": datetime.now(timezone.utc).isoformat()}
        with self._transaction():
            payload = self._read()
            payload["records"][ticket.key] = entry
            self._write(payload)
        return CachedOutputs(txt.resolve(), srt.resolve() if srt is not None else None)
