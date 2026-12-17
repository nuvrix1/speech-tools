"""GPU recording transcription with per-chunk checkpoints and live progress."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable


@dataclass(frozen=True)
class RecordingReport:
    result: Any
    txt_path: Path
    srt_path: Path | None
    report_path: Path
    checkpoint_path: Path
    completed_chunks: int
    cached_chunks: int
    source_duration_seconds: float
    total_seconds: float


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _duration_hint(path: Path) -> float | None:
    executable = shutil.which("ffprobe")
    if executable is None:
        return None
    try:
        result = subprocess.run([executable, "-v", "error", "-show_entries", "format=duration",
                                 "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
                                capture_output=True, text=True, timeout=10, check=False)
        value = float(result.stdout.strip())
        return value if result.returncode == 0 and math.isfinite(value) and value > 0 else None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def _request(engine: Any, model: str, language: str, timestamps: bool, context: str) -> dict:
    from batch_runner import build_batch_request, file_sha256

    request = build_batch_request(engine.config, model, language, timestamps, context, engine=engine)
    request["recording_runner"] = {"sample_rate": 16000, "temporary_pcm": "WAV FLOAT", "schema_version": 1}
    for name in ("recording_runner.py", "recording_checkpoint.py"):
        path = Path(__file__).parent / name
        if path.is_file():
            request["sources_sha256"][name] = file_sha256(path)
    return request


def _refresh_request(frozen: dict, current: dict, actual: dict, *, has_records: bool) -> dict:
    """Refresh resolved commits while retaining one implementation per run."""
    from recording_checkpoint import RecordingCheckpointError

    actual = json.loads(_canonical(actual))
    runtime_keys = set(frozen) | set(actual)
    for key in runtime_keys - {"model", "aligner", "cacheable"}:
        if actual.get(key) != frozen.get(key):
            raise RecordingCheckpointError(f"Recording implementation or settings changed during the run: {key}")
    for name in ("model", "aligner"):
        before, after = current.get(name) or {}, actual.get(name) or {}
        if before.get("id") != after.get("id"):
            raise RecordingCheckpointError(f"Recording {name} identity changed during the run")
        if has_records and before.get("revision") and before.get("revision") != after.get("revision"):
            raise RecordingCheckpointError(f"Loaded {name} revision changed during the recording")
    return actual


def _load_gpu(engine: Any, model: str, preflight: Callable[[], Any] | None) -> tuple[float, Any]:
    # An already loaded engine owns its allocations; a free-VRAM threshold
    # must not mistake those allocations for another program's workload.
    if engine.loaded_model == model:
        import torch
        return 0.0, torch
    if preflight is None:
        from gpu_guard import require_gpu_capacity
        preflight = require_gpu_capacity
    preflight()
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Recording transcription requires CUDA; no CPU model fallback is selected")
    preflight()
    torch.cuda.synchronize(0)
    torch.cuda.reset_peak_memory_stats(0)
    started = time.perf_counter()
    engine.load(model)
    torch.cuda.synchronize(0)
    return time.perf_counter() - started, torch


def _record_result(result: Any, start: int, end: int, elapsed: float) -> dict:
    duration = (end - start) / 16000
    segments = []
    previous_end = 0.0
    for segment in result.segments:
        if (not math.isfinite(segment.start) or not math.isfinite(segment.end)
                or segment.start < 0 or segment.end <= segment.start
                or segment.start + 1e-9 < previous_end or segment.end > duration + 1e-6):
            raise ValueError("Recording chunk returned invalid or overlapping subtitle intervals")
        segments.append({"start": segment.start, "end": segment.end, "text": segment.text})
        previous_end = segment.end
    return {"start_sample": start, "end_sample": end, "language": result.language,
            "text": result.text, "segments": segments, "warnings": list(result.warnings),
            "processed_audio_seconds": result.processed_audio_seconds,
            "transcription_seconds": elapsed}


def _validate_record(record: dict, start: int, end: int) -> None:
    if (record.get("start_sample") != start or record.get("end_sample") != end
            or not isinstance(record.get("language"), str) or not isinstance(record.get("text"), str)
            or not isinstance(record.get("segments"), list) or not isinstance(record.get("warnings"), list)
            or any(not isinstance(warning, str) for warning in record["warnings"])):
        raise ValueError("Malformed recording chunk checkpoint")
    from types import SimpleNamespace

    try:
        result = SimpleNamespace(language=record["language"], text=record["text"],
                                 segments=[SimpleNamespace(**segment) for segment in record["segments"]],
                                 warnings=record["warnings"], processed_audio_seconds=record["processed_audio_seconds"])
        seconds = record["transcription_seconds"]
        processed = record["processed_audio_seconds"]
        if (isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds < 0
                or isinstance(processed, bool) or not isinstance(processed, (int, float))
                or not math.isfinite(processed) or processed < 0):
            raise ValueError("Invalid recording checkpoint timings")
        _record_result(result, start, end, seconds)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Malformed recording chunk checkpoint") from exc


def run_recording(
    audio_path: str | Path, engine: Any, output_directory: str | Path,
    model_label: str | None = None, language_choice: str = "auto", *,
    timestamps: bool = True, context: str = "", resume: bool = True,
    progress: Callable[[dict], None] | None = None, stem: str | None = None,
    preflight: Callable[[], Any] | None = None,
) -> RecordingReport:
    """Decode once, transcribe bounded FLOAT WAV chunks, checkpoint each result.

    Models remain loaded between chunks. Resume checks decoded PCM and absolute
    sample positions in addition to source/config/model identity. Caller owns
    the engine and closes it. No completed export is produced after an error.
    """
    from asr_backend import DEFAULT_MODEL, MODEL_IDS, Segment, Transcription
    from audio_pipeline import iter_audio_chunks
    from batch_runner import normalize_folder
    from recording_checkpoint import RecordingCheckpoint, RecordingCheckpointError
    from output_utils import write_transcription_outputs

    from language import valid_language
    model = model_label or DEFAULT_MODEL
    if model not in MODEL_IDS or not valid_language(language_choice):
        raise ValueError("Unknown recording model or language")
    if engine.config.device not in {"cuda", "cuda:0"} or engine.config.backend == "onnx" or MODEL_IDS[model].startswith("csukuang"):
        raise ValueError("Recording runner requires an explicit CUDA model profile")
    if engine.config.boundary_overlap_seconds:
        raise ValueError("Recording chunk checkpointing requires boundary_overlap_seconds=0")
    source = normalize_folder(audio_path)
    if not source.is_file():
        raise FileNotFoundError(f"Recording audio does not exist: {source}")
    output = Path(output_directory).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    output_stem = stem or source.stem
    if not output_stem or Path(output_stem).name != output_stem or output_stem in {".", ".."}:
        raise ValueError("Invalid recording output stem")
    started = time.perf_counter()
    checkpoint = RecordingCheckpoint(output / f".{output_stem}.recording-checkpoint.json", source)
    request = json.loads(_canonical(_request(engine, model, language_choice, timestamps, context)))
    frozen_request = json.loads(_canonical(request))
    hint = _duration_hint(source)
    emit = progress or (lambda event: None)
    emit({"event": "started", "source": str(source), "duration_hint_seconds": hint,
          "checkpoint": str(checkpoint.checkpoint_path), "resume": resume})
    records = []
    completed = cached = 0
    duration = processed = load_seconds = measured_seconds = 0.0
    torch = None
    stream = iter_audio_chunks(str(source), engine.config.chunk_seconds, decoder=engine.config.audio_decoder)
    try:
        with tempfile.TemporaryDirectory(prefix="stt-recording-", dir=output) as directory:
            temporary = Path(directory) / "current.wav"
            for index, (audio, offset) in enumerate(stream, 1):
                request = _refresh_request(frozen_request, request,
                                           _request(engine, model, language_choice, timestamps, context),
                                           has_records=bool(records))
                start_sample = round(offset * 16000)
                end_sample = start_sample + len(audio)
                if records and start_sample != records[-1]["end_sample"]:
                    raise ValueError("Recording decoder did not preserve a contiguous source timeline")
                if not records and start_sample != 0:
                    raise ValueError("Recording decoder must begin at source sample zero")
                pcm_hash = hashlib.sha256(memoryview(audio).cast("B")).hexdigest()
                chunk_key = hashlib.sha256(_canonical({"index": index, "start_sample": start_sample,
                                                       "end_sample": end_sample, "pcm_sha256": pcm_hash}).encode()).hexdigest()
                record = checkpoint.lookup(request, chunk_key) if resume else None
                if record is not None:
                    _validate_record(record, start_sample, end_sample)
                    cached += 1
                    status = "cached"
                else:
                    emit({"event": "transcribing", "chunk": index, "source_start": start_sample / 16000,
                          "source_end": end_sample / 16000, "elapsed_seconds": time.perf_counter() - started})
                    if audio.any():
                        if torch is None:
                            seconds, torch = _load_gpu(engine, model, preflight)
                            load_seconds += seconds
                        import soundfile
                        soundfile.write(temporary, audio, 16000, subtype="FLOAT")
                        chunk_started = time.perf_counter()
                        result = engine.transcribe(str(temporary), model, language_choice,
                                                   timestamps=timestamps, context=context)
                        torch.cuda.synchronize(0)
                        elapsed = time.perf_counter() - chunk_started
                    else:
                        result = Transcription("", "", (), duration_seconds=len(audio) / 16000)
                        elapsed = 0.0
                    measured_seconds += elapsed
                    record = _record_result(result, start_sample, end_sample, elapsed)
                    _validate_record(record, start_sample, end_sample)
                    actual = _refresh_request(frozen_request, request,
                                              _request(engine, model, language_choice, timestamps, context),
                                              has_records=bool(records))
                    request = actual
                    if actual["cacheable"]:
                        checkpoint.record(actual, chunk_key, record)
                    else:
                        emit({"event": "checkpoint_unavailable", "chunk": index,
                              "reason": "model revisions unresolved; chunk cannot be reused"})
                    completed += 1
                    status = "completed"
                records.append(record)
                duration = end_sample / 16000
                processed += record["processed_audio_seconds"]
                emit({"event": "chunk", "status": status, "chunk": index,
                      "source_start": start_sample / 16000, "source_end": duration,
                      "duration_hint_seconds": hint, "completed_chunks": completed, "cached_chunks": cached,
                      "transcription_seconds": record["transcription_seconds"],
                      "elapsed_seconds": time.perf_counter() - started, "warnings": record["warnings"]})
    except BaseException as exc:
        emit({"event": "failed", "error": f"{type(exc).__name__}: {exc}",
              "completed_chunks": completed, "cached_chunks": cached, "source_end": duration,
              "checkpoint": str(checkpoint.checkpoint_path)})
        raise
    finally:
        stream.close()
    if not records:
        raise ValueError("Recording decoder produced no audio")
    request = _refresh_request(frozen_request, request,
                               _request(engine, model, language_choice, timestamps, context), has_records=True)
    checkpoint.validate_source(full=True)
    text = ""
    languages, warnings, segments = [], [], []
    from language import separator
    for record in records:
        part = record["text"].strip()
        if part:
            text += separator(text, part) + part
        for language in record["language"].split(","):
            if language and language not in languages:
                languages.append(language)
        for warning in record["warnings"]:
            if warning not in warnings:
                warnings.append(warning)
        offset = record["start_sample"] / 16000
        segments.extend(Segment(offset + segment["start"], offset + segment["end"], segment["text"])
                        for segment in record["segments"])
    from review_flags import review_transcript
    warnings = list(dict.fromkeys((*warnings, *review_transcript(text, language_choice, ",".join(languages)))))
    elapsed = time.perf_counter() - started
    result = Transcription(",".join(languages), text, tuple(segments), duration_seconds=duration,
                           elapsed_seconds=elapsed, processed_audio_seconds=processed, warnings=tuple(warnings))
    txt, srt = write_transcription_outputs(result, output, output_stem, source_name=source.name, timestamps=timestamps)
    report_path = txt.with_suffix(".json")
    memory = None
    if torch is not None:
        memory = {"scope": "PyTorch allocator on CUDA device 0",
                  "peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
                  "peak_reserved_bytes": torch.cuda.max_memory_reserved(0)}
    report = {"schema_version": 1, "status": "completed", "input": checkpoint.input_signature,
              "request": request, "reference_available": False,
              "transcript": {"language": result.language, "text": result.text,
                             "segments": [asdict(segment) for segment in result.segments],
                             "duration_seconds": result.duration_seconds,
                             "processed_audio_seconds": result.processed_audio_seconds,
                             "warnings": list(result.warnings)},
              "txt": str(txt), "srt": str(srt) if srt else None,
              "checkpoint": str(checkpoint.checkpoint_path), "chunks": len(records),
              "completed_chunks": completed, "cached_chunks": cached,
              "source_duration_seconds": duration, "processed_audio_seconds": processed,
              "load_seconds": load_seconds, "measured_transcription_seconds": measured_seconds,
              "recorded_transcription_seconds": sum(record["transcription_seconds"] for record in records),
              "total_seconds": elapsed, "real_time_factor": elapsed / duration if duration else None,
              "engine_status": engine.status(), "vram": memory, "warnings": warnings}
    import os
    from itertools import count
    for index in count(1):
        if index > 1:
            report_path = txt.with_name(f"{txt.stem}_{index}.json")
        try:
            descriptor = os.open(report_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            continue
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        break
    emit({"event": "completed", **report})
    return RecordingReport(result, txt, srt, report_path, checkpoint.checkpoint_path, completed, cached, duration, elapsed)


def main(argv: list[str] | None = None) -> int:
    from asr_backend import ASRConfig, ASREngine, DEFAULT_MODEL, MODEL_IDS
    from asr_backend import resolve_model
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--output-directory", type=Path, default=Path("results/recording"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--language", default="auto", help="auto or a model-specific language name or code")
    parser.add_argument("--backend", choices=("graph", "qwen", "native", "faster-whisper"), default="graph")
    parser.add_argument("--device", choices=("cuda", "cuda:0"), default="cuda")
    parser.add_argument("--chunk-seconds", type=float, default=30)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--beam-size", type=int, default=1)
    parser.add_argument("--context", default="")
    parser.add_argument("--speech-filter", choices=("off", "silero"), default="off")
    parser.add_argument("--timestamps", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--stem")
    parser.add_argument("--min-free-mib", type=int, default=0)
    parser.add_argument("--max-gpu-utilization", type=int, default=100)
    args = parser.parse_args(argv)
    engine = None
    try:
        model = resolve_model(args.model, MODEL_IDS)
        defaults = ASRConfig.from_env()
        config = replace(defaults, backend=args.backend, device=args.device,
                         chunk_seconds=args.chunk_seconds, cpu_threads=args.threads,
                         beam_size=args.beam_size, speech_filter=args.speech_filter,
                         boundary_overlap_seconds=0, local_files_only=args.offline or defaults.local_files_only)
        engine = ASREngine(config)
        def preflight():
            from gpu_guard import require_gpu_capacity
            return require_gpu_capacity(args.min_free_mib, args.max_gpu_utilization)
        run_recording(args.audio, engine, args.output_directory, model, args.language,
                    timestamps=args.timestamps, context=args.context, resume=args.resume, stem=args.stem,
                    preflight=preflight, progress=lambda event: print(json.dumps(event, ensure_ascii=False), flush=True))
        return 0
    except Exception as exc:
        print(json.dumps({"event": "error", "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False), flush=True)
        return 1
    finally:
        if engine is not None:
            engine.close()


if __name__ == "__main__":
    raise SystemExit(main())
