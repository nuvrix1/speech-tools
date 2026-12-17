"""Transcribe a local folder with validated per-file resume and lazy model loading."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import shutil
import sys

from asr_backend import ASRConfig, ASREngine, DEFAULT_MODEL, MODEL_IDS
from batch_runner import BatchJournal, JournalError, build_batch_request, discover_media, normalize_folder
from asr_backend import resolve_model
from output_utils import write_transcription_outputs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=normalize_folder)
    parser.add_argument("--output-directory", type=normalize_folder)
    parser.add_argument("--journal", type=Path)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Model label or supported Hugging Face ID")
    parser.add_argument("--language", default="auto", help="auto or a model-specific language name or code")
    parser.add_argument("--timestamps", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--context", default="")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry-run", action="store_true", help="Check files and cache without loading models")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "cuda:0"))
    parser.add_argument("--backend", choices=("graph", "qwen", "native", "onnx", "faster-whisper"))
    parser.add_argument("--speech-filter", choices=("off", "silero"))
    parser.add_argument("--beam-size", type=int)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--audio-decoder", choices=("auto", "ffmpeg"))
    parser.add_argument("--cpu-memory-profile", choices=("standard", "release-arena"))
    parser.add_argument("--onnx-cache-tokens", type=int)
    parser.add_argument("--onnx-new-tokens", type=int)
    parser.add_argument("--boundary-overlap", type=float)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--min-free-mib", type=int, default=0)
    parser.add_argument("--max-gpu-utilization", type=int, default=100)
    return parser


def _gpu_preflight(config: ASRConfig, model_label: str, min_free: int, max_utilization: int) -> dict:
    if config.device == "cpu" or config.backend == "onnx" or "ONNX" in model_label:
        return {"status": "skipped", "reason": "cpu"}
    if config.device == "auto" and shutil.which("nvidia-smi") is None:
        return {"status": "skipped", "reason": "no_nvidia_smi"}
    from gpu_guard import require_gpu_capacity
    return {"status": "ok", "snapshot": require_gpu_capacity(min_free, max_utilization)}


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    engine = None
    exit_code = 0
    try:
        model = resolve_model(args.model, MODEL_IDS)
        values = asdict(ASRConfig.from_env())
        for field, value in (("device", args.device), ("backend", args.backend),
                             ("speech_filter", args.speech_filter), ("beam_size", args.beam_size),
                             ("cpu_threads", args.threads), ("audio_decoder", args.audio_decoder),
                             ("cpu_memory_profile", args.cpu_memory_profile),
                             ("onnx_max_total_len", args.onnx_cache_tokens),
                             ("onnx_max_new_tokens", args.onnx_new_tokens),
                             ("boundary_overlap_seconds", args.boundary_overlap)):
            if value is not None:
                values[field] = value
        if args.offline:
            values["local_files_only"] = True
        config = ASRConfig(**values)
        if config.device == "auto" and shutil.which("nvidia-smi") is None:
            config = replace(config, device="cpu")
        media = discover_media(args.folder)
        if not media:
            raise ValueError("No supported media files in folder")
        output_directory = args.output_directory or args.folder
        if args.dry_run and not output_directory.is_dir():
            journal = None
        else:
            output_directory.mkdir(parents=True, exist_ok=True)
            journal = None
            if args.resume:
                try:
                    journal = BatchJournal(output_directory, args.journal)
                except (JournalError, OSError) as exc:
                    print(f"Resume unavailable; transcription will continue: {exc}", file=sys.stderr)
        completed = skipped = failed = 0
        for audio in media:
            request = build_batch_request(config, model, args.language, args.timestamps,
                                          args.context, engine=engine)
            ticket = cached = None
            if journal is not None:
                try:
                    ticket = journal.prepare(audio, request)
                    cached = journal.lookup(ticket)
                except (JournalError, OSError) as exc:
                    print(f"Resume unavailable for {audio.name}: {exc}", file=sys.stderr)
            if cached is not None:
                skipped += 1
                print(json.dumps({"audio": str(audio), "status": "cached", "txt": str(cached.txt_path),
                                  "srt": str(cached.srt_path) if cached.srt_path else None}, ensure_ascii=False))
                continue
            if args.dry_run:
                print(json.dumps({"audio": str(audio), "status": "pending", "cacheable": request["cacheable"]}, ensure_ascii=False))
                continue
            try:
                if engine is None:
                    snapshot = _gpu_preflight(config, model, args.min_free_mib, args.max_gpu_utilization)
                    print(json.dumps({"gpu_preflight": snapshot}, ensure_ascii=False))
                    engine = ASREngine(config)
                result = engine.transcribe(str(audio), model, args.language,
                                           timestamps=args.timestamps, context=args.context)
                txt, srt = write_transcription_outputs(result, output_directory, audio.stem,
                                                       source_name=audio.name, timestamps=args.timestamps)
                if journal is not None and ticket is not None:
                    try:
                        actual_request = build_batch_request(config, model, args.language, args.timestamps,
                                                             args.context, engine=engine)
                        journal.record_success(ticket, txt, srt, request=actual_request)
                    except (JournalError, OSError) as exc:
                        print(f"Outputs saved without resume checkpoint: {exc}", file=sys.stderr)
                completed += 1
                print(json.dumps({"audio": str(audio), "status": "completed", "txt": str(txt),
                                  "srt": str(srt) if srt else None,
                                  "seconds": result.elapsed_seconds, "warnings": list(result.warnings)}, ensure_ascii=False))
            except Exception as exc:
                failed += 1
                print(json.dumps({"audio": str(audio), "status": "failed", "error": str(exc)}, ensure_ascii=False))
                # A denied GPU preflight is a batch-wide capacity failure.
                if engine is None:
                    break
        print(json.dumps({"completed": completed, "cached": skipped, "failed": failed,
                          "pending": len(media) - completed - skipped - failed,
                          "total": len(media), "dry_run": args.dry_run}, ensure_ascii=False))
        exit_code = 1 if failed else 0
    except (ValueError, OSError, JournalError) as exc:
        print(str(exc), file=sys.stderr)
        exit_code = 1
    finally:
        if engine is not None:
            try:
                engine.close()
            except Exception as exc:
                print(f"Model cleanup failed: {exc}", file=sys.stderr)
                exit_code = 1
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
