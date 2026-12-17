#!/usr/bin/env python3
"""Separate a recording into WAV stems via audio-separator."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = "vocals_mel_band_roformer.ckpt"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def duration(path: Path) -> float:
    result = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                             "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
                            check=True, capture_output=True, text=True)
    return float(result.stdout.strip())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="?", help="Full song or other mixed audio")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output/stems")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Two-stem Roformer checkpoint filename")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "separation-models")
    parser.add_argument("--separator", type=Path, default=ROOT / ".separator-venv/bin/audio-separator")
    parser.add_argument("--cpu", action="store_true", help="Run without CUDA or autocast")
    parser.add_argument("--segment-size", type=int, default=512, help="Roformer context in frames")
    parser.add_argument("--step-seconds", type=int, default=2, help="Roformer step in seconds")
    parser.add_argument("--download-only", action="store_true", help="Download checkpoint/config without inference")
    args = parser.parse_args()
    executable = args.separator.expanduser().resolve()
    if not executable.is_file():
        parser.error("Separator environment is missing. See the optional setup in README.md.")
    if args.segment_size < 64 or args.step_seconds < 1:
        parser.error("Use --segment-size >=64 and --step-seconds >=1.")
    model_dir = args.model_dir.expanduser().resolve()
    model_dir.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["AUDIO_SEPARATOR_MODEL_DIR"] = str(model_dir)
    if args.cpu or args.download_only:
        environment["CUDA_VISIBLE_DEVICES"] = ""
    command = [str(executable), "-m", args.model, "--model_file_dir", str(model_dir)]
    if args.download_only:
        subprocess.run(command + ["--download_model_only"], env=environment, check=True)
        return
    if args.input is None:
        parser.error("Provide the input song, or use --download-only.")
    original = args.input.expanduser().resolve()
    if not original.is_file():
        parser.error(f"Input audio does not exist: {original}")
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    targets = {name: output_dir / f"{name}.wav" for name in ("vocals", "instrumental")}
    if any(path.exists() for path in targets.values()) or (output_dir / "separation.json").exists():
        parser.error("Output stems already exist; choose another --output-dir to preserve them.")
    input_duration = duration(original)
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="stems-") as temporary:
        temporary = Path(temporary)
        staged_input = temporary / "input.wav"
        # audio-separator 0.44.1 Roformer handling assumes at least one full
        # inference chunk. Right-pad very short samples and trim both outputs
        # afterward. Decode every input to float WAV to preserve separated
        # sample precision with the soundfile exporter, including MP3 inputs.
        context_seconds = 441 * (args.segment_size - 1) / 44100
        padded = input_duration < context_seconds + 0.05
        decode_command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(original)]
        if padded:
            decode_command += ["-af", "apad", "-t", str(context_seconds + 0.1)]
        decode_command += ["-ar", "44100", "-ac", "2", "-c:a", "pcm_f32le", str(staged_input)]
        subprocess.run(decode_command, check=True)
        stem_names = {"Vocals": "vocals", "Instrumental": "instrumental", "Other": "instrumental", "No Vocals": "instrumental"}
        command += [str(staged_input), "--output_dir", str(temporary), "--output_format", "WAV", "--sample_rate", "44100", "--use_soundfile",
                    "--normalization", "0.9", "--amplification", "0.0", "--mdxc_batch_size", "1",
                    "--mdxc_segment_size", str(args.segment_size), "--mdxc_override_model_segment_size",
                    "--mdxc_overlap", str(args.step_seconds), "--custom_output_names", json.dumps(stem_names)]
        if not args.cpu:
            command.append("--use_autocast")
        subprocess.run(command, env=environment, check=True)
        for name, target in targets.items():
            staged = temporary / f"{name}.wav"
            if not staged.is_file():
                raise RuntimeError(f"Expected {name} stem was not produced by {args.model}.")
            # A lossless float-WAV copy also removes the temporary right-padding.
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(staged),
                            "-t", str(input_duration), "-ar", "44100", "-ac", "2", "-c:a", "pcm_f32le", str(target)], check=True)
    metadata = {
        "schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
        "input_sha256": sha256(original), "input_duration_seconds": input_duration,
        "vocals": targets["vocals"].name, "instrumental": targets["instrumental"].name,
        "output_sha256": {name: sha256(path) for name, path in targets.items()},
        "model": Path(args.model).name, "sample_rate_hz": 44100, "channels": 2,
        "format": "WAV PCM float32",
        "cpu_requested": args.cpu, "autocast_requested": not args.cpu,
        "segment_size": args.segment_size, "roformer_step_seconds": args.step_seconds,
        "short_input_right_padded_then_trimmed": padded,
        "elapsed_seconds": time.perf_counter() - start,
        "note": "Separation estimates may retain vocal bleed or alter vocal details; listen to the stems before conversion.",
    }
    (output_dir / "separation.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: metadata[key] for key in ("vocals", "instrumental", "elapsed_seconds")}, indent=2))


if __name__ == "__main__":
    main()
