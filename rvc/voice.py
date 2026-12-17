#!/usr/bin/env python3
"""Convert recordings or remix vocal tracks with an explicit RVC model."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import operator
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import wave

ROOT = Path(__file__).resolve().parent
ENGINE = ROOT / "vendor/Applio"
PYTHON = ROOT / ".venv/bin/python"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def engine_env():
    env = os.environ.copy()
    env["APPLIO_CONFIG_FILE"] = str(ROOT / "config/applio.json")
    env["APPLIO_LOGS_DIR"] = str(ROOT / "logs")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    return env


def distinct_paths(paths):
    """Reject aliases before any generated audio or metadata can replace an input."""
    seen = {}
    for label, path in paths.items():
        if path is None:
            continue
        resolved = Path(path).expanduser().resolve()
        if resolved in seen:
            raise ValueError(f"{label} and {seen[resolved]} must be different files: {resolved}")
        seen[resolved] = label


def preflight_target(args):
    if not args.model:
        raise ValueError("Supply a trusted RVC model with --model")
    model = Path(args.model).expanduser().resolve()
    if model.suffix.lower() != ".pth" or not model.is_file():
        raise FileNotFoundError(f"Expected a .pth model file at {model}")
    if args.no_index:
        if args.index:
            raise ValueError("Use --index or --no-index")
        return model, None, 0.0
    index = Path(args.index).expanduser().resolve() if args.index else model.with_suffix(".index")
    if index.suffix.lower() != ".index" or not index.is_file():
        raise FileNotFoundError("Supply a matching retrieval index with --index or disable it with --no-index")
    return model, index, args.index_rate


def audio_info(path):
    # Conversion emits PCM WAV; wave verifies it is readable, with real samples.
    with wave.open(str(path), "rb") as audio:
        frames, rate, channels = audio.getnframes(), audio.getframerate(), audio.getnchannels()
        if frames < max(rate // 10, 1):
            raise RuntimeError(f"Output audio is too short: {path}")
        info = {"sample_rate": rate, "channels": channels, "duration_seconds": frames / rate}
        if audio.getsampwidth() == 2:
            # The CLI also runs with system Python. Import NumPy for longer
            # recordings, or use it when the batch worker already loaded it.
            np = sys.modules.get("numpy")
            if np is None and frames * channels >= 3_000_000:
                try:
                    import numpy as np
                except ImportError:
                    pass
            peak, energy, count = 0, 0, 0
            frames_per_block = max(1, 65536 // channels)
            while block := audio.readframes(frames_per_block):
                # wave.readframes returns PCM in native byte order.
                if np is None:
                    samples = memoryview(block).cast("h")
                    peak = max(peak, max(map(abs, samples)))
                    energy += sum(map(operator.mul, samples, samples))
                else:
                    samples = np.frombuffer(block, dtype=np.int16)
                    peak = max(peak, int(samples.max()), -int(samples.min()))
                    energy += int(np.square(samples, dtype=np.int32).sum(dtype=np.int64))
                count += len(samples)
            if peak == 0:
                raise RuntimeError(f"Output audio is silent: {path}")
            info["peak_dbfs"] = 20 * math.log10(peak / 32768)
            info["rms_dbfs"] = 20 * math.log10(max(math.sqrt(energy / count) / 32768, 1e-12))
        return info


def write_metadata(output, record):
    destination = output.with_suffix(".json")
    with tempfile.NamedTemporaryFile(mode="w", dir=destination.parent, delete=False) as target:
        json.dump(record, target, indent=2)
        target.write("\n")
    os.replace(target.name, destination)


def convert(args):
    source = Path(args.input).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Input audio does not exist: {source}")
    if source == output:
        raise ValueError("Input and output must be different files")
    distinct_paths({"input": source, "output": output, "output metadata": output.with_suffix(".json")})
    if output.suffix.lower() != ".wav":
        raise ValueError("Use a .wav output path; convert the resulting WAV to other formats with FFmpeg")
    if (output.exists() or output.with_suffix(".json").exists()) and not args.overwrite:
        raise FileExistsError(f"Audio or metadata already exists for {output}. Pass --overwrite to replace it")
    if not PYTHON.is_file() or not ENGINE.is_dir():
        raise FileNotFoundError("Missing RVC environment; run ./setup.sh")
    model, index, rate = preflight_target(args)
    output.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix=".rvc-", dir=output.parent) as work:
        decoded = Path(work) / "input.wav"
        staged = Path(work) / "converted.wav"
        # FFmpeg accepts common user tracks such as AAC/M4A and video containers.
        # Applio's soundfile reader receives the mono 16kHz samples it needs.
        subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                        "-i", str(source), "-map", "0:a:0", "-vn", "-ac", "1", "-ar", "16000",
                        "-c:a", "pcm_f32le", str(decoded)], check=True)
        command = [str(PYTHON), str(ROOT / "scripts/infer_seeded.py"), "--seed", str(args.inference_seed),
                   "infer", "--input-path", str(decoded),
                   "--output-path", str(staged), "--pth-path", str(model), "--index-path", str(index or ""),
                   "--pitch", str(args.pitch), "--index-rate", str(rate), "--protect", str(args.protect),
                   "--volume-envelope", "1.0", "--f0-method", args.f0_method, "--embedder-model", "contentvec",
                   "--export-format", "WAV"]
        subprocess.run(command, cwd=ENGINE, env=engine_env(), check=True)
        if not staged.is_file():
            raise RuntimeError("Applio returned without producing audio; inspect the console errors")
        info = audio_info(staged)
        os.replace(staged, output)
    record = {"created_utc": datetime.now(timezone.utc).isoformat(), "operation": "rvc",
              "source_sha256": sha256(source), "output_sha256": sha256(output),
              "model_sha256": sha256(model),
              "index_sha256": sha256(index) if index else None,
              "parameters": {"pitch_semitones": args.pitch, "index_rate": rate, "protect": args.protect,
                             "f0_method": args.f0_method, "embedder": "contentvec", "inference_seed": args.inference_seed},
              "reproducibility": "Python, NumPy, and Torch RNGs seeded; CUDA execution is not guaranteed bitwise deterministic.",
              "engine_input_preparation": {"decoder": "FFmpeg", "sample_rate": 16000, "channels": 1,
                                           "sample_format": "32-bit float PCM", "normalization": "none"},
              "elapsed_seconds": time.monotonic() - started, **info}
    model_manifest = model.parent / "manifest.json"
    if model_manifest.is_file():
        try:
            training_record = json.loads(model_manifest.read_text())
        except (OSError, ValueError):
            training_record = {}
        if isinstance(training_record, dict) and training_record.get("model_sha256") == record["model_sha256"]:
            record["checkpoint_epoch"] = training_record.get("epoch")
            record["checkpoint_step"] = training_record.get("step")
    write_metadata(output, record)
    return output


def separator_command():
    configured = os.environ.get("AUDIO_SEPARATOR_EXECUTABLE")
    if configured:
        return configured
    for path in (ROOT / ".separator-venv/bin/audio-separator", ROOT / ".venv-separator/bin/audio-separator", ROOT / ".venv/bin/audio-separator"):
        if path.is_file():
            return str(path)
    return shutil.which("audio-separator")


def cover(args):
    output = Path(args.output).expanduser().resolve()
    original = Path(args.input).expanduser().resolve()
    if output == original:
        raise ValueError("Input and output must be different files")
    if output.suffix.lower() != ".wav":
        raise ValueError("Use a .wav cover output path")
    if (output.exists() or output.with_suffix(".json").exists()) and not args.overwrite:
        raise FileExistsError(f"Output exists: {output}; pass --overwrite")
    if not original.is_file():
        raise FileNotFoundError(f"Input audio does not exist: {original}")
    folder = output.parent / f"{output.stem}.stems"
    instrumental = Path(args.instrumental).expanduser().resolve() if args.instrumental else None
    vocals_output = output.with_name(output.stem + ".vocals.wav")
    paths = {"input": original, "instrumental": instrumental, "output": output,
             "output metadata": output.with_suffix(".json")}
    if instrumental or args.separate:
        paths.update({"converted vocals": vocals_output, "converted vocals metadata": vocals_output.with_suffix(".json")})
    if args.separate:
        paths.update({"separated vocals": folder / "source-vocals.wav",
                      "separated instrumental": folder / "instrumental.wav",
                      "separation metadata": folder / "separation.json"})
    model, index, _ = preflight_target(args)
    paths.update(model=model, index=index)
    distinct_paths(paths)
    if not args.overwrite:
        for label, destination in paths.items():
            if label not in {"input", "instrumental", "model", "index"} and destination.exists():
                raise FileExistsError(f"{label} exists at {destination}. Pass --overwrite to replace it")
    if args.separate:
        if instrumental:
            raise ValueError("Use either --separate or --instrumental")
        separator = args.separator or separator_command()
        if not separator:
            raise FileNotFoundError("audio-separator is unavailable. Supply isolated vocals and --instrumental, or install the optional separator environment.")
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".separate-", dir=folder) as temporary:
            wrapper = ROOT / "scripts/separate.py"
            subprocess.run([sys.executable, str(wrapper), str(original), "--output-dir", temporary,
                            "--model", args.separator_model, "--separator", separator],
                           check=True, env=engine_env())
            manifest = json.loads((Path(temporary) / "separation.json").read_text())
            source = folder / "source-vocals.wav"
            instrumental = folder / "instrumental.wav"
            os.replace(Path(temporary) / manifest["vocals"], source)
            os.replace(Path(temporary) / manifest["instrumental"], instrumental)
        manifest.update(vocals=source.name, instrumental=instrumental.name)
        (folder / "separation.json").write_text(json.dumps(manifest, indent=2) + "\n")
    else:
        source = original
    if instrumental and not instrumental.is_file():
        raise FileNotFoundError(f"Instrumental does not exist: {instrumental}")
    if not instrumental:
        args.input = source
        return convert(args)
    conversion = argparse.Namespace(**vars(args))
    conversion.input, conversion.output = source, vocals_output
    convert(conversion)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".mix-", dir=output.parent) as temporary:
        staged = Path(temporary) / "mixed.wav"
        filters = (f"[0:a]volume={args.instrumental_gain}dB[i];[1:a]volume={args.vocal_gain}dB[v];"
                   "[i][v]amix=inputs=2:duration=first:dropout_transition=0:normalize=0,"
                   "alimiter=limit=0.95:level=false:latency=true[mix]")
        subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                        "-i", str(instrumental), "-i", str(vocals_output), "-filter_complex", filters,
                        "-map", "[mix]", "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le", str(staged)], check=True)
        info = audio_info(staged)
        os.replace(staged, output)
    record = {"created_utc": datetime.now(timezone.utc).isoformat(), "operation": "rvc_cover_mix",
              "original_sha256": sha256(original), "instrumental_sha256": sha256(instrumental),
              "separation_model": Path(args.separator_model).name if args.separate else None,
              "vocal_gain_db": args.vocal_gain, "instrumental_gain_db": args.instrumental_gain,
              "output_sha256": sha256(output), "mix_duration": "instrumental duration", **info}
    write_metadata(output, record)
    return output


def conversion_options(parser):
    parser.add_argument("--model", required=True, help="Trusted RVC inference checkpoint (.pth)")
    retrieval = parser.add_mutually_exclusive_group()
    retrieval.add_argument("--index", help="Retrieval index (defaults to the model's matching .index)")
    retrieval.add_argument("--no-index", action="store_true", help="Disable retrieval")
    parser.add_argument("--pitch", type=int, choices=range(-24, 25), metavar="-24..24", default=0)
    parser.add_argument("--index-rate", type=float, default=0.5, help="Retrieval influence from 0 to 1")
    parser.add_argument("--protect", type=float, default=0.33, help="Consonant protection from 0 to 0.5")
    parser.add_argument("--f0-method", choices=("rmvpe", "crepe", "fcpe"), default="rmvpe")
    parser.add_argument("--inference-seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    recording = commands.add_parser("convert", help="Convert a recording while keeping its words and language")
    recording.add_argument("input")
    recording.add_argument("output")
    conversion_options(recording)
    recording.set_defaults(func=convert)
    singing = commands.add_parser("cover", help="Convert isolated singing, or separate and remix a song")
    singing.add_argument("input", help="Isolated vocals, or full song with --separate")
    singing.add_argument("output")
    singing.add_argument("--instrumental", help="Aligned instrumental track to mix with converted vocals")
    singing.add_argument("--separate", action="store_true", help="Separate a full song with optional audio-separator")
    singing.add_argument("--separator", help="Path to audio-separator executable")
    singing.add_argument("--separator-model", default="vocals_mel_band_roformer.ckpt")
    singing.add_argument("--vocal-gain", type=float, default=0.0, help="Converted vocal mix gain in dB")
    singing.add_argument("--instrumental-gain", type=float, default=0.0, help="Instrumental mix gain in dB")
    conversion_options(singing)
    singing.set_defaults(func=cover)
    args = parser.parse_args()
    if getattr(args, "index_rate", None) is not None and not 0 <= args.index_rate <= 1:
        parser.error("--index-rate must be between 0 and 1")
    if getattr(args, "protect", None) is not None and not 0 <= args.protect <= 0.5:
        parser.error("--protect must be between 0 and 0.5")
    if hasattr(args, "inference_seed") and not 0 <= args.inference_seed < 2 ** 32:
        parser.error("--inference-seed must be between 0 and 4294967295")
    try:
        args.func(args)
    except (ValueError, FileNotFoundError, FileExistsError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
