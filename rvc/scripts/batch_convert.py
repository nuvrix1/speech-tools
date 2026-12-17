#!/usr/bin/env python3
"""Serial RVC jobs grouped by voice, retaining loaded models within each worker.

--dry-run does not load the inference engine or a CUDA model.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import voice

FIELDS = {"id", "input", "output", "model", "index", "no_index",
          "pitch", "index_rate", "protect", "seed", "inference_seed", "overwrite"}


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as target:
        json.dump(value, target, indent=2)
        target.write("\n")
    os.replace(target.name, path)


def resolve_path(value, base):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else base / path).resolve()


def normalize_jobs(rows, base=ROOT, *, overwrite=False):
    """Resolve all inputs and reject cross-job aliases before writing anything."""
    if not isinstance(rows, list) or not rows:
        raise ValueError("jobs must be a nonempty list")
    jobs, read_paths, write_paths, ids = [], set(), {}, set()
    for number, row in enumerate(rows):
        if not isinstance(row, dict) or set(row) - FIELDS:
            raise ValueError(f"Job {number}: unknown fields or not an object: {set(row) - FIELDS if isinstance(row, dict) else row}")
        for field in ("input", "output", "model"):
            if field not in row:
                raise ValueError(f"Job {number}: missing {field}")
        identifier = str(row.get("id", number))
        if identifier in ids:
            raise ValueError(f"Duplicate job id: {identifier}")
        ids.add(identifier)
        for name in ("no_index", "overwrite"):
            if name in row and not isinstance(row[name], bool):
                raise ValueError(f"Job {identifier}: {name} must be a JSON boolean")
        for name in ("pitch", "seed", "inference_seed"):
            if name in row and (not isinstance(row[name], int) or isinstance(row[name], bool)):
                raise ValueError(f"Job {identifier}: {name} must be a JSON integer")
        source, output = (resolve_path(row[field], base) for field in ("input", "output"))
        if not source.is_file() or output.suffix.lower() != ".wav":
            raise ValueError(f"Job {identifier}: source must exist and output must end in .wav")
        model_arg = str(resolve_path(row["model"], base)) if row.get("model") else None
        index_arg = str(resolve_path(row["index"], base)) if row.get("index") else None
        no_index = bool(row.get("no_index", False))
        index_rate = 0.0 if no_index else float(row.get("index_rate", 0.5))
        protect, pitch = float(row.get("protect", 0.33)), int(row.get("pitch", 0))
        if "seed" in row and "inference_seed" in row and row["seed"] != row["inference_seed"]:
            raise ValueError(f"Job {identifier}: seed and inference_seed disagree")
        seed = int(row.get("inference_seed", row.get("seed", 42)))
        if not (0 <= index_rate <= 1 and 0 <= protect <= 0.5 and -24 <= pitch <= 24 and 0 <= seed < 2 ** 32):
            raise ValueError(f"Job {identifier}: invalid index_rate/protect/pitch/seed")
        target_args = argparse.Namespace(model=model_arg, index=index_arg,
                                         no_index=no_index, index_rate=index_rate)
        model, index, index_rate = voice.preflight_target(target_args)
        replace = bool(row.get("overwrite", overwrite))
        if (output.exists() or output.with_suffix(".json").exists()) and not replace:
            raise FileExistsError(f"Output exists: {output}; explicitly allow overwrite")
        for label, path in (("audio", output), ("metadata", output.with_suffix(".json"))):
            if path in write_paths:
                raise ValueError(f"Jobs write the same {label}: {path}")
            write_paths[path] = identifier
        read_paths.update([source, model, *( [index] if index else [])])
        # Existing provenance is also an input and must never be overwritten by
        # a second job's audio/metadata name.
        read_paths.update(path.resolve() for path in (source.with_suffix(".json"),
                          source.with_suffix(".provenance.json"),
                          model.parent / "manifest.json") if path.exists())
        jobs.append({"id": identifier, "input": str(source), "output": str(output),
                     "model": str(model), "index": str(index) if index else None,
                     "index_rate": index_rate, "protect": protect, "pitch": pitch,
                     "inference_seed": seed, "overwrite": replace, "embedder": "contentvec"})
    conflicts = read_paths.intersection(write_paths)
    if conflicts:
        raise ValueError(f"Batch output would overwrite an input/model/index/provenance: {sorted(map(str, conflicts))}")
    return jobs


def grouped(jobs):
    groups = {}
    for job in jobs:
        key = (job["model"], job["embedder"])
        groups.setdefault(key, []).append(job)
    return list(groups.values())


def seed_everything(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def converter_factory():
    os.chdir(voice.ENGINE)
    sys.path.insert(0, str(voice.ENGINE))
    from rvc.infer.infer import VoiceConverter
    return VoiceConverter()


def metadata(job, info, elapsed, model_hash, index_hash, batch):
    source, output, model = (Path(job[name]) for name in ("input", "output", "model"))
    record = {"created_utc": now(), "operation": "rvc",
              "source_sha256": voice.sha256(source), "output_sha256": voice.sha256(output),
              "model_sha256": model_hash, "index_sha256": index_hash,
              "parameters": {"pitch_semitones": job["pitch"], "index_rate": job["index_rate"],
                             "protect": job["protect"], "f0_method": "rmvpe", "embedder": "contentvec",
                             "inference_seed": job["inference_seed"]},
              "reproducibility": "Python, NumPy and Torch RNGs reset per job; CUDA execution is not guaranteed bitwise deterministic. Warm/cold equivalence requires measured comparison.",
              "engine_input_preparation": {"decoder": "FFmpeg", "sample_rate": 16000, "channels": 1,
                                           "sample_format": "32-bit float PCM", "normalization": "none"},
              "elapsed_seconds": elapsed, "batch": batch, **info}
    manifest = model.parent / "manifest.json"
    if manifest.is_file():
        try:
            checkpoint = json.loads(manifest.read_text())
        except (OSError, ValueError):
            checkpoint = {}
        if checkpoint.get("model_sha256") == model_hash:
            record["checkpoint_epoch"], record["checkpoint_step"] = checkpoint.get("epoch"), checkpoint.get("step")
    return record


def process_group(jobs, *, make_converter=converter_factory, set_seed=seed_everything, report_path=None):
    """Execute one voice group and reuse a loaded converter across jobs."""
    if len(grouped(jobs)) != 1:
        raise ValueError("Worker received more than one model/embedder group")
    import numpy as np
    import soundfile as sf
    report = {"started_utc": now(), "status": "running", "jobs": [], "converter_instances": 0,
              "precision": "Unchanged upstream inference; no precision override or quantization", "model": jobs[0]["model"]}
    converter, hashes = None, {}
    start = time.monotonic()
    try:
        for position, job in enumerate(jobs):
            entry = {"id": job["id"], "output": job["output"], "started_utc": now()}
            report["jobs"].append(entry)
            begun = time.monotonic()
            try:
                source, output = Path(job["input"]), Path(job["output"])
                if (output.exists() or output.with_suffix(".json").exists()) and not job["overwrite"]:
                    raise FileExistsError(f"Output appeared after preflight: {output}")
                output.parent.mkdir(parents=True, exist_ok=True)
                set_seed(job["inference_seed"])
                if converter is None:
                    converter = make_converter()
                    report["converter_instances"] += 1
                with tempfile.TemporaryDirectory(prefix=".rvc-batch-", dir=output.parent) as temporary:
                    decoded, staged = Path(temporary) / "input.wav", Path(temporary) / "converted.wav"
                    subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                        "-i", str(source), "-map", "0:a:0", "-vn", "-ac", "1", "-ar", "16000",
                        "-c:a", "pcm_f32le", str(decoded)], check=True)
                    converter.convert_audio(audio_input_path=str(decoded), audio_output_path=str(staged),
                        model_path=job["model"], index_path=job["index"] or "", pitch=job["pitch"],
                        f0_method="rmvpe", index_rate=job["index_rate"], volume_envelope=1.0,
                        protect=job["protect"], f0_autotune=False, f0_autotune_strength=1.0,
                        embedder_model="contentvec", embedder_model_custom=None, export_format="WAV",
                        proposed_pitch=False, proposed_pitch_threshold=155.0, formant_shifting=False,
                        formant_qfrency=1.0, formant_timbre=1.0, sid=0, cleanup_mode="off",
                        cleanup_strength=12, inference_engine=None, onnx_precision="auto")
                    if not staged.is_file():
                        raise RuntimeError("Applio returned without creating audio")
                    audio, sample_rate = sf.read(staged, dtype="float32")
                    if audio.ndim != 1 or not audio.size or not np.isfinite(audio).all() or np.sqrt(np.mean(audio ** 2)) < 1e-6:
                        raise ValueError("Empty, silent, nonfinite or non-mono conversion")
                    delta = len(audio) / sample_rate - sf.info(decoded).duration
                    if abs(delta) > 0.1:
                        raise ValueError(f"Conversion changed duration by {delta:.3f}s")
                    info = voice.audio_info(staged)
                    os.replace(staged, output)
                for path in (job["model"], job["index"]):
                    if path:
                        stat = Path(path).stat()
                        signature = (path, stat.st_mtime_ns, stat.st_size)
                        if signature not in hashes:
                            hashes[signature] = voice.sha256(path)
                def asset_hash(path):
                    if not path:
                        return None
                    stat = Path(path).stat()
                    return hashes[(path, stat.st_mtime_ns, stat.st_size)]
                batch = {"group_position": position, "converter_instance": report["converter_instances"],
                         "warm_worker": position > 0, "models_retained_between_jobs": True,
                         "report": report_path.name if report_path else None}
                record = metadata(job, info, time.monotonic() - begun,
                                  asset_hash(job["model"]), asset_hash(job["index"]), batch)
                write_json(output.with_suffix(".json"), record)
                entry.update(status="passed", duration_delta_seconds=delta,
                             output_sha256=record["output_sha256"])
            except Exception as error:
                entry.update(status="failed", error=str(error), traceback=traceback.format_exc())
                # A failed engine job must not leak potentially damaged state
                # into subsequent jobs. Release it and construct a fresh worker.
                if converter is not None:
                    try:
                        converter.cleanup_model()
                    except Exception as cleanup_error:
                        entry["cleanup_error"] = str(cleanup_error)
                    converter = None
            entry["elapsed_seconds"] = time.monotonic() - begun
            if report_path:
                write_json(report_path, report)
    finally:
        if converter is not None:
            converter.cleanup_model()
    report["elapsed_seconds"] = time.monotonic() - start
    report["finished_utc"] = now()
    report["status"] = "complete" if all(row["status"] == "passed" for row in report["jobs"]) else "completed-with-errors"
    if report_path:
        write_json(report_path, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=Path, help="JSON list or object with a jobs list")
    parser.add_argument("--base-dir", type=Path, default=ROOT, help="Relative job paths resolve here; default workspace")
    parser.add_argument("--report", type=Path, default=ROOT / "reports/batch-conversion.json")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Resolve jobs/groups without importing Torch/Applio")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        payload = json.loads(args.worker.read_text())
        report = process_group(payload["jobs"], report_path=Path(payload["report"]))
        raise SystemExit(0 if report["status"] == "complete" else 1)
    if not args.jobs:
        parser.error("Provide --jobs with the path to a job list")
    raw = json.loads(args.jobs.read_text())
    rows = raw.get("jobs") if isinstance(raw, dict) else raw
    jobs = normalize_jobs(rows, args.base_dir.expanduser().resolve(), overwrite=args.overwrite)
    groups = grouped(jobs)
    if args.dry_run:
        print(json.dumps({"gpu_loaded": False, "group_count": len(groups), "groups": groups}, indent=2))
        return
    report_path = args.report.expanduser().resolve()
    report = {"started_utc": now(), "jobs_manifest": str(args.jobs.resolve()), "job_count": len(jobs),
              "groups": [], "status": "running", "gpu_policy": "One model-group subprocess at a time"}
    report_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(report_path, report)
    with tempfile.TemporaryDirectory(prefix=".batch-groups-", dir=report_path.parent) as temporary:
        for number, group in enumerate(groups):
            group_report = report_path.with_name(report_path.stem + f".group-{number}.json")
            payload = Path(temporary) / f"group-{number}.json"
            write_json(payload, {"jobs": group, "report": str(group_report)})
            log = report_path.with_name(report_path.stem + f".group-{number}.log")
            started = time.monotonic()
            with log.open("w") as stream:
                result = subprocess.run([str(voice.PYTHON), str(Path(__file__).resolve()), "--worker", str(payload)],
                    cwd=ROOT, env=voice.engine_env(), stdout=stream, stderr=subprocess.STDOUT)
            report["groups"].append({"number": number, "model": group[0]["model"], "job_count": len(group),
                "exit_code": result.returncode, "elapsed_seconds": time.monotonic() - started,
                "report": str(group_report), "log": str(log)})
            write_json(report_path, report)
    report["status"] = "complete" if all(g["exit_code"] == 0 for g in report["groups"]) else "completed-with-errors"
    report["finished_utc"] = now()
    write_json(report_path, report)
    print(report_path)
    if report["status"] != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as error:
        raise SystemExit(f"Error: {error}") from error
