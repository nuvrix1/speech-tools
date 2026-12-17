#!/usr/bin/env python3
"""Train a single RVC model with verified datasets, features and checkpoints."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
APPLIO = ROOT / "vendor/Applio"
PYTHON = ROOT / ".venv/bin/python"
sys.path.insert(0, str(Path(__file__).parent))
from export_models import export


PREPROCESS_SETTINGS = {
    "sample_rate_hz": 40000, "cut": "Skip", "effects": False,
    "normalization": "post", "maximum_amplitude": 0.9, "alpha": 0.75,
    "embedder": "contentvec", "f0_method": "rmvpe",
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_binding(experiment: Path, binding: dict) -> None:
    experiment.mkdir(parents=True, exist_ok=True)
    path = experiment / "dataset-binding.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(binding, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def dataset_identity(dataset: Path) -> tuple[dict, dict]:
    """Hash source contents and retain Applio's actual numeric filename mapping."""
    if not dataset.is_dir():
        raise FileNotFoundError(f"Prepared training directory is missing: {dataset}")
    # The wrapper's validators and our prepared sets use flat mono40k WAVs.
    # Restrict overrides to that same contract instead of partially processing
    # nested speaker directories or silently ignoring other audio formats.
    files = list(dataset.glob("*.wav"))
    if not files:
        raise ValueError(f"No prepared .wav files: {dataset}")
    unexpected = [p for p in dataset.rglob("*") if p.is_file()
                  and p.suffix.lower() in {".wav", ".mp3", ".flac", ".ogg"}
                  and p not in files]
    if unexpected:
        raise ValueError("--dataset must contain flat mono40k .wav files only; "
                         f"unexpected audio: {unexpected[0]}")
    signature = {
        "schema_version": 1,
        "dataset_path": str(dataset.resolve()),
        "files": [{"file": path.name, "sha256": file_sha256(path)} for path in sorted(files)],
        "preprocessing": PREPROCESS_SETTINGS,
        "upstream_preprocess_sha256": file_sha256(APPLIO / "rvc/train/preprocess/preprocess.py"),
    }
    # Upstream preprocess.py enumerates os.walk filenames without sorting. Keep
    # its mapping so existing features cannot become attached to another WAV.
    root_files = next(os.walk(dataset))[2]
    names = [name for name in root_files if name.endswith(".wav")]
    mapping = {f"0_{index}_0.wav": name for index, name in enumerate(names)}
    return signature, mapping


def sliced_snapshot(experiment: Path) -> list[dict]:
    return [{"file": path.name, "sha256": file_sha256(path)}
            for path in sorted((experiment / "sliced_audios").glob("*.wav"))]


def feature_snapshot(experiment: Path) -> dict:
    arrays = [{"file": str(path.relative_to(experiment)), "sha256": file_sha256(path)}
              for directory in ("extracted", "f0", "f0_voiced")
              for path in sorted((experiment / directory).glob("*.npy"))]
    # Extraction shuffles the file list; bind its associations independently
    # of that incidental row order.
    lines = sorted(line for line in (experiment / "filelist.txt").read_text().splitlines() if line.strip())
    return {"arrays": arrays,
            "filelist_associations_sha256": hashlib.sha256("\n".join(lines).encode()).hexdigest()}


def bind_features(experiment: Path, binding: dict, *, newly_extracted: bool = False) -> None:
    current = feature_snapshot(experiment)
    previous = binding.get("feature_snapshot")
    if previous is not None and previous != current:
        raise ValueError(f"Extracted features or training-file associations changed after binding: {experiment}. "
                         "Choose a new --model-name; existing artifacts were preserved.")
    if previous is None:
        checkpoints = list(experiment.glob("*.pth"))
        if checkpoints and not newly_extracted:
            earliest_checkpoint = min(path.stat().st_mtime_ns for path in checkpoints)
            if any((experiment / row["file"]).stat().st_mtime_ns > earliest_checkpoint
                   for row in current["arrays"]):
                raise ValueError("Cannot adopt features modified after a trained checkpoint; choose a new --model-name.")
        binding["feature_snapshot"] = current
        write_binding(experiment, binding)


def verify_legacy_preprocessing(dataset: Path, experiment: Path, mapping: dict,
                                *, require_complete: bool = True) -> None:
    """Adopt existing runs only after proving their source-to-normalized mapping."""
    import numpy as np
    import soundfile as sf
    actual_names = {p.name for p in (experiment / "sliced_audios").glob("*.wav")}
    if not actual_names.issubset(mapping) or (require_complete and actual_names != set(mapping)):
        raise ValueError("Existing preprocessing does not match this dataset's complete file mapping. "
                         "Preserve the old experiment and choose a new --model-name.")
    for processed_name, source_name in mapping.items():
        if processed_name not in actual_names:
            continue
        source = dataset / source_name
        raw, rate = sf.read(source, dtype="float32")
        if rate != 40000 or raw.ndim != 1 or not np.isfinite(raw).all():
            raise ValueError(f"Prepared training input must be finite mono40k WAV: {source}")
        maximum = float(np.abs(raw).max()) if raw.size else 0.0
        if not 0 < maximum <= 2.5:
            raise ValueError(f"Cannot normalize silent/invalid input: {source}")
        expected = raw / maximum * (0.9 * 0.75) + (1 - 0.75) * raw
        processed = experiment / "sliced_audios" / processed_name
        actual, actual_rate = sf.read(processed, dtype="float32")
        if actual_rate != 40000 or actual.shape != expected.shape or not np.allclose(
            actual, expected, rtol=1e-6, atol=1e-7, equal_nan=False
        ):
            raise ValueError(f"Existing preprocessed audio does not match its prepared source: {processed}. "
                             "Choose a new --model-name; existing artifacts were preserved.")
        # Existing extraction skips files by name. Older feature timestamps are
        # evidence that someone replaced the audio after extracting features.
        for feature in (experiment / "extracted" / (processed.stem + ".npy"),
                        experiment / "f0" / (processed.name + ".npy"),
                        experiment / "f0_voiced" / (processed.name + ".npy")):
            if feature.exists() and feature.stat().st_mtime_ns < processed.stat().st_mtime_ns:
                raise ValueError(f"Existing features predate their audio: {feature}. "
                                 "Choose a new --model-name to preserve the old run.")


def bind_dataset(experiment: Path, dataset: Path) -> dict:
    signature, mapping = dataset_identity(dataset)
    fingerprint = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    path = experiment / "dataset-binding.json"
    if path.exists():
        binding = json.loads(path.read_text())
        if binding.get("fingerprint") != fingerprint:
            raise ValueError(f"This experiment is already bound to different dataset contents/settings: {experiment}. "
                             "Choose a new --model-name; no existing artifacts were changed.")
        if binding.get("preprocessing_complete"):
            if binding.get("preprocessed_files") != sliced_snapshot(experiment):
                raise ValueError(f"Preprocessed audio changed after dataset binding: {experiment}. "
                                 "Choose a new --model-name; existing artifacts were preserved.")
            return binding
    else:
        binding = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "fingerprint": fingerprint, "signature": signature,
            "upstream_filename_mapping": mapping, "preprocessing_complete": False,
        }
    existing = list((experiment / "sliced_audios").glob("*.wav"))
    derived = any(any((experiment / directory).glob("*.npy"))
                  for directory in ("extracted", "f0", "f0_voiced")) or any(experiment.glob("*.pth")) or any(experiment.glob("*.index"))
    if existing:
        verify_legacy_preprocessing(dataset, experiment, mapping, require_complete=bool(derived))
        complete = len(existing) == len(mapping)
        binding.update(preprocessing_complete=complete,
                       preprocessed_files=sliced_snapshot(experiment) if complete else [],
                       upstream_filename_mapping=mapping,
                       adoption="Existing audio numerically verified against mono40k sources and Applio post normalization.")
        print(f"Verified and bound existing preprocessing: {experiment}", flush=True)
    elif derived:
        raise ValueError(f"Existing derived artifacts have no verifiable source audio: {experiment}. "
                         "Choose a new --model-name; existing files were preserved.")
    write_binding(experiment, binding)
    return binding


def environment() -> dict:
    env = os.environ.copy()
    env.update({"APPLIO_CONFIG_FILE": str(ROOT / "config/applio.json"),
                "APPLIO_LOGS_DIR": str(ROOT / "logs"),
                "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1"})
    return env


def run_stage(model_name: str, stage: str, arguments: list[str]) -> None:
    directory = ROOT / "reports/training" / model_name
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = directory / f"{stage}-{stamp}.log"
    command = [str(PYTHON), *[str(arg) for arg in arguments]]
    start = time.monotonic()
    with log_path.open("w") as stream:
        result = subprocess.run(command, cwd=APPLIO, env=environment(), stdout=stream, stderr=subprocess.STDOUT)
    elapsed = time.monotonic() - start
    record = {"created_utc": datetime.now(timezone.utc).isoformat(), "stage": stage,
              "model_name": model_name, "command": command, "cwd": str(APPLIO),
              "elapsed_seconds": elapsed, "exit_code": result.returncode,
              "log": str(log_path.relative_to(ROOT))}
    with (directory / "history.jsonl").open("a") as stream:
        stream.write(json.dumps(record) + "\n")
    if result.returncode:
        print(log_path.read_text(errors="replace")[-16000:], file=sys.stderr)
        raise RuntimeError(f"{stage} failed with exit {result.returncode}; see {log_path}")


def validate_preprocess(experiment: Path, dataset: Path) -> int:
    import numpy as np
    import soundfile as sf
    expected = list(dataset.glob("*.wav"))
    files = list((experiment / "sliced_audios").glob("*.wav"))
    if not expected or len(files) != len(expected):
        raise ValueError(f"Preprocess dropped/retained unexpected files: {len(files)} / {len(expected)} expected")
    for path in files:
        audio, rate = sf.read(path)
        if rate != 40000 or audio.ndim != 1 or len(audio) < 40000 or not np.isfinite(audio).all():
            raise ValueError(f"Invalid preprocessed audio: {path}")
    print(f"Verified {len(files)} mono40k training WAVs", flush=True)
    return len(files)


def validate_features(experiment: Path) -> int:
    import numpy as np
    wavs = list((experiment / "sliced_audios").glob("*.wav"))
    if not wavs:
        raise ValueError(f"No WAVs: {experiment}")
    for wav in wavs:
        feature = experiment / "extracted" / (wav.stem + ".npy")
        coarse = experiment / "f0" / (wav.name + ".npy")
        voiced = experiment / "f0_voiced" / (wav.name + ".npy")
        for path in [feature, coarse, voiced]:
            if not path.exists():
                raise ValueError(f"Feature extraction skipped a training file: {path}")
            values = np.load(path, allow_pickle=False)
            if not values.size or not np.isfinite(values).all():
                raise ValueError(f"Empty or nonfinite features: {path}")
            if path == feature and (values.ndim != 2 or values.shape[1] != 768):
                raise ValueError(f"Expected ContentVec768 features: {path}: {values.shape}")
    filelist = experiment / "filelist.txt"
    lines = [line for line in filelist.read_text().splitlines() if line.strip()]
    if len(lines) < len(wavs):
        raise ValueError(f"File list omits examples: {len(lines)} vs {len(wavs)}")
    for line in lines:
        columns = line.split("|")
        if len(columns) != 5 or any(not Path(column).exists() for column in columns[:4]):
            raise ValueError(f"Invalid training row: {line}")
    print(f"Verified {len(wavs)} complete ContentVec/RMVPE feature sets", flush=True)
    return len(wavs)


def validate_checkpoint(experiment: Path, model_name: str, minimum_epoch: int) -> None:
    candidates = []
    for path in experiment.glob(f"{model_name}_*e_*s.pth"):
        match = re.search(r"_(\d+)e_(\d+)s\.pth$", path.name)
        if match:
            candidates.append((int(match[1]), int(match[2]), path))
    if not candidates or max(candidates)[0] < minimum_epoch:
        raise ValueError(f"Training did not reach requested epoch {minimum_epoch}; inspect {experiment}")


def train(args: argparse.Namespace) -> None:
    model_name = args.model_name
    experiment = ROOT / "logs" / model_name
    dataset = args.dataset.resolve()
    phases = ["preprocess", "extract", "train", "index", "export"] if args.phase == "all" else [args.phase]
    binding = bind_dataset(experiment, dataset)
    if "preprocess" in phases:
        # Skip uses our already segmented, provenance-tracked WAVs. Applio applies
        # its standard normalization once here; no denoise/de-reverb/filter chain.
        if binding["preprocessing_complete"]:
            print(f"{model_name}: reusing verified preprocessing and its existing feature mapping", flush=True)
        else:
            run_stage(model_name, "preprocess", ["rvc/train/preprocess/preprocess.py", str(experiment),
                      str(dataset), "40000", str(args.cpu_cores), "Skip", "False", "3.0", "0.3", "post"])
        validate_preprocess(experiment, dataset)
        if not binding["preprocessing_complete"]:
            # An external dataset must not change while its preprocessing runs.
            current_signature, _ = dataset_identity(dataset)
            if current_signature != binding["signature"]:
                raise ValueError("Training sources changed during preprocessing; preserve this experiment and choose a new --model-name.")
            binding.update(preprocessing_complete=True, preprocessed_files=sliced_snapshot(experiment))
            write_binding(experiment, binding)
    if "extract" in phases:
        validate_preprocess(experiment, dataset)
        run_stage(model_name, "extract", ["rvc/train/extract/extract.py", str(experiment), "rmvpe",
                  str(args.cpu_cores), args.gpu, "40000", "contentvec", "None", "2"])
        validate_features(experiment)
        bind_features(experiment, binding, newly_extracted=True)
    if "train" in phases:
        validate_features(experiment)
        bind_features(experiment, binding)
        generator = APPLIO / "rvc/models/pretraineds/hifi-gan/f0G40k.pth"
        discriminator = APPLIO / "rvc/models/pretraineds/hifi-gan/f0D40k.pth"
        if not generator.exists() or not discriminator.exists():
            run_stage(model_name, "pretrained-download", ["-c",
                      "from rvc.lib.tools.prerequisites_download import ensure_pretrained; ensure_pretrained('HiFi-GAN',40000)"])
        run_stage(model_name, "train", ["rvc/train/train.py", model_name, str(args.save_every), str(args.epochs),
                  str(generator), str(discriminator), args.gpu, str(args.batch_size), "40000",
                  "True", "True", "False", "False", "HiFi-GAN", str(args.checkpointing)])
        validate_checkpoint(experiment, model_name, args.epochs)
    if "index" in phases:
        validate_features(experiment)
        bind_features(experiment, binding)
        run_stage(model_name, "index", ["rvc/train/process/extract_index.py", str(experiment), "Faiss"])
        if not (experiment / f"{model_name}.index").exists():
            raise ValueError("Index stage exited without producing an index")
    if "export" in phases:
        bind_features(experiment, binding)
        export(model_name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", required=True, help="Unique experiment identifier")
    parser.add_argument("--dataset", required=True, type=Path, help="Flat directory of mono 40 kHz WAV clips")
    parser.add_argument("--phase", choices=["all", "preprocess", "extract", "train", "index", "export"], default="all")
    parser.add_argument("--epochs", type=int, default=10, help="Total target epochs, including resumed epochs")
    parser.add_argument("--save-every", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--cpu-cores", type=int, default=1)
    parser.add_argument("--gpu", default="0", help="Device number for extraction and training")
    parser.add_argument("--checkpointing", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.model_name):
        parser.error("Start --model-name with an alphanumeric and use only letters, digits, hyphens or underscores")
    if min(args.epochs, args.save_every, args.cpu_cores, args.batch_size) < 1:
        parser.error("Epoch, worker, save and batch counts must be positive")
    if not PYTHON.is_file() or not APPLIO.is_dir():
        parser.error("Run bash setup.sh before training")
    train(args)


if __name__ == "__main__":
    main()
