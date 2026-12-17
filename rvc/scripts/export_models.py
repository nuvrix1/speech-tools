#!/usr/bin/env python3
"""Check and export inference weights and retrieval index for one trained model."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def export(model_name: str) -> Path:
    experiment = ROOT / "logs" / model_name
    candidates = []
    for path in experiment.glob(f"{model_name}_*e_*s.pth"):
        match = re.search(r"_(\d+)e_(\d+)s\.pth$", path.name)
        if match:
            candidates.append((int(match[1]), int(match[2]), path))
    if not candidates:
        raise FileNotFoundError(f"No trained inference checkpoint in {experiment}")
    epoch, step, source_model = max(candidates)
    source_index = experiment / f"{model_name}.index"
    if not source_index.exists() or source_index.stat().st_size == 0:
        raise FileNotFoundError(f"No retrieval index: {source_index}")
    # Validate content rather than copying a training-state checkpoint as a voice.
    import torch
    weights = torch.load(source_model, map_location="cpu", weights_only=True)
    if not isinstance(weights, dict) or not weights.get("weight") or weights.get("version") != "v2":
        raise ValueError(f"Not a valid v2 inference model: {source_model}")
    if weights.get("embedder_model") != "contentvec":
        raise ValueError("Expected the ContentVec embedder used by this project")
    if any(not torch.isfinite(value).all() for value in weights["weight"].values()):
        raise ValueError(f"Nonfinite model parameters: {source_model}")
    del weights
    import faiss
    index = faiss.read_index(str(source_index))
    if index.d != 768 or index.ntotal < 1:
        raise ValueError(f"Invalid ContentVec index: {source_index}")
    output = ROOT / "models" / model_name
    output.mkdir(parents=True, exist_ok=True)
    destination_model = output / "voice.pth"
    destination_index = output / "voice.index"
    for source, destination in [(source_model, destination_model), (source_index, destination_index)]:
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        shutil.copyfile(source, temporary)
        temporary.replace(destination)
    metadata = {"exported_utc": datetime.now(timezone.utc).isoformat(),
                "model_name": model_name, "epoch": epoch, "step": step, "sample_rate_hz": 40000,
                "embedder": "contentvec", "f0_method": "rmvpe", "vocoder": "HiFi-GAN",
                "source_model": str(source_model.relative_to(ROOT)),
                "model_sha256": sha256(destination_model), "index_sha256": sha256(destination_index),
                "index_vectors": index.ntotal,
                "parameter_validation": "all exported weights finite",
                "index_validation": "768-dimensional ContentVec index with stored vectors"}
    binding_path = experiment / "dataset-binding.json"
    if binding_path.exists():
        binding = json.loads(binding_path.read_text())
        metadata["dataset_binding"] = str(binding_path.relative_to(ROOT))
        metadata["dataset_fingerprint"] = binding["fingerprint"]
        metadata["training_wav_count"] = len(binding.get("preprocessed_files", []))
    import numpy as np
    pitches = []
    for path in (experiment / "f0_voiced").glob("*.npy"):
        values = np.load(path, allow_pickle=False)
        pitches.append(values[(values > 0) & np.isfinite(values)])
    if pitches and any(values.size for values in pitches):
        voiced = np.concatenate(pitches)
        quantiles = np.percentile(voiced, [1, 5, 50, 95, 99])
        metadata["training_voiced_pitch_hz"] = dict(zip(["p01", "p05", "median", "p95", "p99"], map(float, quantiles)))
    (output / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({"export": str(output), **metadata}), flush=True)
    return output
