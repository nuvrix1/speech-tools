"""Atomic, pickle-free cache for one Qwen3 voice-clone reference prompt.

Load returns None for missing, incompatible, or corrupt entries. By default tensor
placement is restored from metadata; pass device=model.device to relocate it.
The single safetensors file contains tensors, JSON metadata, and tensor hashes.
"""
from __future__ import annotations

from dataclasses import fields
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import tempfile
from typing import Any

SCHEMA = 1
_PROMPT_FIELDS = {"ref_code", "ref_spk_embedding", "x_vector_only_mode", "icl_mode", "ref_text"}


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def make_identity(audio_path: str | Path, ref_text: str | None, *, model_id: str,
                  model_revision: str, model_dtype: str,
                  x_vector_only_mode: bool = False) -> dict[str, Any]:
    """Fingerprint reference bytes and exact SDK/model inputs, excluding file path."""
    if type(x_vector_only_mode) is not bool or (ref_text is not None and not isinstance(ref_text, str)):
        raise ValueError("Invalid reference text or x-vector flag")
    if not x_vector_only_mode and not ref_text:
        raise ValueError("ICL prompts require a nonempty reference transcript")
    if not all(isinstance(x, str) and x for x in (model_id, model_revision, model_dtype)):
        raise ValueError("Model ID, revision and dtype are required")
    return {
        "schema": SCHEMA,
        "audio_sha256": hashlib.sha256(Path(audio_path).read_bytes()).hexdigest(),
        "ref_text": ref_text,
        "x_vector_only_mode": x_vector_only_mode,
        "icl_mode": not x_vector_only_mode,
        "model_id": model_id,
        "model_revision": model_revision,
        "model_dtype": model_dtype,
        "packages": {"qwen-tts": version("qwen-tts"), "torch": version("torch")},
    }


def cache_key(identity: dict[str, Any]) -> str:
    """Return a filesystem-safe, deterministic key for an identity."""
    return hashlib.sha256(_json(identity).encode("utf-8")).hexdigest()


def _prompt_type():
    from qwen_tts.inference.qwen3_tts_model import VoiceClonePromptItem
    if {f.name for f in fields(VoiceClonePromptItem)} != _PROMPT_FIELDS:
        raise ValueError("Unsupported Qwen voice prompt layout")
    return VoiceClonePromptItem


def _tensor_hash(tensor) -> str:
    import torch
    # Viewing raw bytes also supports bfloat16 without a NumPy dtype conversion.
    return hashlib.sha256(tensor.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def store_prompt(cache_dir: str | Path, identity: dict[str, Any], items: list) -> Path:
    """Validate and atomically publish one SDK prompt; never serialize Python objects."""
    import torch
    from safetensors.torch import save_file
    prompt_type = _prompt_type()
    if type(identity.get("schema")) is not int or identity["schema"] != SCHEMA or len(items) != 1 or not isinstance(items[0], prompt_type):
        raise ValueError("Expected one prompt with the current cache schema")
    item = items[0]
    scalars = {k: getattr(item, k) for k in ("ref_text", "x_vector_only_mode", "icl_mode")}
    if any(scalars[k] != identity.get(k) or type(scalars[k]) is not type(identity.get(k)) for k in scalars):
        raise ValueError("Prompt transcript/flags do not match cache identity")
    if item.ref_spk_embedding is None:
        raise ValueError("Speaker embedding is required")
    if (item.ref_code is None) != item.x_vector_only_mode:
        raise ValueError("Reference codes disagree with prompt mode")
    tensors, specs = {}, {}
    for name in ("ref_code", "ref_spk_embedding"):
        tensor = getattr(item, name)
        if tensor is None:
            continue
        if not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided or tensor.device.type == "meta":
            raise ValueError("Expected materialized dense prompt tensors")
        copied = tensor.detach().to("cpu").contiguous().clone()
        tensors[name] = copied
        specs[name] = {"dtype": str(tensor.dtype), "shape": list(tensor.shape),
                       "device": str(tensor.device), "sha256": _tensor_hash(copied)}
    metadata = {"identity": _json(identity), "prompt": _json(scalars), "tensors": _json(specs)}
    directory = Path(cache_dir)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{cache_key(identity)}.safetensors"
    descriptor, temporary = tempfile.mkstemp(prefix=f".{target.stem}.", suffix=".tmp", dir=directory)
    os.close(descriptor)
    try:
        save_file(tensors, temporary, metadata=metadata)
        with open(temporary, "rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, target)
        directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return target


def load_prompt(cache_dir: str | Path, identity: dict[str, Any], *, device=None) -> list | None:
    """Return a fully checked SDK prompt, or None so the caller can rebuild it.

    Hashes detect accidental payload corruption, not malicious cache tampering.
    No pickle is loaded. Tensor copies occur only after all metadata/data checks.
    """
    try:
        from safetensors import safe_open
        if type(identity.get("schema")) is not int or identity["schema"] != SCHEMA:
            return None
        target = Path(cache_dir) / f"{cache_key(identity)}.safetensors"
        with safe_open(target, framework="pt", device="cpu") as archive:
            metadata = archive.metadata()
            if set(metadata) != {"identity", "prompt", "tensors"} or metadata["identity"] != _json(identity):
                return None
            prompt = json.loads(metadata["prompt"])
            specs = json.loads(metadata["tensors"])
            if set(prompt) != {"ref_text", "x_vector_only_mode", "icl_mode"}:
                return None
            if any(prompt[k] != identity.get(k) or type(prompt[k]) is not type(identity.get(k)) for k in prompt):
                return None
            names = {"ref_spk_embedding"} if prompt["x_vector_only_mode"] else {"ref_spk_embedding", "ref_code"}
            if set(archive.keys()) != names or set(specs) != names:
                return None
            tensors = {}
            for name in names:
                tensor, spec = archive.get_tensor(name), specs[name]
                if set(spec) != {"dtype", "shape", "device", "sha256"}:
                    return None
                if str(tensor.dtype) != spec["dtype"] or list(tensor.shape) != spec["shape"] or _tensor_hash(tensor) != spec["sha256"]:
                    return None
                tensors[name] = tensor
        prompt_type = _prompt_type()
        restored = {name: tensor.to(device if device is not None else specs[name]["device"])
                    for name, tensor in tensors.items()}
        return [prompt_type(ref_code=restored.get("ref_code"),
                            ref_spk_embedding=restored["ref_spk_embedding"], **prompt)]
    except Exception:
        # An incomplete file, obsolete SDK, or unavailable original device is a miss.
        return None
