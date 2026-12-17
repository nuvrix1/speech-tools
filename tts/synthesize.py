#!/usr/bin/env python3
"""Generate normalized WAV files from text and a local voice reference."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
import sys
import unicodedata
import logging

ROOT = Path(__file__).resolve().parent
MODEL_ID = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
MODEL_REVISION = "5d83992436eae1d760afd27aff78a71d676296fc"
MODEL_PATH = ROOT / "models" / "qwen3-tts-0.6b-base"
logger = logging.getLogger(__name__)


def chunks(text: str, *, limit: int = 120, max_input_chars: int = 500) -> list[str]:
    """Prefer punctuation or whitespace boundaries without changing script or case."""
    if not isinstance(text, str) or not text.strip() or len(text) > max_input_chars:
        raise ValueError(f"Enter between 1 and {max_input_chars} characters")
    if any(unicodedata.category(c) in {"Cc", "Cs"} and c not in "\n\r\t" for c in text):
        raise ValueError("Text contains unsupported control characters")
    if type(limit) is not int or limit < 2:
        raise ValueError("Chunk size must be an integer of at least 2")
    text = re.sub(r"\s+", " ", text).strip()
    result = []
    while len(text) > limit:
        places = range(limit, max(1, limit // 3) - 1, -1)
        cut = next((i for i in places
                    if unicodedata.category(text[i-1]) == "Po"
                    and not (text[i-1] == "." and text[i].isdigit())), None)
        if cut is None:
            cut = next((i for i in places if text[i] == " "), limit)
        result.append(text[:cut].strip())
        text = text[cut:].strip()
    if text:
        result.append(text)
    return result


def load_references(path: Path) -> dict:
    """Resolve recording paths relative to the supplied manifest."""
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or not manifest:
        raise ValueError("Expected a nonempty object mapping language names to references")
    references = {}
    for language, reference in manifest.items():
        if (not language.strip() or not isinstance(reference, dict)
                or any(not isinstance(reference.get(k), str) or not reference[k].strip()
                       for k in ("audio", "text"))):
            raise ValueError("Each language needs a reference recording and transcript")
        audio = (path.parent / reference["audio"]).resolve()
        if not audio.is_file():
            raise ValueError("Reference audio is missing")
        references[language] = {"audio": audio, "text": reference["text"]}
    return references


class Synthesizer:
    def __init__(self, *, cpu_threads: int | None = None, fast_decode: bool = True, cuda_graph: bool = True,
                 prompt_cache_dir: Path | None = None,
                 reference_manifest: Path, lexicon: Path | None = None,
                 talker_fast_path: bool = True, norm_graph: bool = True, rope_cache: bool = True,
                 suppression_cache: bool = True):
        if cpu_threads is not None and (type(cpu_threads) is not int or cpu_threads < 1):
            raise ValueError("cpu_threads must be a positive integer")
        self.model = None
        self.prompts = {}
        self.prompt_sources = {}
        self.cpu_threads = cpu_threads
        self.fast_decode = fast_decode
        self.cuda_graph = cuda_graph
        self.talker_fast_path = fast_decode and talker_fast_path
        self.norm_graph = fast_decode and cuda_graph and norm_graph
        self.rope_cache = fast_decode and rope_cache
        self.suppression_cache = fast_decode and suppression_cache
        self.talker_acceleration = {"enabled": False, "reason": "No synthesis yet",
                                    "prefill_calls": 0, "decode_calls": 0, "fallback_calls": 0}
        self.prompt_cache_dir = prompt_cache_dir
        self.acceleration = {"enabled": False, "reason": "Model not loaded"}
        self.last_metrics = None
        from pronunciation import load_pronunciation_policy
        self.pronunciation_policy = load_pronunciation_policy(lexicon)
        self.pronunciation_enabled = lexicon is not None
        self.references = load_references(Path(reference_manifest))
        self.state = "idle"
        self.error = None

    def load(self):
        if self.model is not None:
            return
        self.state = "loading"
        import torch
        from qwen_tts import Qwen3TTSModel

        if self.cpu_threads is not None:
            torch.set_num_threads(self.cpu_threads)
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("This backend requires a CUDA device with bfloat16 support.")
        self.model = Qwen3TTSModel.from_pretrained(
            str(MODEL_PATH), device_map="cuda:0", dtype=torch.bfloat16,
            attn_implementation="sdpa", local_files_only=True,
        )
        if self.fast_decode:
            from fast_decode import install_fast_decode
            self.acceleration = install_fast_decode(self.model)
            if self.cuda_graph and self.acceleration.get("enabled"):
                from residual_graph import install_residual_graph
                install_residual_graph(self.model)
                if self.norm_graph:
                    from norm_graph import install_norm_graph
                    install_norm_graph(self.model)
            if self.rope_cache and self.acceleration.get("enabled"):
                from rope_cache import install_rope_cache
                install_rope_cache(self.model)
            if self.suppression_cache and self.acceleration.get("enabled"):
                from suppression_cache import install_suppression_cache
                install_suppression_cache(self.model)
        else:
            self.acceleration = {"enabled": False, "reason": "Disabled by configuration"}
        self.state = "idle"

    def prepare_prompt(self, language):
        """Reuse an exact prompt in memory or from a reference/version-keyed cache."""
        if language in self.prompts:
            return self.prompts[language], "memory"
        import soundfile as sf
        import torch
        from safetensors import SafetensorError
        from prompt_cache import load_prompt, make_identity, store_prompt
        reference = self.references[language]
        identity = make_identity(reference["audio"], reference["text"],
                                 model_id=MODEL_ID, model_revision=MODEL_REVISION,
                                 model_dtype=str(torch.bfloat16))
        items = load_prompt(self.prompt_cache_dir, identity, device=self.model.device) if self.prompt_cache_dir else None
        source = "disk" if items is not None else "encoded"
        if items is None:
            audio, rate = sf.read(reference["audio"], dtype="float32")
            with torch.inference_mode():
                items = self.model.create_voice_clone_prompt(
                    ref_audio=(audio, rate), ref_text=reference["text"], x_vector_only_mode=False)
            if self.prompt_cache_dir:
                try:
                    store_prompt(self.prompt_cache_dir, identity, items)
                except (OSError, ValueError, SafetensorError):
                    # A read-only/full cache must not discard a usable encoded prompt.
                    logger.warning("Could not save voice prompt. Check the cache directory.")
        self.prompts[language] = items
        self.prompt_sources[language] = source
        return items, source

    def status(self):
        if self.model is not None and self.acceleration.get("enabled"):
            from fast_decode import fast_decode_status
            self.acceleration = fast_decode_status(self.model)
        self.acceleration = {**self.acceleration, "talker": dict(self.talker_acceleration)}
        if self.model is not None and self.norm_graph:
            from norm_graph import norm_graph_status
            self.acceleration["norm_graph"] = norm_graph_status(self.model)
        else:
            self.acceleration["norm_graph"] = {"enabled": False}
        if self.model is not None and self.rope_cache:
            from rope_cache import rope_cache_status
            self.acceleration["rope_cache"] = rope_cache_status(self.model)
        else:
            self.acceleration["rope_cache"] = {"enabled": False}
        if self.model is not None and self.suppression_cache:
            from suppression_cache import suppression_cache_status
            self.acceleration["suppression_cache"] = suppression_cache_status(self.model)
        else:
            self.acceleration["suppression_cache"] = {"enabled": False}
        return {"state": self.state, "model": MODEL_ID, "loaded": self.model is not None,
                "acceleration": self.acceleration, "cpu_threads": self.cpu_threads,
                "last_metrics": self.last_metrics}

    def validate(self, text, language, seed):
        if not isinstance(language, str) or language not in self.references:
            raise ValueError("Supply a language listed in the reference manifest")
        if type(seed) is not int or not 0 <= seed < 2 ** 31:
            raise ValueError("seed must be an integer from 0 to 2147483647")
        chunks(text)

    def synthesize(self, text: str, language: str, output: Path, seed: int = 42,
                   apply_pronunciation: bool | None = None):
        self.validate(text, language, seed)
        output = Path(output).resolve()
        if output.suffix.lower() != ".wav":
            raise ValueError("Choose a WAV output file")
        if any(ref["audio"] == output for ref in self.references.values()):
            raise ValueError("Choose an output separate from the reference audio")
        enabled = self.pronunciation_enabled if apply_pronunciation is None else apply_pronunciation
        if type(enabled) is not bool:
            raise ValueError("apply_pronunciation must be a boolean")
        spoken = self.pronunciation_policy.apply(text, language)["spoken_text"] if enabled else text
        parts = chunks(spoken, max_input_chars=2000)
        total_started = time.monotonic()
        self.error = None
        try:
            self.load()
            load_seconds = time.monotonic() - total_started
            self.state = "generating"
            import numpy as np
            import soundfile as sf
            import torch

            started = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            prompt_started = time.monotonic()
            prompt, prompt_source = self.prepare_prompt(language)
            prompt_seconds = time.monotonic() - prompt_started
            waveforms = []
            part_metrics = []
            self.talker_acceleration = {"enabled": False, "reason": "Disabled by configuration",
                                        "prefill_calls": 0, "decode_calls": 0, "fallback_calls": 0}
            for index, part in enumerate(parts):
                torch.manual_seed(seed + index)
                part_started = time.monotonic()
                with torch.inference_mode():
                    if self.talker_fast_path:
                        from talker_sync import unpadded_talker_forward
                        talker_context = unpadded_talker_forward(self.model)
                    else:
                        talker_context = nullcontext({"enabled": False, "reason": "Disabled by configuration"})
                    with talker_context as talker_stats:
                        wavs, rate = self.model.generate_voice_clone(
                            text=part, language=language,
                            voice_clone_prompt=prompt,
                            max_new_tokens=900,
                        )
                self.talker_acceleration.update(enabled=talker_stats["enabled"], reason=talker_stats["reason"])
                for metric in ("prefill_calls", "decode_calls", "fallback_calls"):
                    self.talker_acceleration[metric] += talker_stats.get(metric, 0)
                wav = np.asarray(wavs[0], dtype=np.float32).reshape(-1)
                if not np.isfinite(wav).all() or len(wav) < rate / 5:
                    raise RuntimeError("Model returned invalid or empty audio")
                if float(np.sqrt(np.mean(wav ** 2))) < 1e-5:
                    raise RuntimeError("Model returned silent audio")
                if len(wav) / rate >= 70:
                    raise RuntimeError("Generation reached its duration bound; try shorter text")
                if index:
                    waveforms.append(np.zeros(round(rate * 0.18), dtype=np.float32))
                waveforms.append(wav)
                part_metrics.append({"duration_seconds": len(wav) / rate,
                                     "generation_seconds": time.monotonic() - part_started})
            postprocess_started = time.monotonic()
            output.parent.mkdir(exist_ok=True, parents=True)
            with tempfile.TemporaryDirectory(prefix=".tts-", dir=output.parent) as temporary:
                raw = Path(temporary) / "raw.wav"
                target = Path(temporary) / "normalized.wav"
                sf.write(raw, np.concatenate(waveforms), rate, subtype="PCM_16")
                subprocess.run([
                    "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", str(raw),
                    "-af", "loudnorm=I=-18:TP=-1.5:LRA=11", "-ar", str(rate),
                    "-ac", "1", "-map_metadata", "-1", "-fflags", "+bitexact", "-c:a", "pcm_s16le", str(target),
                ], check=True)
                os.replace(target, output)
            audio, rate = sf.read(output, dtype="float32")
            elapsed = time.monotonic() - started
            timings = {"model_load_seconds": load_seconds, "prompt_seconds": prompt_seconds,
                       "decode_seconds": sum(p["generation_seconds"] for p in part_metrics),
                       "postprocess_seconds": time.monotonic() - postprocess_started,
                       "total_seconds": time.monotonic() - total_started}
            self.status()  # Snapshot actual fast-path/fallback counters in the record.
            self.last_metrics = {
                "sample_rate": rate,
                "duration_seconds": len(audio) / rate, "generation_seconds": elapsed,
                "real_time_factor": elapsed / (len(audio) / rate),
                "peak_dbfs": float(20 * np.log10(max(float(np.max(np.abs(audio))), 1e-9))),
                "peak_cuda_allocated_mb": torch.cuda.max_memory_allocated() / 1024 ** 2,
                "timings": timings, "prompt_source": prompt_source, "chunks": part_metrics,
            }
            self.state = "idle"
            return self.last_metrics
        except Exception as exc:
            self.state, self.error = "error", type(exc).__name__
            raise


def add_engine_arguments(parser):
    parser.add_argument("--references", type=Path, required=True, help="Local JSON voice references")
    parser.add_argument("--lexicon", type=Path, help="Optional pronunciation rules")
    parser.add_argument("--prompt-cache", type=Path, help="Optional private prompt cache directory")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--no-fast-decode", action="store_true")
    parser.add_argument("--no-cuda-graph", action="store_true")
    parser.add_argument("--no-fast-talker", action="store_true")
    parser.add_argument("--no-norm-graph", action="store_true")
    parser.add_argument("--no-rope-cache", action="store_true")
    parser.add_argument("--no-suppression-cache", action="store_true")


def create_engine(args):
    return Synthesizer(reference_manifest=args.references, lexicon=args.lexicon,
                       prompt_cache_dir=args.prompt_cache, cpu_threads=args.threads,
                       fast_decode=not args.no_fast_decode, cuda_graph=not args.no_cuda_graph,
                       talker_fast_path=not args.no_fast_talker, norm_graph=not args.no_norm_graph,
                       rope_cache=not args.no_rope_cache, suppression_cache=not args.no_suppression_cache)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_engine_arguments(parser)
    parser.add_argument("--language", default="Auto", help="Reference key supported by the model")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", required=True, type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--text", help="Text to synthesize, defaults to standard input")
    source.add_argument("--text-file", type=Path)
    args = parser.parse_args()
    text = args.text
    if args.text_file:
        text = args.text_file.read_text(encoding="utf-8")
    elif text is None:
        text = sys.stdin.read(501)
    try:
        metrics = create_engine(args).synthesize(text, args.language, args.output, seed=args.seed)
    except (ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
