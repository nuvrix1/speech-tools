#!/usr/bin/env python3
"""Create segmented WAV clips with energy screening and held-out source windows."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile as sf




def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def frame_rms(samples: np.ndarray, hop: int) -> np.ndarray:
    extra = (-len(samples)) % hop
    padded = np.pad(samples, (0, extra)) if extra else samples
    return np.sqrt(np.mean(padded.reshape(-1, hop) ** 2, axis=1))


def speech_spans(samples: np.ndarray, sr: int, threshold_db: float) -> list[tuple[int, int]]:
    """Retain original speech around >=350 ms low-energy gaps, with 120 ms padding."""
    hop = sr // 50
    silent = frame_rms(samples, hop) < 10 ** (threshold_db / 20)
    edges = np.diff(np.r_[False, silent, False].astype(np.int8))
    gaps = [(int(a * hop), min(len(samples), int(b * hop)))
            for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
            if (b - a) * hop >= int(0.35 * sr)]
    spans = []
    cursor = 0
    pad = int(0.12 * sr)
    for start, end in gaps:
        left = min(len(samples), start + pad)
        if left > cursor:
            spans.append((cursor, left))
        cursor = max(cursor, end - pad)
    if cursor < len(samples):
        spans.append((cursor, len(samples)))
    # Join very short utterances to a nearby utterance without dropping content.
    merged: list[tuple[int, int]] = []
    for start, end in spans:
        if merged and start - merged[-1][1] <= sr and merged[-1][1] - merged[-1][0] < 2 * sr:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged


def segment_spans(samples: np.ndarray, sr: int, threshold_db: float) -> list[tuple[int, int]]:
    result = []
    hop = sr // 50
    rms = frame_rms(samples, hop)
    spans = speech_spans(samples, sr, threshold_db)
    for index, (start, end) in enumerate(spans):
        if end - start < 2 * sr:
            # Pad short utterances with their own original context, never crossing
            # a split boundary or the middle of an adjacent retained silence gap.
            lower = (spans[index - 1][1] + start) // 2 if index else 0
            upper = (end + spans[index + 1][0]) // 2 if index + 1 < len(spans) else len(samples)
            needed = 2 * sr - (end - start)
            start = max(lower, start - needed // 2)
            end = min(upper, max(end, start + 2 * sr))
            start = max(lower, min(start, end - 2 * sr))
        while end - start > 10 * sr:
            first = math.ceil((start + 6 * sr) / hop)
            last = math.floor((start + 10 * sr) / hop)
            # Prefer the quietest 20 ms in the last four seconds of each chunk.
            cut = int((first + np.argmin(rms[first:last])) * hop)
            result.append((start, cut))
            start = cut
        if end > start:
            # A final tail may be short after a max-length split; borrow time
            # from the immediately preceding contiguous chunk where possible.
            if end - start < 2 * sr and result and result[-1][1] == start:
                left_start, _ = result[-1]
                boundary = end - 2 * sr
                if boundary - left_start >= 2 * sr:
                    result[-1] = (left_start, boundary)
                    start = boundary
            result.append((start, end))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New or empty directory")
    parser.add_argument("--holdout-seconds", type=float, default=0.0, help="Reserve three windows of this length")
    parser.add_argument("--threshold-db", type=float, default=-45.0)
    args = parser.parse_args()
    args.sample_rate = 40000
    if not (args.holdout_seconds == 0 or 1 <= args.holdout_seconds < math.inf):
        parser.error("--holdout-seconds must be zero or at least one second per window")
    if not -120 <= args.threshold_db <= 0:
        parser.error("--threshold-db must be between -120 and 0")
    source = args.source.expanduser().resolve()
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        parser.error("Choose an empty --output directory")
    decoded = output / "decoded-source.wav"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-n", "-i", str(source),
                    "-ac", "1", "-ar", str(args.sample_rate), "-c:a", "pcm_s16le", str(decoded)], check=True)
    samples, sr = sf.read(decoded, dtype="float32")
    if sr != args.sample_rate or samples.ndim != 1:
        raise SystemExit("Decoded audio does not match requested mono sample rate.")
    duration = len(samples) / sr
    half = args.holdout_seconds / 2
    heldout = []
    if half:
        if duration * 0.3 < 2 * half + 3:
            parser.error("Recording too short for three validation windows and guard intervals")
        heldout = [(duration * fraction - half, duration * fraction + half) for fraction in (0.2, 0.5, 0.8)]
    windows = []
    cursor = 0.0
    for start, end in heldout:
        windows.append(("train", cursor, start - 1))
        windows.append(("heldout", start, end))
        cursor = end + 1
    windows.append(("train", cursor, duration))
    records, rejected = [], []
    counts = {"train": 0, "heldout": 0}
    seconds = {"train": 0.0, "heldout": 0.0}
    for split in counts:
        (output / split).mkdir(exist_ok=True)
    for split, begin_sec, end_sec in windows:
        first, last = round(begin_sec * sr), min(len(samples), round(end_sec * sr))
        window = samples[first:last]
        for start, end in segment_spans(window, sr, args.threshold_db):
            audio = window[start:end]
            rms = float(np.sqrt(np.mean(audio ** 2)))
            peak = float(np.max(np.abs(audio)))
            clipped = float(np.mean(np.abs(audio) >= 32760 / 32768))
            active = float(np.mean(frame_rms(audio, sr // 50) >= 10 ** (args.threshold_db / 20)))
            common = dict(split=split, source_start_sample=first + start, source_end_sample=first + end,
                          source_start_seconds=(first + start) / sr, source_end_seconds=(first + end) / sr,
                          duration_seconds=len(audio) / sr, rms_dbfs=20 * math.log10(max(rms, 1e-12)),
                          peak=peak, clipped_sample_fraction=clipped, active_frame_fraction=active)
            # Conservative objective exclusions only. This is not human review,
            # diarization, a pronunciation check, or a semantic speech detector.
            reason = ("under_1_second" if len(audio) < sr else
                      "very_low_energy" if rms < 10 ** (-48 / 20) else
                      "under_10_percent_active" if active < 0.10 else
                      "over_1_percent_hard_clipped_samples" if clipped > 0.01 else None)
            if reason:
                rejected.append(dict(common, reason=reason))
                continue
            counts[split] += 1
            seconds[split] += len(audio) / sr
            filename = f"{split}/clip_{counts[split]:04d}_{first + start:010d}.wav"
            path = output / filename
            sf.write(path, audio, sr, subtype="PCM_16")
            records.append(dict(common, file=filename, sha256=sha256(path)))
    manifest = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": {"sha256": sha256(source), "duration_seconds": duration},
        "preparation": {"sample_rate_hz": sr, "channels": 1, "format": "WAV PCM16",
                        "silence_threshold_dbfs": args.threshold_db, "silence_min_seconds": 0.35,
                        "retained_silence_padding_seconds": 0.12, "target_segment_seconds": [2, 10],
                        "normalization": False},
        "split": {"method": "Optional contiguous validation windows at 20%, 50% and 80% of the source",
                  "heldout_source_windows_seconds": heldout, "guard_seconds": 1.0,
                  "training_includes_heldout": False, "counts": counts, "duration_seconds": seconds},
        "segments": records, "rejected": rejected,
        "limitations": ["Energy screening cannot establish single-speaker purity or absence of music or effects."]
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    if not counts["train"]:
        raise SystemExit("No training clips passed the filters. Inspect manifest.json for details.")
    print(json.dumps({"dataset": str(output), "counts": counts, "seconds": seconds, "rejected": len(rejected)}, indent=2))


if __name__ == "__main__":
    main()
