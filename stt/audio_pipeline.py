"""Decode media into bounded, continuous chunks suitable for local ASR.

SoundFile reads verified mono 16 kHz WAV/FLAC directly; FFmpeg handles other
decoding, channel layouts, and resampling without loading the whole recording.
Chunk boundaries move into nearby quiet audio when possible; no samples are
trimmed, repeated, or padded, so offsets remain absolute media timestamps.
"""

from __future__ import annotations

import math
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Iterator

import numpy as np


_READ_BYTES = 64 * 1024
_QUIET_RMS = 0.01  # -40 dBFS for normalized PCM.
_ERROR_BYTES = 8192
_SOUNDFILE_SUBTYPES = {
    "WAV": {"PCM_U8", "PCM_16", "PCM_24", "PCM_32", "FLOAT", "DOUBLE"},
    "FLAC": {"PCM_S8", "PCM_16", "PCM_24"},
}


class _SoundFileUnavailable(RuntimeError):
    """The fast path cannot safely decode this file before emitting audio."""


def _validate_sample_rate(sample_rate: int) -> None:
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, (int, np.integer)) or sample_rate <= 0:
        raise ValueError("sample_rate must be a positive integer")


def find_quiet_boundary(audio: np.ndarray, sample_rate: int = 16000) -> int:
    """Return a positive cut index at or before the end of mono ``audio``.

    Search the final three seconds for a quiet 100 ms window. Cumulative sums
    make this linear in the search length, without allocating overlapping
    windows. Prefer the latest minimum-energy window and cut at its center.
    If the final window is already quiet, or no quiet window exists, use the
    hard cap. Short audio also uses the hard cap. Input samples are unchanged.
    """
    _validate_sample_rate(sample_rate)
    samples = np.asarray(audio)
    if samples.ndim != 1 or samples.size == 0:
        raise ValueError("audio must contain at least one mono sample")

    sample_count = samples.size
    window = max(1, round(0.1 * sample_rate))
    if sample_count <= window:
        return sample_count

    tail_start = max(0, sample_count - round(3.0 * sample_rate))
    tail = np.asarray(samples[tail_start:], dtype=np.float64)
    cumulative = np.empty(tail.size + 1, dtype=np.float64)
    cumulative[0] = 0.0
    np.cumsum(np.square(tail), out=cumulative[1:])
    energy = (cumulative[window:] - cumulative[:-window]) / window
    minimum = float(np.min(energy))
    quiet_energy = _QUIET_RMS**2
    if not math.isfinite(minimum) or minimum > quiet_energy or energy[-1] <= quiet_energy:
        return sample_count

    # Treat roundoff in the cumulative sum as a tie and select the latest cut.
    tolerance = max(1e-12, abs(minimum) * 1e-9)
    start = int(np.flatnonzero(energy <= minimum + tolerance)[-1])
    return max(1, min(sample_count, tail_start + start + window // 2))


def _decoder_error(stderr_file: object) -> str:
    stderr_file.seek(0, 2)
    size = stderr_file.tell()
    stderr_file.seek(max(0, size - _ERROR_BYTES))
    return stderr_file.read().decode("utf-8", errors="replace").strip()


def _stop_decoder(process: subprocess.Popen) -> None:
    """Reap the decoder, including when the consumer closes its generator."""
    if process.stdout is not None:
        process.stdout.close()
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


def iter_audio_chunks(
    audio_path: str,
    chunk_seconds: float = 30.0,
    sample_rate: int = 16000,
    *,
    decoder: str = "auto",
) -> Iterator[tuple[np.ndarray, float]]:
    """Yield ``(float32 mono PCM, absolute start seconds)`` from local media.

    Every chunk contains at most ``floor(chunk_seconds * sample_rate)``
    samples. Memory use is bounded by that chunk plus a small decoder read
    buffer. ``auto`` directly reads supported mono 16 kHz WAV/FLAC when
    SoundFile is available; ``ffmpeg`` forces the original decoder. Resampling,
    stereo mixing, and other containers always use FFmpeg. Close the iterator
    after early termination to release the decoder.
    Empty files and files without audio samples raise ``ValueError``;
    decoder failures raise ``RuntimeError`` with the FFmpeg error message.
    """
    _validate_sample_rate(sample_rate)
    if decoder not in {"auto", "ffmpeg"}:
        raise ValueError("decoder must be 'auto' or 'ffmpeg'")
    if not math.isfinite(chunk_seconds) or chunk_seconds <= 0:
        raise ValueError("chunk_seconds must be finite and greater than zero")
    max_samples = math.floor(chunk_seconds * sample_rate)
    if max_samples < 1:
        raise ValueError("chunk_seconds must allow at least one audio sample")

    path = Path(audio_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Audio file does not exist: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"Audio file is empty: {path}")

    if decoder == "auto" and sample_rate == 16000:
        stream = _iter_soundfile_chunks(path, max_samples, sample_rate)
        try:
            first_chunk = next(stream)
        except _SoundFileUnavailable:
            stream.close()
        else:
            try:
                yield first_chunk
                del first_chunk
                yield from stream
            finally:
                stream.close()
            return

    yield from _iter_ffmpeg_chunks(path, max_samples, sample_rate)


def _simple_wav(path: Path, reader: object) -> bool:
    """Check uncompressed RIFF framing; unusual/ambiguous WAVs use FFmpeg."""
    with path.open("rb") as source:
        header = source.read(12)
        if len(header) != 12 or header[:4] != b"RIFF" or header[8:] != b"WAVE":
            return False
        riff_end = struct.unpack("<I", header[4:8])[0] + 8
        if riff_end != path.stat().st_size:
            return False
        format_seen = False
        data_seen = False
        block_align = 0
        data_size = 0
        for _ in range(128):
            if source.tell() == riff_end:
                return format_seen and data_seen and data_size == reader.frames * block_align
            chunk = source.read(8)
            if len(chunk) != 8:
                return False
            name, size = struct.unpack("<4sI", chunk)
            end = source.tell() + size
            if end > riff_end:
                return False
            if name == b"fmt ":
                if format_seen or size not in (16, 18):
                    return False
                fmt = source.read(size)
                code, channels, rate, byte_rate, block_align, bits = struct.unpack("<HHIIHH", fmt[:16])
                if (
                    code not in (1, 3) or channels != 1 or rate != 16000
                    or bits not in ((8, 16, 24, 32) if code == 1 else (32, 64))
                    or block_align * 8 != bits or byte_rate != rate * block_align
                    or (size == 18 and fmt[16:] != b"\x00\x00")
                ):
                    return False
                format_seen = True
            elif name == b"data":
                if data_seen or not format_seen or size % block_align:
                    return False
                data_seen, data_size = True, size
            elif name == b"LIST":
                if size < 4 or source.read(4) != b"INFO":
                    return False
            elif name not in (b"JUNK", b"PAD ", b"fact", b"PEAK"):
                return False
            # Some WAV writers omit the final pad byte for odd-sized data.
            source.seek(end + (size % 2 if end < riff_end else 0))
        return False


def _iter_soundfile_chunks(
    path: Path, max_samples: int, sample_rate: int,
) -> Iterator[tuple[np.ndarray, float]]:
    samples_yielded = 0
    try:
        import soundfile as sf
    except (ImportError, OSError) as exc:
        raise _SoundFileUnavailable("SoundFile is unavailable") from exc

    try:
        with sf.SoundFile(path) as reader:
            if (
                reader.channels != 1 or reader.samplerate != sample_rate
                or reader.format not in _SOUNDFILE_SUBTYPES
                or reader.subtype not in _SOUNDFILE_SUBTYPES[reader.format]
                or not reader.seekable()
            ):
                raise _SoundFileUnavailable("Unsupported direct PCM layout")
            if reader.format == "WAV" and not _simple_wav(path, reader):
                raise _SoundFileUnavailable("WAV framing requires FFmpeg")
            if reader.format == "FLAC":
                with path.open("rb") as source:
                    if source.read(4) != b"fLaC":
                        raise _SoundFileUnavailable("FLAC framing requires FFmpeg")
                if reader.frames == 0:
                    # FLAC STREAMINFO may omit its total sample count. Treat
                    # that as unknown length, not proof of an empty recording.
                    raise _SoundFileUnavailable("FLAC frame count is unknown")
            if reader.frames == 0:
                raise ValueError(f"Audio file contains no audio samples: {path}")

            # Reading directly into this reusable array avoids whole-file
            # allocation and a second temporary decoder block. Outputs own
            # their samples so later reads cannot mutate a consumer's chunk.
            buffer = np.empty(min(max_samples, reader.frames), dtype=np.float32)
            pending = 0
            samples_read = 0
            while True:
                while pending < max_samples and samples_read < reader.frames:
                    block = reader.read(out=buffer[pending:])
                    count = len(block)
                    if count == 0:
                        raise RuntimeError("SoundFile reached EOF before the declared audio frame count")
                    pending += count
                    samples_read += count
                if not pending:
                    return
                cut = find_quiet_boundary(buffer[:pending], sample_rate) if pending == max_samples else pending
                chunk = buffer[:cut].copy()
                remaining = pending - cut
                buffer[:remaining] = buffer[cut:pending]
                pending = remaining
                offset = samples_yielded / sample_rate
                samples_yielded += cut
                yield chunk, offset
    except _SoundFileUnavailable:
        raise
    except (RuntimeError, OSError) as exc:
        if samples_yielded == 0:
            raise _SoundFileUnavailable("SoundFile could not decode the audio") from exc
        # Restarting from sample zero here would duplicate already emitted
        # audio. A damaged file must fail instead of switching mid-recording.
        raise RuntimeError(f"SoundFile failed after {samples_yielded} decoded samples: {exc}") from exc


def _iter_ffmpeg_chunks(
    path: Path, max_samples: int, sample_rate: int,
) -> Iterator[tuple[np.ndarray, float]]:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("FFmpeg was not found. Install FFmpeg and add it to PATH.")

    command = [
        ffmpeg, "-nostdin", "-v", "error", "-i", str(path),
        "-f", "f32le", "-ac", "1", "-ar", str(sample_rate), "pipe:1",
    ]
    pending = bytearray()
    max_bytes = max_samples * 4
    samples_yielded = 0
    eof = False

    # stderr cannot fill a pipe and stall decoding. Only its final 8 KiB is
    # read into memory on failure, even for recordings with many decode errors.
    with tempfile.TemporaryFile(mode="w+b") as stderr_file:
        try:
            process = subprocess.Popen(
                command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                stderr=stderr_file,
            )
        except OSError as exc:
            raise RuntimeError(f"Cannot start the FFmpeg audio decoder: {exc}") from exc

        try:
            assert process.stdout is not None
            while True:
                while len(pending) < max_bytes and not eof:
                    data = process.stdout.read(min(_READ_BYTES, max_bytes - len(pending)))
                    if not data:
                        eof = True
                        break
                    pending.extend(data)

                if eof:
                    return_code = process.wait()
                    if return_code != 0:
                        detail = _decoder_error(stderr_file) or f"exit status {return_code}"
                        raise RuntimeError(f"FFmpeg could not decode the audio: {detail}")
                    if len(pending) % 4:
                        raise RuntimeError("FFmpeg returned incomplete float32 audio samples")

                if not pending:
                    if samples_yielded == 0:
                        raise ValueError(f"Audio file contains no audio samples: {path}")
                    return

                audio = np.frombuffer(pending, dtype="<f4")
                cut = find_quiet_boundary(audio, sample_rate) if audio.size == max_samples else audio.size
                chunk = audio[:cut].astype(np.float32, copy=True)
                # Release the view before resizing its underlying byte buffer.
                del audio
                del pending[:cut * 4]
                offset = samples_yielded / sample_rate
                samples_yielded += cut
                yield chunk, offset
        finally:
            _stop_decoder(process)
