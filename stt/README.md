# Local speech transcription

Convert media to UTF-8 transcripts and SRT subtitles. The folder command
resumes verified files. The long recording command can reuse individual audio
chunks after an interruption. A local Gradio interface supports audio upload,
microphone input, batches and long recordings.

## Install

Use a fresh Python 3.11 or 3.12 environment on Linux. Install FFmpeg and
FFprobe for compressed media. The CPU configuration uses an INT8 ONNX model
for text only.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-cpu.txt
python transcribe_folder.py media --model "Qwen3-ASR-0.6B ONNX" --device cpu --no-timestamps --output-directory results
```

Supply a local folder in place of `media`. The first transcription may
download model files from Hugging Face. Review the licenses for the selected
models before use. With weights cached, pass `--offline` or set
`STT_OFFLINE=1` and `HF_HUB_OFFLINE=1` to require local weights.

For Qwen3-ASR with forced alignment, CUDA graph decoding, or faster-whisper,
install `requirements.txt` in a separate environment with Git available.
For native Transformers Qwen inference, use `requirements-native.txt` in
its own environment and pass `--backend native`. The dependency sets
require different Transformers versions.

## Use

```sh
python app.py
python transcribe_folder.py media --output-directory results --dry-run
python transcribe_folder.py media --output-directory results --model "Whisper large-v3"
python recording_runner.py clip.wav --output-directory results/clip
```

- The interface listens on loopback. Select a model installed in your
  environment. Choose `Qwen3-ASR-0.6B ONNX` and disable subtitles for
  the CPU configuration.
- The folder command processes files directly inside the given directory.
  Without `--output-directory`, transcripts go beside the source files.
  Use `--dry-run` to inspect the queue without loading a model.
- The recording command requires CUDA and `nvidia-smi`. The default device
  is GPU 0. Set `--min-free-mib` and `--max-gpu-utilization` to impose
  capacity limits before loading weights.
- Language detection is automatic. Pass `--language` with the selected
  model's language name for Qwen or a supported code for Whisper.
  `--context` supplies optional vocabulary. Check subtitles against the
  recording, especially for quiet passages and repeated text.
- The default model in the full environment is Qwen3-ASR-1.7B. Use
  `--model` to change it. Pass `--no-timestamps` to skip alignment.
  Use `--help` on each command to see supported options.

## Data handling

Media stays on the machine during recognition. Keep output directories,
temporary uploads, downloaded files, transcripts and terminal logs private.
They can include source paths, speech, timestamps and model metadata.
Single-file downloads use private temporary directories removed at normal process exit. Gradio maintains its own local cache. Batch and long recording exports from
the interface go under `results/`. CLI file journals store the hash of the
context hint. Recording checkpoints contain recognized text. Resume requires
matching audio, settings and model revisions. Use `--no-resume` to skip
reuse. The recording command still checkpoints eligible new chunks.

## Licenses

The [MIT License](LICENSE) covers this package except for `gpu_features.py`.
The graph adapter in `graph_runtime.py` includes code adapted from
[faster-qwen-asr](https://github.com/andimarafioti/faster-qwen-asr/blob/e8d4a8ac336561e11ee4952ff04bf33142a74678/faster_qwen_asr/torch_backend.py).
Its MIT notice is included in the project license.

The GPU feature extractor in `gpu_features.py` adapts
[Transformers' Whisper extractor](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/whisper/feature_extraction_whisper.py)
under the [Apache License, Version 2.0](licenses/Apache-2.0.txt).
Model weights and runtime dependencies are distributed separately.
