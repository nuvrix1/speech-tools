# RVC tools

Train and run retrieval-based voice conversion (RVC) with
[Applio](https://github.com/IAHispano/Applio). Convert individual recordings,
batch jobs by model, and mix vocal stems.

Use recordings and voices you have permission to use. Supply your own audio,
trusted inference weights and matching indexes. Model and dataset licenses
apply separately. Loading untrusted checkpoints or indexes can compromise your
system.

## Setup

Use a Linux shell with Bash, Git, uv, FFmpeg and ffprobe. Run the commands
from this directory.

```sh
bash setup.sh
.venv/bin/python voice.py convert --help
```

Setup checks out a pinned Applio revision in `vendor/Applio`, creates a Python
3.12 virtual environment and downloads the engine's pitch and embedding models.
Training fetches base weights as needed. These steps require network access.
Use a PyTorch build compatible with your compute device.

## Convert audio

Place a trusted v2 ContentVec checkpoint in `models/example/voice.pth`.
Use an index alongside it called `voice.index`, set a different path with
`--index` or disable retrieval with `--no-index`.

```sh
.venv/bin/python voice.py convert work/input.wav output/result.wav --model models/example/voice.pth
.venv/bin/python voice.py cover work/vocals.wav output/mix.wav --model models/example/voice.pth --instrumental work/backing.wav
```

The converter accepts files FFmpeg can decode. It writes a WAV and a JSON
record with hashes and conversion parameters. Set `--pitch` in semitones,
`--index-rate` from 0 to 1 and `--protect` from 0 to 0.5. Existing outputs
require `--overwrite`. For synthesized speech, use the rendered audio as input.

The cover command preserves the converted vocals and mixes them with the
aligned instrumental. It sets mix duration from the instrumental. To separate
a full track first, install audio-separator in a separate environment and
use `--separate`. The first separation downloads the selected model.

```sh
uv venv .separator-venv --python 3.12
uv pip install --python .separator-venv/bin/python 'audio-separator[cpu]==0.44.1'
.venv/bin/python voice.py cover work/song.wav output/cover.wav --model models/example/voice.pth --separate
```

## Train one voice

Start with a clean single-speaker recording. This example reserves three
five-second windows for listening tests and a one-second gap on either side.
Omit `--holdout-seconds` to use all eligible audio.

```sh
.venv/bin/python scripts/prepare_dataset.py --source work/session.wav --output data/clips --holdout-seconds 5
bash train.sh --model-name example --dataset data/clips/train --epochs 10
```

Inspect the segments and rejection reasons in `data/clips/manifest.json`
before training. Energy filters can miss background music or other speakers.
You can also supply a flat folder of pre-segmented mono 40 kHz WAVs of at
least one second each.

Training runs preprocessing, feature extraction, training, FAISS indexing and
export in sequence. Select an individual stage with `--phase preprocess`,
`extract`, `train`, `index` or `export`. To resume, use the same dataset, model
name and batch size, and increase the total epoch target. Use a new model name
when changing the dataset or preprocessing. The wrapper checks source and
feature hashes to prevent accidental reuse.

Logs and intermediate checkpoints live in `reports/training` and `logs`.
Export validates the latest inference weights and index and replaces the
previous export under `models/<model-name>/`. Back up any exports you want
to keep before running another export for that model.

## Batch processing

Create `work/jobs.json` with one object per conversion. Paths are relative to
this directory unless you pass `--base-dir`.

```json
[
  {"input": "work/input.wav", "output": "output/batch.wav", "model": "models/example/voice.pth"}
]
```

```sh
.venv/bin/python scripts/batch_convert.py --jobs work/jobs.json --dry-run
.venv/bin/python scripts/batch_convert.py --jobs work/jobs.json
```

A worker reuses the loaded model for each group and resets the seed per job.
GPU results can vary. Inspect the group reports in `reports/` for errors.

## Local data

Keep inputs under `work/`. Treat generated audio, checkpoints, indexes, manifests,
caches and logs as private. These can contain voices, file paths, content
hashes and other identifying metadata. Inspect files before sharing them.

## License

The wrapper scripts use the [MIT License](LICENSE). Setup downloads Applio separately. Review Applio's [MIT license](https://github.com/IAHispano/Applio/blob/59c113106c0dfff647324ab1a80c286f17b51929/LICENSE) (Copyright (c) 2026 AI Hispano) and [Terms of Use](https://github.com/IAHispano/Applio/blob/59c113106c0dfff647324ab1a80c286f17b51929/TERMS_OF_USE.md) before running setup. Check permission for each model, recording and voice independently.
