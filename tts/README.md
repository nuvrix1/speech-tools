# Reference-based text to speech

Use a short recording and its transcript to generate speech with Qwen3-TTS. Run a command for a single WAV file or keep the model loaded with the local web form.

## Install

Use Python 3.12, FFmpeg with FFprobe, SoX and a CUDA device with bfloat16 support. Install a matching CUDA build of PyTorch if your environment requires one. The last command downloads the pinned public model and tokenizer from Hugging Face.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python download_model.py
```

## Add a voice

Use only recordings you have permission to use for synthetic speech. Create a private directory with a clean mono recording named `reference.wav` and a UTF-8 file named `voices.json`. Replace the example transcript with exactly what the speaker says.

```json
{
  "Auto": {
    "audio": "reference.wav",
    "text": "A short sample."
  }
}
```

Recording paths are relative to the JSON file. The default key `Auto` lets the model select a language. To choose a language explicitly, add an entry with a model-supported language name and supply the same key via `--language` or the form. No voices, samples or pronunciation dictionaries are bundled.

## Generate audio

Set `VOICE_DIR` to a private directory outside the source tree that contains your reference files. From the project directory, run

```sh
printf '%s' 'This is a test.' | python synthesize.py --references "$VOICE_DIR/voices.json" --output "$VOICE_DIR/speech.wav"
```

The CLI reads up to 500 characters from standard input, `--text-file` or `--text`. Use standard input or a file to keep text out of process arguments. Generation splits long text into chunks, checks for silent or invalid audio, then normalizes and replaces the chosen WAV. Standard output contains timing and signal measurements. The CLI writes no transcript or metadata file.

The local form serves one synthesis request at a time. Start it with

```sh
python server.py --references "$VOICE_DIR/voices.json"
```

Open the printed loopback URL. The server returns a WAV directly, removes temporary audio and keeps prepared voice prompts in memory until shutdown. Local clients can also POST JSON such as `{"text":"This is a test."}` to `/api/synthesize`. The service has no authentication. Run it only on a trusted machine and keep its port private.

## Settings and private data

- `--prompt-cache "$VOICE_DIR/prompts"` enables a persistent safetensors cache. It contains transcripts, speaker embeddings and audio codes. Leave it off for memory-only caching.
- `--lexicon "$VOICE_DIR/rules.json"` enables literal pronunciation substitutions. Longest overlapping matches win. The optional `whole_words` and `ignore_case` flags default to false.
- `--no-fast-decode` uses the stock decoder. The default optimization adapters check package versions and supported call shapes. Use `--no-cuda-graph` to keep the eager decoding optimizations without CUDA graphs.
- Keep reference recordings, text, settings, generated audio, caches and logs private. Keep generated files outside the source tree.

An example pronunciation file is

```json
{
  "version": 1,
  "rules": [
    {
      "id": "abbreviation",
      "language": "Auto",
      "source": "ABC",
      "replacement": "A B C",
      "reason": "Spell out letters",
      "whole_words": true,
      "enabled": true
    }
  ]
}
```

## License and credits

This package uses the [Apache License, Version 2.0](LICENSE). The acceleration
modules identify changes to code from two Apache-licensed projects.

- [Transformers 4.57.3](https://pypi.org/project/transformers/4.57.3/). Copyright 2018- The Hugging Face team. All rights reserved.
- [Qwen3-TTS 0.1.1](https://pypi.org/project/qwen-tts/0.1.1/). Copyright 2026 Alibaba Cloud.

Review the [model card](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base)
before using the separately downloaded model. Obtain permission to use any reference voice.
