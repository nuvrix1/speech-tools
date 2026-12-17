"""Local transcription for microphone audio and uploaded media."""

from __future__ import annotations

import os
from contextlib import ExitStack
import atexit
from pathlib import Path
import tempfile

from asr_backend import DEFAULT_MODEL, MODEL_IDS, engine
from batch_runner import BatchJournal, JournalError, build_batch_request, file_sha256
from output_utils import MEDIA_EXTENSIONS, render_transcript, write_transcription_outputs


# Downloads remain available while the local app is running.
_downloads = ExitStack()
atexit.register(_downloads.close)


def _media(path):
    if not path or not Path(path).is_file():
        raise ValueError("Select a recording or upload audio.")
    source = Path(path)
    if source.suffix.lower() not in MEDIA_EXTENSIONS:
        raise ValueError("Select a supported audio or video file.")
    return source


def process_audio(audio_file, model, language="auto", timestamps=True, context="", speech_filter=False):
    source = _media(audio_file)
    result = engine.transcribe(str(source), model, language, timestamps=timestamps,
                               context=context or "", speech_filter="silero" if speech_filter else "off")
    directory = Path(_downloads.enter_context(tempfile.TemporaryDirectory(prefix="stt-")))
    txt, srt = write_transcription_outputs(result, directory, source.stem, timestamps=timestamps)
    return render_transcript(result, timestamps=timestamps), str(txt), str(srt) if srt else None


def process_batch(files, model, language="auto", timestamps=True, context="", speech_filter=False, resume=True):
    sources = [_media(path) for path in (files or [])]
    if not sources:
        raise ValueError("Upload at least one recording.")
    output = Path("results/batch").resolve()
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    journal = BatchJournal(output) if resume else None
    downloads, errors = [], []

    def request():
        return build_batch_request(engine.config, model, language, timestamps, context or "", speech_filter, engine=engine)

    for source in sources:
        try:
            cached = ticket = None
            if journal:
                try:
                    ticket = journal.prepare(source, request())
                    cached = journal.lookup(ticket)
                except (JournalError, OSError) as exc:
                    errors.append(f"{source.name} - Cannot reuse earlier output. {exc}")
            if cached:
                txt, srt = cached.txt_path, cached.srt_path
            else:
                result = engine.transcribe(str(source), model, language, timestamps=timestamps,
                                           context=context or "", speech_filter="silero" if speech_filter else "off")
                txt, srt = write_transcription_outputs(result, output, source.stem, timestamps=timestamps)
                if journal and ticket:
                    try:
                        journal.record_success(ticket, txt, srt, request=request())
                    except (JournalError, OSError) as exc:
                        errors.append(f"{source.name} - Cannot save resume data. {exc}")
            downloads.extend(str(path) for path in (txt, srt) if path)
        except Exception as exc:
            errors.append(f"{source.name} - {exc}")
        yield list(downloads), "\n".join(errors)


def process_recording(path, model, language="auto", timestamps=True, context="", speech_filter=False, resume=True):
    from dataclasses import replace
    from asr_backend import ASREngine
    from recording_runner import run_recording

    source = _media(path)
    config = replace(engine.config, device="cuda", boundary_overlap_seconds=0,
                     speech_filter="silero" if speech_filter else "off")
    output = Path("results/recordings").resolve() / file_sha256(source)
    with engine._lock:
        engine.close()
        session = ASREngine(config)
        try:
            report = run_recording(source, session, output, model, language, timestamps=timestamps,
                                   context=context or "", resume=resume)
        finally:
            session.close()
    return [str(file) for file in (report.txt_path, report.srt_path, report.report_path) if file]


def build_demo():
    os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
    import gradio as gr

    with gr.Blocks(title="Speech to text", analytics_enabled=False) as demo:
        with gr.Row():
            model = gr.Dropdown(choices=list(MODEL_IDS), value=DEFAULT_MODEL, label="Model")
            language = gr.Textbox(value="auto", label="Language", info="Use the model's language name or code.")
            timestamps = gr.Checkbox(value=True, label="SRT subtitles")
        with gr.Accordion("Options", open=False):
            context = gr.Textbox(label="Vocabulary or context")
            speech_filter = gr.Checkbox(value=engine.config.speech_filter == "silero", label="Filter silence")
            resume = gr.Checkbox(value=True, label="Reuse verified batch and recording checkpoints")
            unload = gr.Button("Unload model")
        shared = [model, language, timestamps, context, speech_filter]
        queue = dict(concurrency_id="stt", concurrency_limit=1)
        with gr.Tab("Audio"):
            clip = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Audio")
            run = gr.Button("Transcribe", variant="primary")
            transcript = gr.Textbox(label="Transcript", lines=12, interactive=False)
            with gr.Row():
                txt = gr.File(label="Text", interactive=False)
                srt = gr.File(label="Subtitles", interactive=False)
            run.click(process_audio, [clip, *shared], [transcript, txt, srt], **queue)
        with gr.Tab("Batch"):
            files = gr.File(label="Media", file_types=sorted(MEDIA_EXTENSIONS), file_count="multiple")
            batch = gr.Button("Transcribe files", variant="primary")
            results = gr.File(label="Downloads", file_count="multiple", interactive=False)
            errors = gr.Textbox(label="Errors", interactive=False)
            batch.click(process_batch, [files, *shared, resume], [results, errors], **queue)
        with gr.Tab("Long recording"):
            media = gr.File(label="Recording", file_types=sorted(MEDIA_EXTENSIONS))
            start = gr.Button("Transcribe with CUDA", variant="primary")
            exports = gr.File(label="Downloads", file_count="multiple", interactive=False)
            start.click(process_recording, [media, *shared, resume], exports, **queue)
        unload.click(engine.close, inputs=[], outputs=[], **queue)
    return demo.queue(default_concurrency_limit=1)


if __name__ == "__main__":
    build_demo().launch(server_name="127.0.0.1", share=False, inbrowser=False)
