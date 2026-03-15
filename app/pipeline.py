from __future__ import annotations

import json
from pathlib import Path

from pydub import AudioSegment

from app.diagnostics import get_gpu_diagnostics
from app.models import RenderResult
from app.render import render_video
from app.text_processing import (
    align_lyrics_to_transcript,
    build_line_layouts,
    build_word_timings,
    build_lyrics_structure,
    normalize_word,
)


def audio_duration_seconds(audio_path: Path) -> float:
    return len(AudioSegment.from_file(audio_path)) / 1000.0


def transcribe_words(audio_path: Path, model_name: str, language: str | None) -> tuple[list[dict], str]:
    import whisper

    gpu = get_gpu_diagnostics()
    device = "cuda" if gpu["cuda_available"] else "cpu"
    model = whisper.load_model(model_name, device=device)
    result = model.transcribe(str(audio_path), word_timestamps=True, language=language)
    words: list[dict] = []
    for segment in result.get("segments", []):
        for word in segment.get("words", []):
            normalized = normalize_word(word.get("word", ""))
            if not normalized:
                continue
            words.append(
                {
                    "text": word["word"].strip(),
                    "normalized": normalized,
                    "start": float(word["start"]),
                    "end": float(word["end"]),
                }
            )
    return words, device


def render_project(
    audio_path: Path,
    output_dir: Path,
    lyrics_text: str | None,
    whisper_model: str,
    language: str | None,
) -> RenderResult:
    output_dir.mkdir(parents=True, exist_ok=True)
    duration = audio_duration_seconds(audio_path)
    transcript_words: list[dict] = []
    transcript_failed = False
    whisper_device = "not-run"
    gpu = get_gpu_diagnostics()

    try:
        transcript_words, whisper_device = transcribe_words(audio_path, whisper_model, language)
    except Exception:
        transcript_failed = True

    if not lyrics_text:
        if not transcript_words:
            raise RuntimeError("Lyrics are required unless a local Whisper model is available for transcription.")
        lyrics_text = rebuild_lyrics_from_transcript(transcript_words)

    lyric_structure = build_lyrics_structure(lyrics_text)
    lyric_words = [word for line in lyric_structure for word in line["words"]]
    if not lyric_words:
        raise RuntimeError("No lyric words were found in the provided text.")

    if transcript_words:
        word_timings = align_lyrics_to_transcript(lyric_words, transcript_words, duration)
        timing_mode = "whisper-aligned"
    else:
        word_timings = align_lyrics_to_transcript(lyric_words, [], duration)
        timing_mode = "duration-fallback"
        if transcript_failed:
            timing_mode += " (whisper unavailable)"

    words = build_word_timings(lyrics_text, word_timings)
    lines = build_line_layouts(lyrics_text, words)
    video_path = output_dir / "render.mp4"
    render_video(audio_path, video_path, lines)
    metadata = {
        "timing_mode": timing_mode,
        "lyrics_text": lyrics_text,
        "transcript_word_count": len(transcript_words),
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    return RenderResult(
        video_path=video_path,
        transcript_text=lyrics_text,
        timing_mode=timing_mode,
        whisper_device=whisper_device,
        gpu_summary=str(gpu["summary"]),
    )


def rebuild_lyrics_from_transcript(transcript_words: list[dict], line_length: int = 7) -> str:
    chunks = []
    current = []
    for word in transcript_words:
        current.append(word["text"])
        if len(current) >= line_length:
            chunks.append(" ".join(current))
            current = []
    if current:
        chunks.append(" ".join(current))
    return "\n".join(chunks)
