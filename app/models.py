from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class SyllableTiming:
    text: str
    normalized: str
    start: float
    end: float
    line_index: int
    word_index: int
    syllable_index: int
    rhyme_key: str | None = None
    color_group: int | None = None


@dataclass
class WordTiming:
    text: str
    normalized: str
    start: float
    end: float
    line_index: int
    word_index: int
    syllables: list[SyllableTiming] = field(default_factory=list)


@dataclass
class LineLayout:
    index: int
    text: str
    start: float
    end: float
    syllables: list[SyllableTiming]


@dataclass
class RenderResult:
    video_path: Path
    transcript_text: str
    timing_mode: str
    whisper_device: str
    gpu_summary: str


@dataclass
class JobState:
    job_id: str
    status: str = "queued"
    message: str = "Queued"
    video_path: str | None = None
    transcript_text: str | None = None
    timing_mode: str | None = None
    whisper_device: str | None = None
    gpu_summary: str | None = None
