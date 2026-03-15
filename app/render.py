from __future__ import annotations

from pathlib import Path

import numpy as np
from moviepy import AudioFileClip, VideoClip
from PIL import Image, ImageColor, ImageDraw, ImageFont

from app.models import LineLayout, SyllableTiming

WIDTH = 1920
HEIGHT = 1080
FPS = 24
BACKGROUND_TOP = "#f1f1f1"
BACKGROUND_BOTTOM = "#dddddd"
TEXT_COLOR = "#111111"
PAST_TEXT_COLOR = "#111111"
ACTIVE_TEXT_COLOR = "#111111"
PALETTE = [
    "#8fd3ff",
    "#ffcb7a",
    "#b8ee9b",
    "#ffb0ca",
    "#fff08a",
    "#b4bcff",
    "#9ee9d0",
    "#ffc993",
]
FONT_PATH = "/usr/share/fonts/redhat/RedHatDisplay-SemiBoldItalic.otf"
MONO_FONT_PATH = "/usr/share/fonts/open-sans/OpenSans-Semibold.ttf"
SIDE_PADDING = 140
WORD_SPACING = 34
SYLLABLE_PADDING_X = 14
SYLLABLE_PADDING_Y = 10
TEXT_BLOCK_WIDTH = WIDTH - 2 * SIDE_PADDING


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (FONT_PATH, MONO_FONT_PATH):
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def hex_to_rgb(color: str) -> tuple[int, int, int]:
    return ImageColor.getrgb(color)


def blend(color_a: str, color_b: str, alpha: float) -> tuple[int, int, int]:
    a = hex_to_rgb(color_a)
    b = hex_to_rgb(color_b)
    return tuple(int(a[i] * (1 - alpha) + b[i] * alpha) for i in range(3))


def draw_gradient(image: Image.Image) -> None:
    draw = ImageDraw.Draw(image)
    top = hex_to_rgb(BACKGROUND_TOP)
    bottom = hex_to_rgb(BACKGROUND_BOTTOM)
    for y in range(HEIGHT):
        ratio = y / max(1, HEIGHT - 1)
        color = tuple(int(top[i] * (1 - ratio) + bottom[i] * ratio) for i in range(3))
        draw.line((0, y, WIDTH, y), fill=color)


def current_line_index(lines: list[LineLayout], t: float) -> int:
    for index, line in enumerate(lines):
        if line.start <= t <= line.end:
            return index
    for index, line in enumerate(lines):
        if t < line.start:
            return max(0, index - 1)
    return max(0, len(lines) - 1)


def scroll_anchor(lines: list[LineLayout], t: float) -> float:
    if not lines:
        return 0.0
    if len(lines) == 1:
        return 0.0
    anchors = [0.5 * (line.start + line.end) for line in lines]
    if t <= anchors[0]:
        span = max(0.001, anchors[1] - anchors[0])
        return max(0.0, (t - anchors[0]) / span)
    for index in range(len(anchors) - 1):
        left = anchors[index]
        right = anchors[index + 1]
        if left <= t <= right:
            span = max(0.001, right - left)
            return index + ((t - left) / span)
    last_span = max(0.001, anchors[-1] - anchors[-2])
    return (len(lines) - 1) + ((t - anchors[-1]) / last_span)


def syllable_state(syllable: SyllableTiming, t: float) -> str:
    if syllable.start <= t <= syllable.end:
        return "active"
    if t > syllable.end:
        return "past"
    return "future"


def syllable_color(syllable: SyllableTiming, t: float) -> tuple[int, int, int]:
    return hex_to_rgb(TEXT_COLOR)


def highlight_fill(syllable: SyllableTiming, t: float) -> tuple[int, int, int] | None:
    if syllable.color_group is None:
        return None
    group_color = PALETTE[syllable.color_group % len(PALETTE)]
    state = syllable_state(syllable, t)
    if state == "active":
        return blend(group_color, "#ffffff", 0.08)
    if state == "past":
        return blend(group_color, "#ffffff", 0.22)
    return blend(group_color, "#ffffff", 0.12)


def highlight_progress(syllable: SyllableTiming, t: float) -> float:
    if syllable.color_group is None:
        return 0.0
    if t <= syllable.start:
        return 0.0
    if t >= syllable.end:
        return 1.0
    duration = max(0.001, syllable.end - syllable.start)
    return max(0.0, min(1.0, (t - syllable.start) / duration))


def line_box_y(target_index: float, actual_index: int, scroll: float) -> int:
    line_height = 100
    base = HEIGHT * 0.26
    return int(base + (actual_index - target_index) * line_height - scroll)


def measure_runs(draw: ImageDraw.ImageDraw, line: LineLayout, font: ImageFont.ImageFont) -> tuple[list[tuple[SyllableTiming, str]], list[int], int]:
    ordered = sorted(line.syllables, key=lambda item: (item.word_index, item.syllable_index))
    runs: list[tuple[SyllableTiming, str]] = []
    widths: list[int] = []
    total_width = 0
    previous_word_index = None
    for syllable in ordered:
        if previous_word_index is not None and syllable.word_index != previous_word_index:
            total_width += WORD_SPACING
        text = syllable.text
        bbox = draw.textbbox((0, 0), text, font=font)
        width = bbox[2] - bbox[0]
        runs.append((syllable, text))
        widths.append(width)
        total_width += width
        previous_word_index = syllable.word_index
    return runs, widths, total_width


def fit_font(draw: ImageDraw.ImageDraw, line: LineLayout, preferred_size: int, minimum_size: int) -> ImageFont.ImageFont:
    for size in range(preferred_size, minimum_size - 1, -4):
        font = load_font(size)
        _, _, total_width = measure_runs(draw, line, font)
        if total_width <= TEXT_BLOCK_WIDTH:
            return font
    return load_font(minimum_size)


def draw_line(
    draw: ImageDraw.ImageDraw,
    line: LineLayout,
    t: float,
    y: int,
) -> None:
    if not line.text.strip():
        return
    font = fit_font(draw, line, 72, 48)
    if not line.syllables:
        draw.text((SIDE_PADDING, y), line.text, font=font, fill=hex_to_rgb(TEXT_COLOR))
        return

    runs, widths, total_width = measure_runs(draw, line, font)
    x = SIDE_PADDING
    previous_word_index = None
    ascent, descent = font.getmetrics()
    text_top = y
    text_bottom = y + ascent + descent
    placements: list[tuple[SyllableTiming, str, int, int]] = []

    for (syllable, text), width in zip(runs, widths):
        if previous_word_index is not None and syllable.word_index != previous_word_index:
            x += WORD_SPACING
        placements.append((syllable, text, x, width))
        x += width
        previous_word_index = syllable.word_index

    for syllable, _, syllable_x, width in placements:
        fill = highlight_fill(syllable, t)
        progress = highlight_progress(syllable, t)
        if fill is None or progress <= 0:
            continue
        left = syllable_x - SYLLABLE_PADDING_X
        top = text_top - SYLLABLE_PADDING_Y
        right = syllable_x + width + SYLLABLE_PADDING_X
        bottom = text_bottom + SYLLABLE_PADDING_Y
        animated_right = left + ((right - left) * progress)
        draw.rounded_rectangle((left, top, animated_right, bottom), radius=8, fill=fill)

    for syllable, text, syllable_x, _ in placements:
        draw.text((syllable_x, y), text, font=font, fill=syllable_color(syllable, t))


def render_video(audio_path: Path, output_path: Path, lines: list[LineLayout]) -> None:
    with AudioFileClip(str(audio_path)) as audio_clip:
        duration = audio_clip.duration

        def make_frame(t: float) -> np.ndarray:
            image = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND_TOP)
            draw_gradient(image)
            draw = ImageDraw.Draw(image)
            focus = scroll_anchor(lines, t)
            target_mid = HEIGHT * 0.58
            active_y = line_box_y(focus, int(focus), 0)
            scroll = active_y - target_mid

            for index, line in enumerate(lines):
                y = line_box_y(focus, index, scroll)
                if y < -120 or y > HEIGHT + 120:
                    continue
                draw_line(draw, line, t, y)
            return np.array(image)

        clip = VideoClip(make_frame, duration=duration).with_audio(audio_clip)
        clip.write_videofile(str(output_path), fps=FPS, codec="libx264", audio_codec="aac", preset="medium")
