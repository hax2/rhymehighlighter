from __future__ import annotations

import re
from collections import defaultdict
from difflib import SequenceMatcher

import cmudict
import pronouncing
import pyphen

from app.models import LineLayout, SyllableTiming, WordTiming

_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?")
_VOWEL_RE = re.compile(r"[AEIOU].*\d")
_PYHYPHEN = pyphen.Pyphen(lang="en_US")
_CMUDICT = cmudict.dict()
_LETTER_VOWELS = "aeiouy"
_ORTHOGRAPHIC_VOWELS = [
    ("eau", "OW"),
    ("ough", "OW"),
    ("ee", "IY"),
    ("ea", "IY"),
    ("oo", "UW"),
    ("ow", "OW"),
    ("oa", "OW"),
    ("ie", "IY"),
    ("igh", "AY"),
    ("ai", "EY"),
    ("ay", "EY"),
    ("oi", "OY"),
    ("oy", "OY"),
    ("au", "AO"),
    ("aw", "AO"),
    ("ou", "AW"),
    ("oo", "UW"),
    ("a", "AH"),
    ("e", "EH"),
    ("i", "IH"),
    ("o", "OW"),
    ("u", "UH"),
    ("y", "IY"),
]


def normalize_word(word: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", word.lower())


def extract_word_tokens(text: str) -> list[tuple[str, int]]:
    tokens: list[tuple[str, int]] = []
    for match in _WORD_RE.finditer(text):
        tokens.append((match.group(0), match.start()))
    return tokens


def split_phones_into_syllables(phone_string: str) -> list[list[str]]:
    syllables: list[list[str]] = []
    current: list[str] = []
    seen_vowel = False
    for phone in phone_string.split():
        is_vowel = bool(_VOWEL_RE.match(phone))
        if is_vowel and seen_vowel:
            syllables.append(current)
            current = [phone]
            seen_vowel = True
            continue
        current.append(phone)
        if is_vowel:
            seen_vowel = True
    if current:
        syllables.append(current)
    return syllables or [[phone] for phone in phone_string.split()]


def syllable_count_for_word(word: str) -> int:
    phones = lookup_phones(word)
    if phones:
        return max(1, len(split_phones_into_syllables(phones)))
    segments = orthographic_syllable_parts(word)
    if segments:
        return len(segments)
    inserted = _PYHYPHEN.inserted(word)
    return max(1, inserted.count("-") + 1 if inserted else 1)


def lookup_phones(word: str) -> str | None:
    normalized = normalize_word(word)
    if not normalized:
        return None
    candidates = pronouncing.phones_for_word(normalized)
    if candidates:
        return candidates[0]
    entries = _CMUDICT.get(normalized)
    if entries:
        return entries[0]
    return None


def split_text_by_syllables(word: str, syllable_count: int) -> list[str]:
    orthographic = orthographic_syllable_parts(word)
    if len(orthographic) == syllable_count and orthographic:
        return orthographic
    inserted = _PYHYPHEN.inserted(word)
    if inserted:
        parts = inserted.split("-")
    else:
        parts = [word]

    if len(parts) == syllable_count:
        return parts
    if len(parts) > syllable_count:
        merged = parts[: syllable_count - 1]
        merged.append("".join(parts[syllable_count - 1 :]))
        return merged

    if syllable_count == 1:
        return [word]

    indices = [round(i * len(word) / syllable_count) for i in range(syllable_count + 1)]
    pieces = [word[indices[i] : indices[i + 1]] for i in range(syllable_count)]
    pieces = [piece or word[min(i, len(word) - 1)] for i, piece in enumerate(pieces)]
    return pieces


def rhyme_keys_for_word(word: str) -> list[str | None]:
    phones = lookup_phones(word)
    if not phones:
        return orthographic_rhyme_keys(word)
    keys: list[str | None] = []
    for syllable in split_phones_into_syllables(phones):
        vowel = next((re.sub(r"\d", "", phone) for phone in syllable if _VOWEL_RE.match(phone)), None)
        keys.append(vowel)
    return keys


def orthographic_syllable_parts(word: str) -> list[str]:
    cleaned = re.sub(r"[^A-Za-z]", "", word)
    if not cleaned:
        return [word]

    indices = [index for index, char in enumerate(cleaned.lower()) if char in _LETTER_VOWELS]
    if len(indices) <= 1:
        return [word]

    parts = []
    start = 0
    for vowel_index, current in enumerate(indices):
        next_vowel = indices[vowel_index + 1] if vowel_index + 1 < len(indices) else len(cleaned)
        split_at = current + 1
        cluster = cleaned[split_at:next_vowel]
        if vowel_index + 1 < len(indices):
            if len(cluster) > 1:
                split_at += len(cluster) - 1
            elif len(cluster) == 1 and cluster.lower() in {"x"}:
                split_at += 1
        parts.append(cleaned[start:split_at])
        start = split_at
    if start < len(cleaned):
        parts[-1] += cleaned[start:]
    return [part for part in parts if part]


def orthographic_rhyme_keys(word: str) -> list[str | None]:
    parts = orthographic_syllable_parts(word)
    keys = []
    for part in parts:
        lowered = part.lower()
        vowel_cluster = None
        for pattern, label in _ORTHOGRAPHIC_VOWELS:
            if pattern in lowered:
                vowel_cluster = label
                break
        if vowel_cluster is None:
            match = re.search(r"[aeiouy]+", lowered)
            vowel_cluster = match.group(0).upper() if match else normalize_word(part)[:3].upper() or None
        keys.append(vowel_cluster)
    return keys


def build_lyrics_structure(lyrics_text: str) -> list[dict]:
    lines: list[dict] = []
    for line_index, raw_line in enumerate(lyrics_text.splitlines()):
        words = []
        for word_index, (word, char_start) in enumerate(extract_word_tokens(raw_line)):
            words.append(
                {
                    "text": word,
                    "normalized": normalize_word(word),
                    "line_index": line_index,
                    "word_index": word_index,
                    "char_start": char_start,
                }
            )
        lines.append({"index": line_index, "text": raw_line, "words": words})
    return lines


def align_lyrics_to_transcript(
    lyric_words: list[dict],
    transcript_words: list[dict],
    audio_duration: float,
) -> list[tuple[float, float]]:
    if not lyric_words:
        return []
    if not transcript_words:
        return distribute_evenly_by_weight([max(1, syllable_count_for_word(word["text"])) for word in lyric_words], audio_duration)

    matches = align_word_sequences(lyric_words, transcript_words)

    weights = [max(1, syllable_count_for_word(word["text"])) for word in lyric_words]
    base = distribute_evenly_by_weight(weights, audio_duration)
    resolved = list(base)
    for index, timing in matches.items():
        resolved[index] = timing

    matched_indices = sorted(matches)
    if not matched_indices:
        return resolved

    for left, right in zip(matched_indices, matched_indices[1:]):
        if right - left <= 1:
            continue
        gap_start = resolved[left][1]
        gap_end = resolved[right][0]
        span = max(0.0, gap_end - gap_start)
        gap_weights = weights[left + 1 : right]
        distributed = distribute_evenly_by_weight(gap_weights, span, offset=gap_start)
        for offset_index, timing in enumerate(distributed, start=left + 1):
            resolved[offset_index] = timing

    first_match = matched_indices[0]
    if first_match > 0:
        distributed = distribute_evenly_by_weight(weights[:first_match], max(0.0, resolved[first_match][0]), offset=0.0)
        resolved[:first_match] = distributed

    last_match = matched_indices[-1]
    if last_match < len(lyric_words) - 1:
        tail_duration = max(0.0, audio_duration - resolved[last_match][1])
        distributed = distribute_evenly_by_weight(weights[last_match + 1 :], tail_duration, offset=resolved[last_match][1])
        resolved[last_match + 1 :] = distributed

    return resolved


def align_word_sequences(lyric_words: list[dict], transcript_words: list[dict]) -> dict[int, tuple[float, float]]:
    lyric_count = len(lyric_words)
    transcript_count = len(transcript_words)
    if not lyric_count or not transcript_count:
        return {}

    gap_penalty = -0.45
    mismatch_penalty = -0.6
    scores = [[float("-inf")] * (transcript_count + 1) for _ in range(lyric_count + 1)]
    moves = [[None] * (transcript_count + 1) for _ in range(lyric_count + 1)]
    scores[0][0] = 0.0

    for lyric_index in range(1, lyric_count + 1):
        scores[lyric_index][0] = lyric_index * gap_penalty
        moves[lyric_index][0] = "up"
    for transcript_index in range(1, transcript_count + 1):
        scores[0][transcript_index] = transcript_index * gap_penalty
        moves[0][transcript_index] = "left"

    for lyric_index in range(1, lyric_count + 1):
        lyric_norm = lyric_words[lyric_index - 1]["normalized"]
        for transcript_index in range(1, transcript_count + 1):
            transcript_norm = transcript_words[transcript_index - 1]["normalized"]
            similarity = SequenceMatcher(None, lyric_norm, transcript_norm).ratio()
            diagonal_score = scores[lyric_index - 1][transcript_index - 1] + (
                (1.6 * similarity - 0.4) if similarity >= 0.6 else mismatch_penalty
            )
            up_score = scores[lyric_index - 1][transcript_index] + gap_penalty
            left_score = scores[lyric_index][transcript_index - 1] + gap_penalty
            best_score = diagonal_score
            best_move = "diag"
            if up_score > best_score:
                best_score = up_score
                best_move = "up"
            if left_score > best_score:
                best_score = left_score
                best_move = "left"
            scores[lyric_index][transcript_index] = best_score
            moves[lyric_index][transcript_index] = best_move

    matches: dict[int, tuple[float, float]] = {}
    lyric_index = lyric_count
    transcript_index = transcript_count
    while lyric_index > 0 or transcript_index > 0:
        move = moves[lyric_index][transcript_index]
        if move == "diag":
            lyric_norm = lyric_words[lyric_index - 1]["normalized"]
            transcript = transcript_words[transcript_index - 1]
            similarity = SequenceMatcher(None, lyric_norm, transcript["normalized"]).ratio()
            if similarity >= 0.72:
                matches[lyric_index - 1] = (transcript["start"], transcript["end"])
            lyric_index -= 1
            transcript_index -= 1
        elif move == "up":
            lyric_index -= 1
        elif move == "left":
            transcript_index -= 1
        else:
            break
    return matches


def distribute_evenly_by_weight(weights: list[int], total_duration: float, offset: float = 0.0) -> list[tuple[float, float]]:
    if not weights:
        return []
    total_weight = max(1, sum(weights))
    cursor = offset
    timings: list[tuple[float, float]] = []
    for weight in weights:
        length = total_duration * weight / total_weight
        timings.append((cursor, cursor + length))
        cursor += length
    if timings:
        timings[-1] = (timings[-1][0], offset + total_duration)
    return timings


def build_word_timings(lyrics_text: str, word_timings: list[tuple[float, float]]) -> list[WordTiming]:
    lines = build_lyrics_structure(lyrics_text)
    flat_words = [word for line in lines for word in line["words"]]
    results: list[WordTiming] = []

    for word, (start, end) in zip(flat_words, word_timings):
        syllable_total = syllable_count_for_word(word["text"])
        syllable_parts = split_text_by_syllables(word["text"], syllable_total)
        rhyme_keys = rhyme_keys_for_word(word["text"])
        syllable_weights = [max(1, len(normalize_word(part))) for part in syllable_parts]
        syllable_timings = distribute_evenly_by_weight(syllable_weights, max(0.0, end - start), offset=start)
        syllables: list[SyllableTiming] = []
        for syllable_index, (part, timing) in enumerate(zip(syllable_parts, syllable_timings)):
            syllables.append(
                SyllableTiming(
                    text=part,
                    normalized=normalize_word(part),
                    start=timing[0],
                    end=timing[1],
                    line_index=word["line_index"],
                    word_index=word["word_index"],
                    syllable_index=syllable_index,
                    rhyme_key=rhyme_keys[min(syllable_index, len(rhyme_keys) - 1)],
                )
            )
        results.append(
            WordTiming(
                text=word["text"],
                normalized=word["normalized"],
                start=start,
                end=end,
                line_index=word["line_index"],
                word_index=word["word_index"],
                syllables=syllables,
            )
        )

    assign_rhyme_groups(results)
    return results


def assign_rhyme_groups(words: list[WordTiming], max_ngram: int = 4, max_line_distance: int = 2) -> None:
    syllables = [syllable for word in words for syllable in word.syllables if syllable.rhyme_key]
    keys = [syllable.rhyme_key for syllable in syllables]
    best_score = [0] * len(syllables)
    key_groups: dict[str, int] = {}

    for ngram_size in range(max_ngram, 0, -1):
        index: defaultdict[tuple[str, ...], list[int]] = defaultdict(list)
        for start in range(0, len(keys) - ngram_size + 1):
            key = tuple(keys[start : start + ngram_size])
            if None in key:
                continue
            index[key].append(start)

        recurring = [(key, starts) for key, starts in index.items() if len(starts) > 1]
        recurring.sort(key=lambda item: (-len(item[0]), item[1][0]))

        for _, starts in recurring:
            for offset in range(ngram_size):
                members = [start + offset for start in starts]
                nearby_members = []
                for idx in members:
                    if any(
                        idx != other_idx
                        and abs(syllables[idx].line_index - syllables[other_idx].line_index) <= max_line_distance
                        for other_idx in members
                    ):
                        nearby_members.append(idx)
                members = nearby_members
                if len(members) < 2:
                    continue
                if all(best_score[idx] >= ngram_size for idx in members):
                    continue
                for idx in members:
                    if best_score[idx] < ngram_size:
                        rhyme_key = syllables[idx].rhyme_key
                        if rhyme_key is None:
                            continue
                        if rhyme_key not in key_groups:
                            key_groups[rhyme_key] = len(key_groups)
                        syllables[idx].color_group = key_groups[rhyme_key]
                        best_score[idx] = ngram_size


def build_line_layouts(lyrics_text: str, words: list[WordTiming]) -> list[LineLayout]:
    source_lines = lyrics_text.splitlines()
    grouped: dict[int, list[WordTiming]] = defaultdict(list)
    for word in words:
        grouped[word.line_index].append(word)

    layouts: list[LineLayout] = []
    target_chars = 24
    max_words = 5
    for index, text in enumerate(source_lines):
        line_words = sorted(grouped.get(index, []), key=lambda item: item.word_index)
        if not line_words:
            layouts.append(LineLayout(index=index, text=text, start=float(index), end=float(index + 1), syllables=[]))
            continue

        current_chunk: list[WordTiming] = []
        current_length = 0
        for word in line_words:
            projected_length = current_length + len(word.text) + (1 if current_chunk else 0)
            if current_chunk and (projected_length > target_chars or len(current_chunk) >= max_words):
                chunk_syllables = [syllable for chunk_word in current_chunk for syllable in chunk_word.syllables]
                layouts.append(
                    LineLayout(
                        index=len(layouts),
                        text=" ".join(chunk_word.text for chunk_word in current_chunk),
                        start=min(item.start for item in chunk_syllables),
                        end=max(item.end for item in chunk_syllables),
                        syllables=chunk_syllables,
                    )
                )
                current_chunk = []
                current_length = 0

            current_chunk.append(word)
            current_length += len(word.text) + (1 if len(current_chunk) > 1 else 0)

        if current_chunk:
            chunk_syllables = [syllable for chunk_word in current_chunk for syllable in chunk_word.syllables]
            layouts.append(
                LineLayout(
                    index=len(layouts),
                    text=" ".join(chunk_word.text for chunk_word in current_chunk),
                    start=min(item.start for item in chunk_syllables),
                    end=max(item.end for item in chunk_syllables),
                    syllables=chunk_syllables,
                )
            )
    return layouts
