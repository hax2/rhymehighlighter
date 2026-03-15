from app.text_processing import (
    align_lyrics_to_transcript,
    assign_rhyme_groups,
    build_line_layouts,
    build_word_timings,
    rhyme_keys_for_word,
)


def test_multisyllabic_rhyme_keys_capture_vowel_sequence():
    assert rhyme_keys_for_word("schizo") == ["IH", "OW"]
    assert rhyme_keys_for_word("though") == ["OW"]


def test_multisyllabic_groups_link_matching_positions():
    words = build_word_timings("schizo\ntits though", [(0.0, 1.0), (1.0, 1.5), (1.5, 2.0)])
    syllables = [syllable for word in words for syllable in word.syllables]
    groups = {(syllable.text.lower(), syllable.color_group) for syllable in syllables}
    assert ("sch", 0) in groups
    assert ("tits", 0) in groups
    assert any(text in {"izo", "zo"} and group == 1 for text, group in groups)
    assert ("though", 1) in groups


def test_rhyme_groups_ignore_distant_matches():
    words = build_word_timings("cat\nfiller\nfiller\nfiller\nbat", [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 4.0), (4.0, 5.0)])
    syllables = [syllable for word in words for syllable in word.syllables if syllable.normalized in {"cat", "bat"}]
    assert all(syllable.color_group is None for syllable in syllables)


def test_long_lines_are_split_for_display():
    text = "this is a very long lyric line that should be split for display"
    words = build_word_timings(
        text,
        [
            (0.0, 0.5),
            (0.5, 1.0),
            (1.0, 1.5),
            (1.5, 2.0),
            (2.0, 2.5),
            (2.5, 3.0),
            (3.0, 3.5),
            (3.5, 4.0),
            (4.0, 4.5),
            (4.5, 5.0),
            (5.0, 5.5),
            (5.5, 6.0),
            (6.0, 6.5),
        ],
    )
    layouts = build_line_layouts(text, words)
    assert len(layouts) > 1
    assert all(len(layout.text) <= 28 for layout in layouts)


def test_alignment_recovers_after_extra_transcript_word():
    lyric_words = [
        {"normalized": "i", "text": "I"},
        {"normalized": "really", "text": "really"},
        {"normalized": "like", "text": "like"},
        {"normalized": "blue", "text": "blue"},
    ]
    transcript_words = [
        {"normalized": "i", "start": 0.0, "end": 0.2},
        {"normalized": "really", "start": 0.2, "end": 0.6},
        {"normalized": "just", "start": 0.6, "end": 0.8},
        {"normalized": "like", "start": 0.8, "end": 1.0},
        {"normalized": "blue", "start": 1.0, "end": 1.3},
    ]
    timings = align_lyrics_to_transcript(lyric_words, transcript_words, 1.3)
    assert timings[2] == (0.8, 1.0)
    assert timings[3] == (1.0, 1.3)


def test_same_rhyme_key_keeps_same_color_across_song():
    words = build_word_timings("see me\nfree tea", [(0.0, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.0)])
    ee_groups = {
        syllable.color_group
        for word in words
        for syllable in word.syllables
        if syllable.rhyme_key == "IY" and syllable.color_group is not None
    }
    assert len(ee_groups) == 1
