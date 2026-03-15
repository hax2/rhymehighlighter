# Rhymescheme

`rhymescheme` turns an MP3 plus optional lyrics into an MP4 lyric video with:

- scrolling on-screen lyrics
- active-word highlighting timed to the song
- syllable-level rhyme grouping
- multisyllabic rhyme coloring when matching vowel sequences recur

## Run

```bash
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000`.

## Notes

- Best timing quality comes from local Whisper models. If a model cannot be loaded, the app falls back to duration-based timing derived from the lyric text.
- If no lyrics are provided, Whisper transcription is required.
- Output videos are written under `outputs/`.
