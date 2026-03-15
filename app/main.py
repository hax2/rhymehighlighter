from __future__ import annotations

import shutil
import uuid
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.diagnostics import get_gpu_diagnostics
from app.models import JobState
from app.pipeline import render_project

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"
RUNS_DIR = BASE_DIR / "outputs"
INPUTS_DIR = RUNS_DIR / "inputs"
JOBS: dict[str, JobState] = {}

RUNS_DIR.mkdir(parents=True, exist_ok=True)
INPUTS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Rhymescheme")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/outputs", StaticFiles(directory=RUNS_DIR), name="outputs")


@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    return (STATIC_DIR / "index.html").read_text()


def run_job(job_id: str, audio_path: Path, lyrics_text: str | None, whisper_model: str, language: str | None) -> None:
    state = JOBS[job_id]
    state.status = "running"
    state.message = "Rendering video"
    try:
        result = render_project(
            audio_path=audio_path,
            output_dir=RUNS_DIR / job_id,
            lyrics_text=lyrics_text,
            whisper_model=whisper_model,
            language=language,
        )
        state.status = "completed"
        state.message = "Render complete"
        state.video_path = f"/outputs/{job_id}/render.mp4"
        state.transcript_text = result.transcript_text
        state.timing_mode = result.timing_mode
        state.whisper_device = result.whisper_device
        state.gpu_summary = result.gpu_summary
    except Exception as exc:
        state.status = "failed"
        state.message = str(exc)


@app.post("/api/render")
async def create_render(
    background_tasks: BackgroundTasks,
    audio: UploadFile = File(...),
    lyrics_text: str | None = Form(default=None),
    whisper_model: str = Form(default="tiny.en"),
    language: str | None = Form(default="en"),
):
    suffix = Path(audio.filename or "audio.mp3").suffix or ".mp3"
    if suffix.lower() not in {".mp3", ".wav", ".m4a", ".flac", ".ogg"}:
        raise HTTPException(status_code=400, detail="Unsupported audio format.")

    job_id = uuid.uuid4().hex[:12]
    INPUTS_DIR.mkdir(parents=True, exist_ok=True)
    audio_path = INPUTS_DIR / f"{job_id}{suffix.lower()}"
    with audio_path.open("wb") as handle:
        shutil.copyfileobj(audio.file, handle)

    state = JobState(job_id=job_id, status="queued", message="Queued")
    state.gpu_summary = str(get_gpu_diagnostics()["summary"])
    JOBS[job_id] = state
    background_tasks.add_task(run_job, job_id, audio_path, lyrics_text, whisper_model, language)
    return JSONResponse({"job_id": job_id})


@app.get("/api/jobs/{job_id}")
async def job_status(job_id: str):
    state = JOBS.get(job_id)
    if not state:
        raise HTTPException(status_code=404, detail="Job not found.")
    return JSONResponse(state.__dict__)


@app.get("/health")
async def health():
    return {"ok": True}


@app.get("/api/system")
async def system_status():
    return JSONResponse(get_gpu_diagnostics())
