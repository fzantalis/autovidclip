from __future__ import annotations

import os
import shutil
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Dict, List, Optional, Tuple

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.clipper import export_clip
from backend.scorer import scorer
from backend.transcriber import (
    TranscriptSegment,
    VideoSource,
    extract_youtube_id,
    ingest_local_file,
    ingest_url,
)
from backend.windowing import generate_candidate_windows

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
UPLOAD_DIR = os.path.join(DATA_DIR, "uploads")
CLIP_DIR = os.path.join(DATA_DIR, "clips")
STATIC_DIR = os.path.join(BASE_DIR, "static")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(CLIP_DIR, exist_ok=True)

# In-memory transcript cache: session_id -> (VideoSource, segments)
SESSIONS: Dict[str, Tuple[VideoSource, List[TranscriptSegment]]] = {}
URL_TO_SESSION: Dict[str, str] = {}

PRESETS = {
    "short": (15.0, 28.0, 42.0, 10.0),
    "medium": (22.0, 42.0, 65.0, 14.0),
    "long": (45.0, 72.0, 100.0, 22.0),
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Preload Laya on GPU/CPU at startup so first user request runs in ~1s
    try:
        print(f"[AutoVidClip] Loading Laya System One on {scorer.device} (first launch downloads ~800 MB)...", flush=True)
        secs = scorer.warmup()
        print(f"[AutoVidClip] Laya System One ready on {scorer.device} in {secs}s", flush=True)
    except Exception as exc:
        print(f"[AutoVidClip] Deferred Laya load (will load on first request): {exc}", flush=True)
    yield


app = FastAPI(title="AutoVidClip - Local System One Video Clipper", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/clips", StaticFiles(directory=CLIP_DIR), name="clips")
app.mount("/uploads", StaticFiles(directory=UPLOAD_DIR), name="uploads")


class AnalyzeUrlRequest(BaseModel):
    url: str
    mode: str = Field(default="auto", pattern="^(auto|query)$")
    query: Optional[str] = None
    length_preset: str = Field(default="medium", pattern="^(short|medium|long)$")
    top_k: int = Field(default=6, ge=1, le=15)
    force_whisper: bool = False


class RescoreRequest(BaseModel):
    session_id: str
    mode: str = Field(default="auto", pattern="^(auto|query)$")
    query: Optional[str] = None
    length_preset: str = Field(default="medium", pattern="^(short|medium|long)$")
    top_k: int = Field(default=6, ge=1, le=15)


class ExportRequest(BaseModel):
    session_id: str
    start: float = Field(ge=0.0)
    end: float = Field(gt=0.0)
    aspect: str = Field(default="16:9", pattern="^(16:9|9:16)$")
    burn_subtitles: bool = False


def _score_session(
    session_id: str,
    mode: str,
    query: Optional[str],
    length_preset: str,
    top_k: int,
    ingest_sec: float = 0.0,
) -> dict:
    source, segments = SESSIONS[session_id]
    min_d, target_d, max_d, stride_d = PRESETS.get(length_preset, PRESETS["medium"])

    candidates = generate_candidate_windows(
        segments=segments,
        min_duration=min_d,
        target_duration=target_d,
        max_duration=max_d,
        stride_sec=stride_d,
        video_duration=source.duration,
    )

    if not candidates:
        raise HTTPException(status_code=422, detail="No usable speech segments found in transcript.")

    selected, score_sec, decisions = scorer.score_candidates(
        candidates=candidates,
        mode=mode,
        query=query,
        language=source.language,
        top_k=top_k,
        video_title=source.title,
    )

    local_url = (
        f"/uploads/{os.path.basename(source.local_path)}"
        if source.local_path and os.path.exists(source.local_path)
        else None
    )

    return {
        "session_id": session_id,
        "video": {
            "title": source.title,
            "duration": source.duration,
            "url": source.url,
            "youtube_id": source.youtube_id,
            "thumbnail": source.thumbnail,
            "local_url": local_url,
            "transcript_method": source.transcript_method,
            "language": source.language,
            "segment_count": len(segments),
        },
        "metrics": {
            "device": scorer.device,
            "model": "convaiinnovations/laya (System One)",
            "ingest_sec": ingest_sec,
            "score_sec": score_sec,
            "candidates_evaluated": len(candidates),
            "decisions_made": decisions,
            "mode": mode,
            "query": query or "",
        },
        "clips": [
            {
                "clip_id": c.clip_id,
                "start": c.start,
                "end": c.end,
                "duration": c.duration,
                "score": c.score,
                "label": c.label,
                "breakdown": c.breakdown,
                "text": c.text,
            }
            for c in selected
        ],
    }


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/api/health")
def health():
    return {"ok": True, "device": scorer.device, "sessions": len(SESSIONS)}


@app.post("/api/analyze-url")
def analyze_url(req: AnalyzeUrlRequest):
    url = req.url.strip()
    if not url:
        raise HTTPException(status_code=400, detail="URL is required.")

    cache_key = extract_youtube_id(url) or url
    if not req.force_whisper and cache_key in URL_TO_SESSION:
        sid = URL_TO_SESSION[cache_key]
        if sid in SESSIONS:
            return _score_session(sid, req.mode, req.query, req.length_preset, req.top_k, ingest_sec=0.0)

    try:
        source, segments, ingest_sec = ingest_url(url, force_whisper=req.force_whisper)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to ingest video: {exc}")

    if not segments:
        raise HTTPException(status_code=422, detail="Could not extract a transcript for this video.")

    sid = uuid.uuid4().hex[:12]
    SESSIONS[sid] = (source, segments)
    URL_TO_SESSION[cache_key] = sid
    return _score_session(sid, req.mode, req.query, req.length_preset, req.top_k, ingest_sec=ingest_sec)


@app.post("/api/analyze-upload")
async def analyze_upload(
    file: UploadFile = File(...),
    mode: str = Form("auto"),
    query: str = Form(""),
    length_preset: str = Form("medium"),
    top_k: int = Form(6),
):
    sid = uuid.uuid4().hex[:12]
    ext = os.path.splitext(file.filename or "video.mp4")[1] or ".mp4"
    saved_path = os.path.join(UPLOAD_DIR, f"{sid}{ext}")

    with open(saved_path, "wb") as out:
        shutil.copyfileobj(file.file, out)

    try:
        source, segments, ingest_sec = ingest_local_file(
            file_path=saved_path,
            original_name=file.filename or "Uploaded Video",
            source_id=sid,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to transcribe uploaded video: {exc}")

    SESSIONS[sid] = (source, segments)
    return _score_session(sid, mode, query, length_preset, top_k, ingest_sec=ingest_sec)


@app.post("/api/rescore")
def rescore(req: RescoreRequest):
    if req.session_id not in SESSIONS:
        raise HTTPException(status_code=404, detail="Session not found. Re-analyze the video.")
    return _score_session(req.session_id, req.mode, req.query, req.length_preset, req.top_k, ingest_sec=0.0)


@app.post("/api/export")
def export_video_clip(req: ExportRequest):
    if req.session_id not in SESSIONS:
        raise HTTPException(status_code=404, detail="Session not found.")
    if req.end <= req.start + 0.5:
        raise HTTPException(status_code=400, detail="End time must be at least 0.5s after start time.")

    source, segments = SESSIONS[req.session_id]
    try:
        out_path = export_clip(
            output_dir=CLIP_DIR,
            start=req.start,
            end=req.end,
            url=source.url,
            local_path=source.local_path,
            aspect=req.aspect,
            burn_subtitles=req.burn_subtitles,
            segments=segments if req.burn_subtitles else None,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    filename = os.path.basename(out_path)
    return {
        "clip_url": f"/clips/{filename}",
        "filename": filename,
        "start": req.start,
        "end": req.end,
        "duration": round(req.end - req.start, 2),
        "aspect": req.aspect,
    }


if __name__ == "__main__":
    import sys
    import threading
    import time
    import urllib.request
    import webbrowser
    import uvicorn

    url = "http://127.0.0.1:8000"
    if "--open" in sys.argv:
        def _open_when_ready():
            for _ in range(600):  # wait up to 5 minutes for first-run model download
                try:
                    with urllib.request.urlopen(f"{url}/api/health", timeout=1) as resp:
                        if resp.status == 200:
                            webbrowser.open(url)
                            return
                except Exception:
                    time.sleep(0.5)

        threading.Thread(target=_open_when_ready, daemon=True).start()

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
