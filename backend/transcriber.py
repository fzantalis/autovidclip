from __future__ import annotations

import os
import re
import tempfile
import threading
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import imageio_ffmpeg
import yt_dlp
from youtube_transcript_api import YouTubeTranscriptApi


YOUTUBE_ID_RE = re.compile(
    r"(?:v=|\/v\/|youtu\.be\/|\/embed\/|\/shorts\/|\/live\/)([A-Za-z0-9_-]{11})"
)

_whisper_lock = threading.Lock()
_whisper_model = None
_whisper_model_name: Optional[str] = None


@dataclass
class TranscriptSegment:
    start: float
    end: float
    text: str


@dataclass
class VideoSource:
    source_id: str
    title: str
    duration: float
    url: Optional[str] = None
    youtube_id: Optional[str] = None
    thumbnail: Optional[str] = None
    local_path: Optional[str] = None
    transcript_method: str = ""
    language: str = "en"


def extract_youtube_id(url: str) -> Optional[str]:
    match = YOUTUBE_ID_RE.search(url.strip())
    return match.group(1) if match else None


def get_ffmpeg_exe() -> str:
    """Return a path literally named ffmpeg.exe and ensure its directory is on PATH for yt-dlp."""
    src = imageio_ffmpeg.get_ffmpeg_exe()
    if os.path.basename(src).lower() == "ffmpeg.exe":
        dst = src
    else:
        shim_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "bin")
        os.makedirs(shim_dir, exist_ok=True)
        dst = os.path.join(shim_dir, "ffmpeg.exe")
        if not os.path.exists(dst) or os.path.getsize(dst) != os.path.getsize(src):
            import shutil
            shutil.copy2(src, dst)
    bin_dir = os.path.dirname(dst)
    if bin_dir not in os.environ.get("PATH", ""):
        os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
        # Clear yt-dlp's cached FFmpeg version probe in case YoutubeDL ran earlier
        try:
            yt_dlp.postprocessor.FFmpegPostProcessor._versions = None
        except Exception:
            pass
    return dst


# Ensure ffmpeg.exe is on PATH before any yt_dlp.YoutubeDL call caches FFmpeg availability
get_ffmpeg_exe()


def _clean_text(text: str) -> str:
    text = re.sub(r"\[[^\]]+\]", "", text)  # strip [Music], [Applause], etc.
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _fetch_youtube_metadata(url: str, yt_id: Optional[str]) -> Tuple[str, float, Optional[str]]:
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "extract_flat": False,
        "noplaylist": True,
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
            title = info.get("title") or (f"YouTube Video {yt_id}" if yt_id else "Video")
            duration = float(info.get("duration") or 0.0)
            thumb = info.get("thumbnail")
            if not thumb and yt_id:
                thumb = f"https://i.ytimg.com/vi/{yt_id}/hqdefault.jpg"
            return title, duration, thumb
    except Exception:
        thumb = f"https://i.ytimg.com/vi/{yt_id}/hqdefault.jpg" if yt_id else None
        return (f"YouTube Video {yt_id}" if yt_id else "Video"), 0.0, thumb


def _fetch_youtube_captions(video_id: str) -> Tuple[List[TranscriptSegment], str]:
    api = YouTubeTranscriptApi()
    transcript_list = api.list(video_id)

    chosen = None
    # Prefer manually created English, then auto-generated English, then any available
    for finder in (
        lambda: transcript_list.find_manually_created_transcript(["en", "en-US", "en-GB"]),
        lambda: transcript_list.find_generated_transcript(["en", "en-US", "en-GB"]),
        lambda: next(iter(transcript_list)),
    ):
        try:
            chosen = finder()
            if chosen is not None:
                break
        except Exception:
            continue

    if chosen is None:
        return [], "en"

    fetched = chosen.fetch()
    lang = getattr(chosen, "language_code", "en") or "en"
    segments: List[TranscriptSegment] = []
    for item in fetched:
        text = _clean_text(getattr(item, "text", "") or "")
        if not text:
            continue
        start = float(getattr(item, "start", 0.0))
        dur = float(getattr(item, "duration", 0.0))
        end = start + max(dur, 0.2)
        segments.append(TranscriptSegment(start=start, end=end, text=text))

    # Fix overlapping caption durations common in YouTube auto-captions
    for i in range(len(segments) - 1):
        if segments[i].end > segments[i + 1].start:
            segments[i].end = max(segments[i].start + 0.1, segments[i + 1].start)

    return segments, lang


def _get_whisper_model(model_size: str = "base"):
    global _whisper_model, _whisper_model_name
    with _whisper_lock:
        if _whisper_model is not None and _whisper_model_name == model_size:
            return _whisper_model
        import torch
        from faster_whisper import WhisperModel

        use_cuda = torch.cuda.is_available()
        device = "cuda" if use_cuda else "cpu"
        compute_type = "float16" if use_cuda else "int8"
        _whisper_model = WhisperModel(model_size, device=device, compute_type=compute_type)
        _whisper_model_name = model_size
        return _whisper_model


def transcribe_audio_file(
    media_path: str,
    model_size: str = "base",
) -> Tuple[List[TranscriptSegment], str, float]:
    model = _get_whisper_model(model_size)
    raw_segments, info = model.transcribe(
        media_path,
        beam_size=1,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 400},
    )
    segments: List[TranscriptSegment] = []
    for seg in raw_segments:
        text = _clean_text(seg.text)
        if not text:
            continue
        segments.append(
            TranscriptSegment(
                start=round(float(seg.start), 3),
                end=round(float(seg.end), 3),
                text=text,
            )
        )
    duration = float(getattr(info, "duration", 0.0) or (segments[-1].end if segments else 0.0))
    lang = getattr(info, "language", "en") or "en"
    return segments, lang, duration


def _download_audio_for_whisper(url: str) -> str:
    tmp_dir = tempfile.mkdtemp(prefix="autovidclip_audio_")
    out_tpl = os.path.join(tmp_dir, "audio.%(ext)s")
    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": out_tpl,
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "ffmpeg_location": os.path.dirname(get_ffmpeg_exe()),
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        path = ydl.prepare_filename(info)
        if os.path.exists(path):
            return path
    for fname in os.listdir(tmp_dir):
        return os.path.join(tmp_dir, fname)
    raise RuntimeError("Failed to download audio stream for transcription.")


def ingest_url(
    url: str,
    force_whisper: bool = False,
    whisper_model: str = "base",
) -> Tuple[VideoSource, List[TranscriptSegment], float]:
    t0 = time.perf_counter()
    yt_id = extract_youtube_id(url)
    title, duration, thumb = _fetch_youtube_metadata(url, yt_id)

    segments: List[TranscriptSegment] = []
    lang = "en"
    method = "youtube-captions"

    if yt_id and not force_whisper:
        try:
            segments, lang = _fetch_youtube_captions(yt_id)
        except Exception:
            segments = []

    if not segments:
        method = f"faster-whisper-{whisper_model}"
        audio_path = _download_audio_for_whisper(url)
        try:
            segments, lang, whisper_dur = transcribe_audio_file(audio_path, model_size=whisper_model)
            if duration <= 0:
                duration = whisper_dur
        finally:
            try:
                if os.path.exists(audio_path):
                    os.remove(audio_path)
                os.rmdir(os.path.dirname(audio_path))
            except OSError:
                pass

    if duration <= 0 and segments:
        duration = segments[-1].end

    source = VideoSource(
        source_id=yt_id or f"url_{int(time.time())}",
        title=title,
        duration=round(duration, 2),
        url=url,
        youtube_id=yt_id,
        thumbnail=thumb,
        transcript_method=method,
        language=lang,
    )
    elapsed = round(time.perf_counter() - t0, 3)
    return source, segments, elapsed


def ingest_local_file(
    file_path: str,
    original_name: str,
    source_id: str,
    whisper_model: str = "base",
) -> Tuple[VideoSource, List[TranscriptSegment], float]:
    t0 = time.perf_counter()
    segments, lang, duration = transcribe_audio_file(file_path, model_size=whisper_model)
    source = VideoSource(
        source_id=source_id,
        title=os.path.splitext(original_name)[0],
        duration=round(duration, 2),
        local_path=file_path,
        transcript_method=f"faster-whisper-{whisper_model}",
        language=lang,
    )
    elapsed = round(time.perf_counter() - t0, 3)
    return source, segments, elapsed
