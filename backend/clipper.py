from __future__ import annotations

import os
import subprocess
import tempfile
import uuid
from typing import List, Optional

import yt_dlp

from .transcriber import TranscriptSegment, get_ffmpeg_exe


def _fmt_srt_time(sec: float) -> str:
    sec = max(0.0, sec)
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    ms = int(round((sec - int(sec)) * 1000))
    if ms >= 1000:
        s += 1
        ms -= 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_clip_srt(
    segments: List[TranscriptSegment],
    clip_start: float,
    clip_end: float,
    srt_path: str,
) -> int:
    lines: List[str] = []
    idx = 1
    for seg in segments:
        if seg.end <= clip_start or seg.start >= clip_end:
            continue
        rel_start = max(0.0, seg.start - clip_start)
        rel_end = min(clip_end - clip_start, seg.end - clip_start)
        if rel_end - rel_start < 0.08:
            continue
        lines.append(
            f"{idx}\n{_fmt_srt_time(rel_start)} --> {_fmt_srt_time(rel_end)}\n{seg.text}\n"
        )
        idx += 1
    with open(srt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return idx - 1


def _escape_ffmpeg_filter_path(path: str) -> str:
    # FFmpeg subtitles filter on Windows requires forward slashes and escaped colon
    p = path.replace("\\", "/")
    p = p.replace(":", "\\:")
    p = p.replace("'", "\\'")
    return p


def _build_vf(aspect: str, srt_path: Optional[str]) -> Optional[str]:
    filters: List[str] = []
    if aspect == "9:16":
        # Center-crop to 9:16 and scale to crisp 1080x1920
        filters.append("crop=ih*9/16:ih:(iw-ih*9/16)/2:0,scale=1080:1920")
    if srt_path:
        esc = _escape_ffmpeg_filter_path(srt_path)
        font_size = 18 if aspect == "9:16" else 22
        margin_v = 48 if aspect == "9:16" else 28
        style = (
            f"FontName=Arial,FontSize={font_size},PrimaryColour=&H00FFFFFF,"
            f"OutlineColour=&H00000000,BorderStyle=1,Outline=2,Shadow=1,"
            f"Alignment=2,MarginV={margin_v}"
        )
        filters.append(f"subtitles='{esc}':force_style='{style}'")
    return ",".join(filters) if filters else None


def export_clip(
    output_dir: str,
    start: float,
    end: float,
    url: Optional[str] = None,
    local_path: Optional[str] = None,
    aspect: str = "16:9",
    burn_subtitles: bool = False,
    segments: Optional[List[TranscriptSegment]] = None,
) -> str:
    """Fast precision clip export using yt-dlp section download + bundled FFmpeg."""
    os.makedirs(output_dir, exist_ok=True)
    ffmpeg = get_ffmpeg_exe()
    clip_uid = uuid.uuid4().hex[:10]
    out_path = os.path.join(output_dir, f"clip_{clip_uid}_{int(start)}_{int(end)}.mp4")

    duration = max(1.0, end - start)
    srt_path: Optional[str] = None
    tmp_dir = tempfile.mkdtemp(prefix="autovidclip_cut_")

    try:
        if burn_subtitles and segments:
            candidate_srt = os.path.join(tmp_dir, "subs.srt")
            if write_clip_srt(segments, start, end, candidate_srt) > 0:
                srt_path = candidate_srt

        vf = _build_vf(aspect, srt_path)

        if local_path and os.path.exists(local_path):
            source_media = local_path
            seek_start = start
        elif url:
            # Download ONLY the requested time section (+2s keyframe margin) instead of the entire video
            raw_section = os.path.join(tmp_dir, "section.%(ext)s")
            pad_before = max(0.0, start - 2.0)
            pad_after = end + 2.0
            ydl_opts = {
                "format": "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[height<=1080][ext=mp4]/best",
                "outtmpl": raw_section,
                "quiet": True,
                "no_warnings": True,
                "noplaylist": True,
                "ffmpeg_location": os.path.dirname(ffmpeg),
                "merge_output_format": "mp4",
                "download_ranges": yt_dlp.utils.download_range_func(None, [(pad_before, pad_after)]),
                "force_keyframes_at_cuts": True,
            }
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=True)
                downloaded = ydl.prepare_filename(info)
                base, _ = os.path.splitext(downloaded)
                if os.path.exists(base + ".mp4"):
                    source_media = base + ".mp4"
                elif os.path.exists(downloaded):
                    source_media = downloaded
                else:
                    files = [os.path.join(tmp_dir, f) for f in os.listdir(tmp_dir) if f != "subs.srt"]
                    if not files:
                        raise RuntimeError("yt-dlp did not produce a video file for this section.")
                    source_media = files[0]
            # The downloaded section starts at pad_before
            seek_start = max(0.0, start - pad_before)
        else:
            raise ValueError("Either url or local_path must be provided.")

        cmd = [
            ffmpeg,
            "-y",
            "-ss",
            f"{seek_start:.3f}",
            "-i",
            source_media,
            "-t",
            f"{duration:.3f}",
        ]
        if vf:
            cmd += ["-vf", vf]

        cmd += [
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "21",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-movflags",
            "+faststart",
            out_path,
        ]

        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0 or not os.path.exists(out_path):
            raise RuntimeError(f"FFmpeg clip export failed: {proc.stderr[-600:]}")

        return out_path
    finally:
        for f in os.listdir(tmp_dir):
            try:
                os.remove(os.path.join(tmp_dir, f))
            except OSError:
                pass
        try:
            os.rmdir(tmp_dir)
        except OSError:
            pass
