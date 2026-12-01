from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List

from .transcriber import TranscriptSegment


SENTENCE_END_RE = re.compile(r"[.!?][\"')\]]*$")


@dataclass
class Utterance:
    """A natural speech unit snapped to sentence punctuation or silence pauses."""

    start: float
    end: float
    text: str
    segments: List[TranscriptSegment] = field(default_factory=list)


@dataclass
class CandidateClip:
    clip_id: int
    start: float
    end: float
    duration: float
    text: str
    segments: List[TranscriptSegment] = field(default_factory=list)
    score: float = 0.0
    breakdown: Dict[str, float] = field(default_factory=dict)
    label: str = ""


def build_utterances(
    segments: List[TranscriptSegment],
    pause_threshold: float = 0.65,
    max_utterance_sec: float = 12.0,
) -> List[Utterance]:
    """Merge fragmented caption lines into clean sentence/pause-bounded utterances."""
    if not segments:
        return []

    utterances: List[Utterance] = []
    buf: List[TranscriptSegment] = []

    def flush():
        if not buf:
            return
        text = " ".join(s.text for s in buf).strip()
        utterances.append(
            Utterance(
                start=buf[0].start,
                end=buf[-1].end,
                text=text,
                segments=list(buf),
            )
        )
        buf.clear()

    for seg in segments:
        if buf:
            gap = seg.start - buf[-1].end
            cur_dur = seg.end - buf[0].start
            prev_ends_sentence = bool(SENTENCE_END_RE.search(buf[-1].text))
            if prev_ends_sentence or gap >= pause_threshold or cur_dur > max_utterance_sec:
                flush()
        buf.append(seg)

    flush()
    return utterances


def generate_candidate_windows(
    segments: List[TranscriptSegment],
    min_duration: float = 18.0,
    target_duration: float = 40.0,
    max_duration: float = 65.0,
    stride_sec: float = 14.0,
    pad_sec: float = 0.2,
    video_duration: float = 0.0,
    max_candidates: int = 80,
) -> List[CandidateClip]:
    """Build sliding candidate clips whose start/end always land on natural utterance boundaries."""
    utterances = build_utterances(segments)
    if not utterances:
        return []

    total_dur = video_duration or utterances[-1].end
    if total_dur <= max_duration:
        full_segs = [s for u in utterances for s in u.segments]
        return [
            CandidateClip(
                clip_id=0,
                start=max(0.0, round(utterances[0].start - pad_sec, 2)),
                end=round(min(total_dur, utterances[-1].end + pad_sec), 2),
                duration=round(utterances[-1].end - utterances[0].start, 2),
                text=" ".join(u.text for u in utterances),
                segments=full_segs,
            )
        ]

    # Dynamically scale stride on very long videos so total candidates stay fast (< max_candidates)
    effective_stride = max(stride_sec, (total_dur - target_duration) / max(max_candidates - 1, 1))

    candidates: List[CandidateClip] = []
    seen_spans = set()
    i = 0
    n = len(utterances)

    while i < n:
        start_u = utterances[i]
        j = i
        best_j = i
        best_diff = float("inf")

        while j < n:
            span_dur = utterances[j].end - start_u.start
            if span_dur >= min_duration:
                diff = abs(span_dur - target_duration)
                # Prefer ending on explicit sentence punctuation
                if SENTENCE_END_RE.search(utterances[j].text):
                    diff -= 2.5
                if diff < best_diff:
                    best_diff = diff
                    best_j = j
            if span_dur >= max_duration:
                break
            j += 1

        # If remaining tail is shorter than min_duration, take through end if >= 8s
        end_u = utterances[best_j]
        if end_u.end - start_u.start < min_duration:
            end_u = utterances[min(j, n - 1)]
            best_j = min(j, n - 1)

        raw_dur = end_u.end - start_u.start
        if raw_dur >= 8.0:
            clip_start = max(0.0, round(start_u.start - pad_sec, 2))
            clip_end = round(min(total_dur, end_u.end + pad_sec), 2)
            span_key = (int(clip_start), int(clip_end))
            if span_key not in seen_spans:
                seen_spans.add(span_key)
                window_utts = utterances[i : best_j + 1]
                window_segs = [s for u in window_utts for s in u.segments]
                candidates.append(
                    CandidateClip(
                        clip_id=len(candidates),
                        start=clip_start,
                        end=clip_end,
                        duration=round(clip_end - clip_start, 2),
                        text=" ".join(u.text for u in window_utts),
                        segments=window_segs,
                    )
                )

        # Advance i by effective_stride along utterance boundaries
        next_target_t = start_u.start + effective_stride
        next_i = i + 1
        while next_i < n and utterances[next_i].start < next_target_t:
            next_i += 1
        i = next_i

    return candidates


def select_non_overlapping(
    scored: List[CandidateClip],
    top_k: int = 8,
    max_overlap_ratio: float = 0.25,
) -> List[CandidateClip]:
    """Non-Maximum Suppression: keep highest-scoring clips without redundant overlap."""
    ranked = sorted(scored, key=lambda c: c.score, reverse=True)
    selected: List[CandidateClip] = []

    for cand in ranked:
        if len(selected) >= top_k:
            break
        overlaps = False
        for kept in selected:
            inter = max(0.0, min(cand.end, kept.end) - max(cand.start, kept.start))
            min_len = max(min(cand.duration, kept.duration), 0.1)
            if (inter / min_len) > max_overlap_ratio:
                overlaps = True
                break
        if not overlaps:
            selected.append(cand)

    return selected
