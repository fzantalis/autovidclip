from __future__ import annotations

import threading
import time
import warnings
from typing import Dict, List, Optional, Tuple

import torch

from .windowing import CandidateClip, select_non_overlapping


AUTO_HIGHLIGHT_QUESTIONS = {
    "hook": {
        "type": "noul",
        "instructions": (
            "Does this video transcript segment start with an engaging hook, bold claim, "
            "compelling story, or intriguing question that grabs a viewer's attention immediately?"
        ),
    },
    "insight": {
        "type": "noul",
        "instructions": (
            "Does this segment contain a memorable insight, surprising fact, strong opinion, "
            "funny punchline, or high-value takeaway worth sharing as a short clip?"
        ),
    },
    "standalone": {
        "type": "noul",
        "instructions": (
            "Does this segment make sense on its own as a self-contained short clip "
            "without needing earlier context from the video?"
        ),
    },
    "not_filler": {
        "type": "noul",
        "instructions": (
            "Is this segment substantive content rather than an intro, outro, sponsor read, "
            "housekeeping, mic check, or casual filler?"
        ),
    },
}


def build_query_questions(user_query: str) -> Dict[str, dict]:
    q = user_query.strip()
    return {
        "matches_query": {
            "type": "noul",
            "instructions": f"Does this video transcript segment directly address or relate to: {q}",
        },
        "answers_clearly": {
            "type": "noul",
            "instructions": (
                f"Would a viewer searching for '{q}' be satisfied watching this exact clip?"
            ),
        },
        "standalone": {
            "type": "noul",
            "instructions": (
                "Does this segment form a coherent, self-contained clip with a clean beginning and end?"
            ),
        },
    }


class SystemOneScorer:
    """Zero-cost local System One decision engine powered by Laya (Apache 2.0)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._agents: Dict[str, object] = {}
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def _get_agent(self, language: str = "en"):
        key = "english" if (language or "en").lower().startswith("en") else "multilingual"
        with self._lock:
            if key not in self._agents:
                import laya

                subfolder = None if key == "english" else "multilingual"
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    self._agents[key] = laya.load(
                        "convaiinnovations/laya",
                        subfolder=subfolder,
                        device=self.device,
                    )
            return self._agents[key]

    def warmup(self) -> float:
        t0 = time.perf_counter()
        self._get_agent("en")
        return round(time.perf_counter() - t0, 2)

    def score_candidates(
        self,
        candidates: List[CandidateClip],
        mode: str = "auto",
        query: Optional[str] = None,
        language: str = "en",
        top_k: int = 8,
        video_title: str = "",
        batch_size: int = 16,
    ) -> Tuple[List[CandidateClip], float, int]:
        """Run non-autoregressive System One scoring across all candidate windows."""
        if not candidates:
            return [], 0.0, 0

        agent = self._get_agent(language)
        t0 = time.perf_counter()

        use_query = mode == "query" and bool(query and query.strip())
        questions = build_query_questions(query) if use_query else AUTO_HIGHLIGHT_QUESTIONS

        # Format states concisely so Laya evaluates context cleanly within token budget
        states: List[str] = []
        prefix = f"Video: {video_title}\n" if video_title else ""
        for cand in candidates:
            # Trim extremely long transcripts to ~320 words for sub-second batching
            words = cand.text.split()
            snippet = " ".join(words[:320])
            states.append(f"{prefix}Clip ({int(cand.duration)}s): {snippet}")

        results = []
        for i in range(0, len(states), batch_size):
            chunk = states[i : i + batch_size]
            results.extend(agent.predict_batch(chunk, questions))

        for cand, res in zip(candidates, results):
            ans = res.get("answers", {})
            if use_query:
                p_match = float(ans.get("matches_query", {}).get("noul", 0.0))
                p_clear = float(ans.get("answers_clearly", {}).get("noul", 0.0))
                p_alone = float(ans.get("standalone", {}).get("noul", 0.0))
                composite = 0.50 * p_match + 0.35 * p_clear + 0.15 * p_alone
                cand.score = round(composite * 100.0, 1)
                cand.breakdown = {
                    "match": round(p_match * 100.0, 1),
                    "clarity": round(p_clear * 100.0, 1),
                    "standalone": round(p_alone * 100.0, 1),
                }
                cand.label = (
                    "Strong Match"
                    if composite >= 0.65
                    else ("Good Match" if composite >= 0.42 else "Partial Match")
                )
            else:
                p_hook = float(ans.get("hook", {}).get("noul", 0.0))
                p_insight = float(ans.get("insight", {}).get("noul", 0.0))
                p_alone = float(ans.get("standalone", {}).get("noul", 0.0))
                p_subst = float(ans.get("not_filler", {}).get("noul", 0.0))
                composite = 0.35 * p_hook + 0.35 * p_insight + 0.15 * p_alone + 0.15 * p_subst
                cand.score = round(composite * 100.0, 1)
                cand.breakdown = {
                    "hook": round(p_hook * 100.0, 1),
                    "insight": round(p_insight * 100.0, 1),
                    "standalone": round(p_alone * 100.0, 1),
                    "substance": round(p_subst * 100.0, 1),
                }
                cand.label = (
                    "Viral Hook"
                    if p_hook >= p_insight and p_hook >= 0.5
                    else ("Key Insight" if p_insight >= 0.5 else "Highlight")
                )

        selected = select_non_overlapping(candidates, top_k=top_k)
        elapsed = round(time.perf_counter() - t0, 3)
        total_decisions = len(candidates) * len(questions)
        return selected, elapsed, total_decisions


scorer = SystemOneScorer()
