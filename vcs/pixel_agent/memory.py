"""Runtime-managed dual-layer episodic memory for Pixel-Grounded Agent.

Layer 1: ``InEpisodeLedger`` (compact per-question ledger with anti-revisit check).
Layer 2: ``CrossQuestionVideoMemory`` (lightweight per-video zoomed fact store
queried alongside subtitles via BM25 — zero extra write-back tool calls).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from threading import Lock
from typing import Any, Dict, List, Tuple


@dataclass
class LedgerEntry:
    """One recorded step in the current question episode."""

    turn: int
    action: str
    intervals: List[Tuple[float, float]] = field(default_factory=list)
    resolution: int = 320
    frames_used: int = 0
    note: str = ""
    candidate_answer: str = ""
    margin: float = 0.0


def _interval_overlap_ratio(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    span_a = max(1e-6, a[1] - a[0])
    return inter / span_a


class InEpisodeLedger:
    """Compact short-term evidence ledger (< 300 tokens) kept across frame releases."""

    def __init__(self) -> None:
        self.entries: List[LedgerEntry] = []

    def add(self, entry: LedgerEntry) -> None:
        self.entries.append(entry)

    def is_redundant_interval(
        self,
        start_sec: float,
        end_sec: float,
        resolution: int,
        overlap_thresh: float = 0.80,
    ) -> bool:
        """Return True if ``[start_sec, end_sec]`` was already inspected at >= ``resolution``."""
        target = (float(start_sec), float(end_sec))
        for ent in self.entries:
            if ent.turn == 0 or ent.resolution < resolution:
                continue
            for prev in ent.intervals:
                if _interval_overlap_ratio(target, prev) >= overlap_thresh:
                    return True
        return False

    def format_compact(self, max_chars: int = 900) -> str:
        """Render a terse ledger string to preserve reasoning continuity after frame release."""
        if not self.entries:
            return "No prior observations."
        lines: List[str] = []
        for ent in self.entries:
            spans = ", ".join(f"[{s:.0f}-{e:.0f}s]" for s, e in ent.intervals) if ent.intervals else "global"
            ans_part = f"ans={ent.candidate_answer} (margin={ent.margin:.2f})" if ent.candidate_answer else "ans=?"
            note_part = f" | {ent.note[:90]}" if ent.note else ""
            lines.append(
                f"T{ent.turn} {ent.action} {spans} @{ent.resolution}px ({ent.frames_used}f) -> {ans_part}{note_part}"
            )
        text = "\n".join(lines)
        if len(text) > max_chars:
            text = "...\n" + text[-(max_chars - 4) :]
        return text


class CrossQuestionVideoMemory:
    """Thread-safe cross-question zoomed-fact cache indexed by video path."""

    def __init__(self, max_facts_per_video: int = 24) -> None:
        self.max_facts_per_video = max(1, int(max_facts_per_video))
        self._store: Dict[str, List[Tuple[float, float, str]]] = {}
        self._lock = Lock()

    def add_fact(self, video_path: str, start_sec: float, end_sec: float, note: str) -> None:
        clean_note = (note or "").strip()
        if not clean_note or not video_path:
            return
        key = os.path.abspath(video_path)
        s = round(float(start_sec), 1)
        e = round(max(float(end_sec), s + 0.1), 1)
        with self._lock:
            facts = self._store.setdefault(key, [])
            for idx, (ps, pe, pn) in enumerate(facts):
                if _interval_overlap_ratio((s, e), (ps, pe)) >= 0.85 and pn == clean_note:
                    return
                if _interval_overlap_ratio((s, e), (ps, pe)) >= 0.90 and len(clean_note) > len(pn):
                    facts[idx] = (s, e, clean_note)
                    return
            facts.append((s, e, clean_note))
            if len(facts) > self.max_facts_per_video:
                del facts[: len(facts) - self.max_facts_per_video]

    def as_subtitle_rows(self, video_path: str) -> List[Dict[str, Any]]:
        if not video_path:
            return []
        key = os.path.abspath(video_path)
        with self._lock:
            facts = list(self._store.get(key, []))
        return [
            {
                "start_time": s,
                "end_time": e,
                "subtitle": f"[Video Memory] {note}",
            }
            for s, e, note in facts
        ]
