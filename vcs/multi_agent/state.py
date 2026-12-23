"""Shared state, interval utilities, and LLM JSON/retry helpers for multi-agent inference."""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from threading import Lock
from typing import Any, Dict, List, Optional, Tuple

from ..data_models import ActorReport, SubjectRegistryState, TimeInterval


_TIMESTAMP_PATTERNS = (
    re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b"),
    re.compile(r"\b\d+(?:\.\d+)?\s*(?:s|sec|secs|second|seconds)\b", re.IGNORECASE),
    re.compile(r"\b\d+\s*(?:m|min|mins|minute|minutes)\s*(?:\d+\s*(?:s|sec|seconds?))?\b", re.IGNORECASE),
)

_TRANSIENT_MARKERS = (
    "rate limit",
    "usage limit",
    "reset after",
    "timed out",
    "timeout",
    "too many requests",
    "forbidden for url",
    "internal",
    "server had an error",
    "service unavailable",
    "serviceunavailableerror",
    "connection",
    "429",
    "502",
    "503",
)

_RESET_AFTER_RE = re.compile(r"reset after\s+(\d+(?:\.\d+)?)\s*s", re.IGNORECASE)


def has_explicit_timestamp(question: str) -> bool:
    """Return True if the question already references a concrete timestamp."""
    if not question:
        return False
    return any(pat.search(question) for pat in _TIMESTAMP_PATTERNS)


def extract_token_usage(resp: Any) -> Dict[str, int]:
    """Safely extract prompt/completion/total token counts from an OpenAI-like response."""
    usage = getattr(resp, "usage", None)
    if usage is None and isinstance(resp, dict):
        usage = resp.get("usage")
    if usage is None:
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    def _get(key: str) -> int:
        if isinstance(usage, dict):
            val = usage.get(key)
        else:
            val = getattr(usage, key, None)
        try:
            return max(0, int(val or 0))
        except (TypeError, ValueError):
            return 0

    pt = _get("prompt_tokens")
    ct = _get("completion_tokens")
    tt = _get("total_tokens") or (pt + ct)
    return {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": tt}


def _extract_balanced_json(text: str) -> Optional[str]:
    """Return the first balanced top-level ``{...}`` block tracking strings/escapes."""
    start = text.find("{")
    while start != -1:
        depth = 0
        in_str = False
        escaped = False
        for idx in range(start, len(text)):
            ch = text[idx]
            if in_str:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start : idx + 1]
        start = text.find("{", start + 1)
    return None


def _strip_trailing_commas(candidate: str) -> str:
    return re.sub(r",\s*([}\]])", r"\1", candidate)


def extract_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
    """Parse a JSON object from raw LLM text with fence stripping, balanced-brace extraction, and trailing-comma cleanup."""
    text = (raw_text or "").strip()
    if not text:
        return None
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    # 1. Direct parse (and trailing-comma cleanup)
    for cand in (text, _strip_trailing_commas(text)):
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    # 2. Balanced brace block extraction
    balanced = _extract_balanced_json(text)
    if balanced:
        for cand in (balanced, _strip_trailing_commas(balanced)):
            try:
                obj = json.loads(cand)
                if isinstance(obj, dict):
                    return obj
            except Exception:
                pass
    # 3. Greedy fallback
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        raw_match = match.group(0)
        for cand in (raw_match, _strip_trailing_commas(raw_match)):
            try:
                obj = json.loads(cand)
                if isinstance(obj, dict):
                    return obj
            except Exception:
                pass
    return None


def call_chat_with_retry(
    client: Any,
    *,
    model: str,
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
    tool_choice: Optional[Any] = None,
    response_format: Optional[Dict[str, Any]] = None,
    logprobs: Optional[bool] = None,
    top_logprobs: Optional[int] = None,
    temperature: float = 0.2,
    max_tokens: Optional[int] = None,
    max_retries: int = 5,
) -> Any:
    """Invoke ``client.chat.completions.create`` with exponential backoff and format fallback."""
    kwargs: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
    }
    if tools:
        kwargs["tools"] = tools
    if tool_choice is not None and tools:
        kwargs["tool_choice"] = tool_choice
    if response_format is not None:
        kwargs["response_format"] = response_format
    if logprobs is not None:
        kwargs["logprobs"] = bool(logprobs)
        if top_logprobs is not None and kwargs["logprobs"]:
            kwargs["top_logprobs"] = int(top_logprobs)
    resolved_max_tokens = max_tokens if max_tokens is not None else int(os.getenv("LENSWALK_MAX_TOKENS", "1024"))
    if resolved_max_tokens > 0:
        kwargs["max_tokens"] = resolved_max_tokens
    if "qwen" in str(model).lower():
        kwargs["extra_body"] = {"enable_thinking": False}

    delay = 1.5
    for attempt in range(max_retries):
        try:
            return client.chat.completions.create(**kwargs)
        except Exception as exc:
            msg = str(exc).lower()
            if "max_tokens" in kwargs and "max_completion_tokens" in msg:
                kwargs["max_completion_tokens"] = kwargs.pop("max_tokens")
                continue
            if "response_format" in kwargs and (
                "response_format" in msg or "json_schema" in msg or "json_object" in msg or "unsupported" in msg
            ):
                kwargs.pop("response_format", None)
                continue
            if "logprobs" in kwargs and (
                "logprobs" in msg or "top_logprobs" in msg or "unsupported" in msg
            ):
                kwargs.pop("logprobs", None)
                kwargs.pop("top_logprobs", None)
                continue
            if "extra_body" in kwargs and any(
                tok in msg
                for tok in (
                    "enable_thinking",
                    "extra_body",
                    "extra_forbidden",
                    "unrecognized",
                    "unknown field",
                    "additional properties",
                )
            ):
                kwargs.pop("extra_body", None)
                continue
            is_transient = any(tok in msg for tok in _TRANSIENT_MARKERS) or "openai" in type(exc).__name__.lower()
            if not is_transient or attempt == max_retries - 1:
                raise
            wait_sec = min(20.0, delay)
            reset_match = _RESET_AFTER_RE.search(str(exc))
            if reset_match:
                wait_sec = min(120.0, float(reset_match.group(1)) + 2.0)
            print(f"[LLM Retry {attempt + 1}/{max_retries}] {type(exc).__name__}: {exc} (sleeping {wait_sec:.1f}s)", flush=True)
            time.sleep(wait_sec)
            delay *= 2.0
    return None


def merge_intervals(intervals: List[TimeInterval], gap_tol: float = 1.0) -> List[TimeInterval]:
    """Merge overlapping or nearly adjacent intervals into sorted disjoint intervals."""
    valid = [
        TimeInterval(start_sec=float(iv.start_sec), end_sec=float(iv.end_sec))
        for iv in intervals
        if float(iv.end_sec) > float(iv.start_sec)
    ]
    if not valid:
        return []
    valid.sort(key=lambda iv: (iv.start_sec, iv.end_sec))
    merged: List[TimeInterval] = [valid[0]]
    for cur in valid[1:]:
        prev = merged[-1]
        if cur.start_sec <= prev.end_sec + gap_tol:
            merged[-1] = TimeInterval(
                start_sec=prev.start_sec,
                end_sec=max(prev.end_sec, cur.end_sec),
            )
        else:
            merged.append(cur)
    return merged


def compute_uncovered_intervals(
    duration_sec: float,
    covered_intervals: List[TimeInterval],
    *,
    min_span: float = 10.0,
) -> List[TimeInterval]:
    """Return uncovered segments in ``[0, duration_sec]`` with span >= ``min_span``."""
    dur = max(0.0, float(duration_sec))
    if dur <= 0.0:
        return []
    merged = merge_intervals(covered_intervals, gap_tol=1.0)
    gaps: List[TimeInterval] = []
    cursor = 0.0
    for iv in merged:
        s = max(0.0, min(iv.start_sec, dur))
        e = max(0.0, min(iv.end_sec, dur))
        if s - cursor >= min_span:
            gaps.append(TimeInterval(start_sec=round(cursor, 2), end_sec=round(s, 2)))
        cursor = max(cursor, e)
    if dur - cursor >= min_span:
        gaps.append(TimeInterval(start_sec=round(cursor, 2), end_sec=round(dur, 2)))
    return gaps


def format_intervals(intervals: List[TimeInterval]) -> str:
    """Format interval list as compact ``[s-e]`` text."""
    if not intervals:
        return "None"
    return ", ".join(f"[{iv.start_sec:.1f}s-{iv.end_sec:.1f}s]" for iv in intervals)


@dataclass
class SharedVideoState:
    """Thread-safe shared state across Orchestrator, Actors, and Verification."""

    duration_sec: float
    total_frame_budget: int
    overview_frames: int = 0
    cached_overview_frames: int = 0
    global_scan_frames: int = 0
    actor_frames: int = 0
    verify_frames: int = 0
    fallback_frames: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    llm_calls: int = 0
    plan_parse_failed: bool = False
    covered_intervals: List[TimeInterval] = field(default_factory=list)
    actor_reports: List[ActorReport] = field(default_factory=list)
    subject_registry: SubjectRegistryState = field(default_factory=SubjectRegistryState)
    replan_count: int = 0
    has_stitched_verified: bool = False
    verbose: bool = False
    tool_call_logs: List[Dict[str, Any]] = field(default_factory=list)
    _lock: Lock = field(default_factory=Lock, repr=False)

    def log(self, message: str) -> None:
        """Thread-safe verbose logger."""
        if not self.verbose:
            return
        with self._lock:
            print(message, flush=True)

    @property
    def used_frames(self) -> int:
        return (
            self.overview_frames
            + self.global_scan_frames
            + self.actor_frames
            + self.verify_frames
            + self.fallback_frames
        )

    @property
    def remaining_budget(self) -> int:
        return max(0, self.total_frame_budget - self.used_frames)

    def record_llm_usage(self, resp: Any) -> Dict[str, int]:
        """Thread-safely accumulate LLM token usage and call count from a response object."""
        usage = extract_token_usage(resp)
        with self._lock:
            self.llm_calls += 1
            self.prompt_tokens += usage["prompt_tokens"]
            self.completion_tokens += usage["completion_tokens"]
        return usage

    def record_usage(
        self,
        *,
        phase: str,
        frames: int,
        coverage: Optional[List[TimeInterval]] = None,
        mark_covered: bool = True,
        subject_updates: Optional[Dict[str, Any]] = None,
        log_entry: Optional[Dict[str, Any]] = None,
        cached: bool = False,
        token_usage: Optional[Dict[str, int]] = None,
    ) -> None:
        with self._lock:
            n = max(0, int(frames))
            if phase == "overview":
                self.overview_frames += n
                if cached:
                    self.cached_overview_frames += n
            elif phase == "global_scan":
                self.global_scan_frames += n
            elif phase == "actor":
                self.actor_frames += n
            elif phase == "verify":
                self.verify_frames += n
            elif phase == "fallback":
                self.fallback_frames += n
            if token_usage:
                pt = max(0, int(token_usage.get("prompt_tokens") or 0))
                ct = max(0, int(token_usage.get("completion_tokens") or 0))
                calls = int(token_usage.get("calls") or 0)
                self.prompt_tokens += pt
                self.completion_tokens += ct
                if calls > 0:
                    self.llm_calls += calls
                elif pt > 0 or ct > 0:
                    self.llm_calls += 1
            if mark_covered and coverage:
                self.covered_intervals = merge_intervals(self.covered_intervals + list(coverage))
            if subject_updates:
                merged_reg = dict(self.subject_registry.subject_registry)
                for key, val in subject_updates.items():
                    merged_reg[key] = val
                self.subject_registry = SubjectRegistryState(subject_registry=merged_reg)
            if log_entry is not None:
                self.tool_call_logs.append(log_entry)

    def add_reports(self, reports: List[ActorReport]) -> None:
        with self._lock:
            self.actor_reports.extend(reports)

    def get_covered_intervals(self) -> List[TimeInterval]:
        with self._lock:
            return list(self.covered_intervals)

    def get_uncovered_intervals(self, min_span: float = 10.0) -> List[TimeInterval]:
        with self._lock:
            return compute_uncovered_intervals(
                self.duration_sec,
                self.covered_intervals,
                min_span=min_span,
            )

    def budget_breakdown(self) -> Dict[str, Any]:
        used = self.used_frames
        return {
            "total_frame_budget": self.total_frame_budget,
            "overview_frames": self.overview_frames,
            "cached_overview_frames": self.cached_overview_frames,
            "global_scan_frames": self.global_scan_frames,
            "actor_frames": self.actor_frames,
            "verify_frames": self.verify_frames,
            "fallback_frames": self.fallback_frames,
            "total_frames_used": used,
            "real_gpu_frames": max(0, used - self.cached_overview_frames),
            "remaining_budget": self.remaining_budget,
            "budget_overflow": bool(used > self.total_frame_budget),
        }

    def usage_breakdown(self) -> Dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "llm_calls": self.llm_calls,
        }
