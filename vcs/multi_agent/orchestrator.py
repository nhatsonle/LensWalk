"""Orchestrator Agent coordinating Overview -> Parallel Actors -> Stitched Verify / Fallback."""
from __future__ import annotations

import json
import math
import os
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from typing import Any, Dict, List, Optional, Tuple

from ..data_models import (
    ActorReport,
    CoordinatorDecision,
    Hypothesis,
    OrchestratorPlan,
    TimeInterval,
    VerifySegmentSpec,
)
from ..prompts.multi_agent import (
    ORCHESTRATOR_GLOBAL_SCAN_SYNTHESIS_PROMPT,
    ORCHESTRATOR_PLAN_PROMPT,
    ORCHESTRATOR_POST_VERIFY_PROMPT,
    ORCHESTRATOR_SYNTHESIS_PROMPT,
)
from ..utils import probe_video_metadata
from ..vcs_dispatcher import VCSDispatcher
from .actor import (
    ActorRunner,
    _extract_payload_and_text,
    _extract_subject_updates,
    _extract_token_usage_from_payload,
)
from .state import (
    SharedVideoState,
    call_chat_with_retry,
    extract_json_object,
    format_intervals,
    has_explicit_timestamp,
)


_DIRECT_ANSWER_ALLOWED_QUERY_TYPES = {
    "summarization",
    "global_theme",
    "overview",
    "topic",
    "theme",
    "synopsis",
}


def _detect_mcq_options(question: str) -> List[str]:
    """Return sorted MCQ option letters (e.g. ['A', 'B', 'C', 'D']) if the prompt is MCQ."""
    if not question:
        return []
    letters: List[str] = []
    for match in re.finditer(r"(?:^|[\n\s,])\(?([A-E])\)?[.):]\s+\S", question):
        ch = match.group(1).upper()
        if ch not in letters:
            letters.append(ch)
    if len(letters) >= 2:
        return sorted(letters)
    if "Options:" in question:
        return ["A", "B", "C", "D"]
    return []


_BM25_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
    "can", "could", "did", "do", "does", "for", "from", "had", "has", "have",
    "he", "her", "here", "him", "his", "how", "in", "into", "is", "it", "its",
    "just", "may", "me", "more", "most", "my", "no", "not", "of", "on", "only",
    "options", "or", "other", "our", "out", "over", "said", "she", "should",
    "so", "some", "such", "than", "that", "the", "their", "them", "then",
    "there", "these", "they", "this", "those", "to", "too", "under", "up",
    "us", "very", "was", "we", "were", "what", "when", "where", "which",
    "while", "who", "whom", "why", "will", "with", "would", "you", "your",
}


def _sub_time_to_sec(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    if isinstance(val, (int, float)):
        return float(val)
    s_val = str(val).strip()
    if not s_val:
        return None
    try:
        if ":" not in s_val:
            return float(s_val)
        parts = s_val.replace(",", ".").split(":")
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
        if len(parts) == 2:
            return int(parts[0]) * 60 + float(parts[1])
        return float(s_val)
    except Exception:
        return None


def _tokenize_bm25(text: str) -> List[str]:
    if not text:
        return []
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in tokens if len(t) >= 2 and t not in _BM25_STOPWORDS]


def _format_subtitles_for_planner(
    subtitles: Any,
    question: str = "",
    max_chars: int = 6000,
) -> str:
    """Format subtitles for planner/baseline context, using BM25 window retrieval when long."""
    if not subtitles:
        return "No subtitles provided."

    entries: List[Tuple[float, float, str]] = []
    for row in subtitles:
        if not isinstance(row, dict):
            continue
        raw_s = row.get("start", row.get("start_time"))
        raw_e = row.get("end", row.get("end_time"))
        s_sec = _sub_time_to_sec(raw_s)
        e_sec = _sub_time_to_sec(raw_e)
        txt = str(row.get("line", row.get("subtitle", row.get("text", ""))) or "").strip()
        if not txt:
            continue
        if s_sec is None:
            s_sec = entries[-1][1] if entries else 0.0
        if e_sec is None or e_sec < s_sec:
            e_sec = s_sec
        entries.append((s_sec, e_sec, txt))

    if not entries:
        return "No subtitles provided."

    formatted_lines = [f"[{s:.1f}-{e:.1f}] {txt}" for s, e, txt in entries]
    joined = "\n".join(formatted_lines)
    if len(joined) <= max_chars:
        return joined

    # Group consecutive subtitle rows into ~25s / max-6-line timestamped windows.
    windows: List[Tuple[float, float, str]] = []
    buf: List[str] = []
    win_s = entries[0][0]
    win_e = entries[0][1]
    for s, e, txt in entries:
        if buf and (len(buf) >= 6 or (e - win_s) > 25.0):
            windows.append((win_s, win_e, f"[{win_s:.1f}-{win_e:.1f}] " + " ".join(buf)))
            buf = []
            win_s = s
        buf.append(txt)
        win_e = max(win_e, e)
    if buf:
        windows.append((win_s, win_e, f"[{win_s:.1f}-{win_e:.1f}] " + " ".join(buf)))

    n_win = len(windows)
    total_end = entries[-1][1]
    q_tokens = _tokenize_bm25(question)
    budget = max(400, int(max_chars) - 150)

    selected_indices: List[int] = []
    if q_tokens and n_win > 0:
        doc_tokens = [_tokenize_bm25(w[2]) for w in windows]
        doc_lens = [len(dt) for dt in doc_tokens]
        avgdl = (sum(doc_lens) / n_win) if n_win else 1.0
        avgdl = max(1.0, avgdl)
        df: Counter[str] = Counter()
        for dt in doc_tokens:
            for tok in set(dt):
                df[tok] += 1
        k1, b = 1.5, 0.75
        scores: List[float] = []
        for idx, dt in enumerate(doc_tokens):
            tf = Counter(dt)
            dl = doc_lens[idx]
            sc = 0.0
            for qt in q_tokens:
                freq = tf.get(qt, 0)
                if freq <= 0:
                    continue
                idf = math.log(1.0 + (n_win - df[qt] + 0.5) / (df[qt] + 0.5))
                denom = freq + k1 * (1.0 - b + b * (dl / avgdl))
                sc += idf * ((freq * (k1 + 1.0)) / denom)
            scores.append(sc)
    else:
        scores = [0.0] * n_win

    max_score = max(scores) if scores else 0.0
    used_chars = 0
    chosen_set: set[int] = set()

    def _try_add(idx: int) -> bool:
        nonlocal used_chars
        if idx in chosen_set or idx < 0 or idx >= n_win:
            return False
        w_text = windows[idx][2]
        cost = len(w_text) + (1 if chosen_set else 0)
        if used_chars + cost > budget and chosen_set:
            return False
        chosen_set.add(idx)
        used_chars += cost
        return True

    # Always keep start & end anchor windows if they fit cleanly.
    _try_add(0)
    if n_win > 1:
        _try_add(n_win - 1)

    if max_score > 0.0:
        ranked = sorted(range(n_win), key=lambda i: (scores[i], -i), reverse=True)
        for idx in ranked:
            if scores[idx] <= 0.0:
                break
            _try_add(idx)
    else:
        # Uniformly sample across the full video timeline when no query keywords match.
        target_count = max(3, min(n_win, budget // 180))
        if target_count > 0:
            step = (n_win - 1) / max(1, target_count - 1) if target_count > 1 else 0.0
            for k in range(target_count):
                _try_add(int(round(k * step)))

    selected_indices = sorted(chosen_set)
    header = (
        f"[BM25 retrieved {len(selected_indices)}/{n_win} query-relevant subtitle windows "
        f"across full video (0.0s-{total_end:.1f}s):]"
    )
    body = "\n".join(windows[i][2] for i in selected_indices)
    out = f"{header}\n{body}"
    if len(out) > max_chars:
        out = out[:max_chars] + "..."
    return out


def _deduplicate_overlapping_hypotheses(
    hypotheses: List[Hypothesis],
    duration_sec: float,
    min_span: float = 5.0,
) -> List[Hypothesis]:
    """Ensure hypothesis windows stay within video bounds and avoid >50% overlap."""
    cleaned: List[Hypothesis] = []
    for idx, h in enumerate(hypotheses[:3]):
        s = max(0.0, min(float(h.interval.start_sec), duration_sec))
        e = max(0.0, min(float(h.interval.end_sec), duration_sec))
        if e - s < min_span:
            continue

        # Trim against previously accepted disjoint intervals when heavily overlapping
        for prev in cleaned:
            ps, pe = prev.interval.start_sec, prev.interval.end_sec
            inter = max(0.0, min(e, pe) - max(s, ps))
            shorter = min(e - s, pe - ps)
            if shorter > 0 and (inter / shorter) > 0.5:
                if s < ps and ps - s >= min_span:
                    e = ps
                elif e > pe and e - pe >= min_span:
                    s = pe
                else:
                    s, e = 0.0, 0.0
                    break
        if e - s < min_span:
            continue

        cleaned.append(
            Hypothesis(
                hypothesis_id=h.hypothesis_id or f"H{idx + 1}",
                interval=TimeInterval(start_sec=round(s, 2), end_sec=round(e, 2)),
                sub_query=h.sub_query,
                rationale=h.rationale,
                allocated_frames=max(1, int(h.allocated_frames)),
            )
        )
    return cleaned


def _normalize_budget_split(
    hypotheses: List[Hypothesis],
    allocatable_budget: int,
) -> List[Hypothesis]:
    """Scale ``allocated_frames`` proportionally so total does not exceed ``allocatable_budget``."""
    if not hypotheses:
        return []
    budget = max(len(hypotheses), int(allocatable_budget))
    total_req = sum(max(1, h.allocated_frames) for h in hypotheses)
    if total_req <= budget:
        return hypotheses

    scaled: List[Hypothesis] = []
    assigned = 0
    for idx, h in enumerate(hypotheses):
        if idx == len(hypotheses) - 1:
            alloc = max(1, budget - assigned)
        else:
            alloc = max(1, int(round(budget * (h.allocated_frames / total_req))))
            alloc = min(alloc, budget - assigned - (len(hypotheses) - idx - 1))
        assigned += alloc
        scaled.append(h.model_copy(update={"allocated_frames": alloc}))
    return scaled


class MultiAgentCoordinator:
    """Coordinates Conditional Overview -> Parallel Actors -> Cross-Verification."""

    def __init__(
        self,
        *,
        dispatcher: VCSDispatcher,
        llm_client: Any,
        orchestrator_model: str,
        actor_model: Optional[str] = None,
        total_frame_budget: int = 192,
        overview_frames: int = 64,
        verify_reserve_frames: int = 32,
        min_actor_frames: int = 16,
        max_actor_turns: int = 3,
        max_replans: int = 1,
        conditional_overview: bool = True,
        max_actor_workers: int = 3,
        verbose: bool = False,
        enable_routing: bool = True,
        enable_parallel_actors: bool = True,
        enable_dynamic_focus: bool = True,
        enable_stitched_verify: bool = True,
        enable_auto_stitched_verify: bool = True,
        enable_overview_cache: bool = True,
    ) -> None:
        self.dispatcher = dispatcher
        self.llm_client = llm_client
        self.orchestrator_model = orchestrator_model
        self.actor_model = actor_model or orchestrator_model
        self.total_frame_budget = int(total_frame_budget)
        self.overview_frames = int(overview_frames)
        self.verify_reserve_frames = int(verify_reserve_frames)
        self.min_actor_frames = int(min_actor_frames)
        self.max_actor_turns = int(max_actor_turns)
        self.max_replans = int(max_replans)
        self.conditional_overview = bool(conditional_overview)
        self.enable_routing = bool(enable_routing)
        self.enable_parallel_actors = bool(enable_parallel_actors)
        self.enable_dynamic_focus = bool(enable_dynamic_focus)
        self.enable_stitched_verify = bool(enable_stitched_verify)
        self.enable_auto_stitched_verify = bool(enable_auto_stitched_verify)
        self.enable_overview_cache = bool(enable_overview_cache)
        self.max_actor_workers = max(1, int(max_actor_workers)) if self.enable_parallel_actors else 1
        self.verbose = bool(verbose)
        self._overview_cache: Dict[Tuple[str, int], Tuple[str, int]] = {}
        self._overview_cache_lock = Lock()

        self.actor_runner = ActorRunner(
            dispatcher=self.dispatcher,
            llm_client=self.llm_client,
            model_name=self.actor_model,
            max_turns=self.max_actor_turns,
            enable_dynamic_focus=self.enable_dynamic_focus,
        )

    def _run_conditional_overview(
        self,
        *,
        question: str,
        video_path: str,
        subtitles: Any,
        state: SharedVideoState,
        session_id: Any,
        force_overview: Optional[bool] = None,
    ) -> Tuple[str, Optional[str]]:
        if force_overview is False:
            return "Overview disabled by configuration.", "disabled"
        if force_overview is None and self.conditional_overview and has_explicit_timestamp(question):
            return "Overview skipped because the question already contains explicit timestamps.", "explicit_timestamp"
        if state.remaining_budget < self.overview_frames + self.min_actor_frames:
            return "Overview skipped to preserve frame budget for focused inspection.", "insufficient_budget"

        cache_key = (os.path.abspath(video_path), int(self.overview_frames))
        cached = None
        if self.enable_overview_cache:
            with self._overview_cache_lock:
                cached = self._overview_cache.get(cache_key)
        if cached is not None:
            cached_text, cached_frames = cached
            state.record_usage(
                phase="overview",
                frames=cached_frames,
                coverage=[],
                mark_covered=False,
                cached=True,
                log_entry={
                    "session_id": session_id,
                    "phase": "overview",
                    "hypothesis_id": None,
                    "tool_name": "overview_observer",
                    "tool_args": {"num_frames": self.overview_frames, "cached": True},
                    "frames_used": cached_frames,
                    "duration": 0.0,
                    "error": None,
                    "cached": True,
                },
            )
            state.log(f"[Phase 0: Overview] Cache hit ({cached_frames} frames reused)")
            return cached_text, None

        t0 = time.time()
        err_msg: Optional[str] = None
        frames_used = 0
        overview_text = "Overview unavailable."
        overview_usage: Optional[Dict[str, int]] = None
        try:
            res = self.dispatcher.call_tool(
                {"name": "overview_observer", "arguments": {"num_frames": self.overview_frames}},
                video_path=video_path,
                subtitles=subtitles,
                duration_sec=state.duration_sec,
            )
            obs_text, payload = _extract_payload_and_text(res)
            overview_text = obs_text
            if isinstance(payload, dict):
                frames_used = int((payload.get("used_budget") or {}).get("sampled_frames_count") or 0)
                overview_usage = _extract_token_usage_from_payload(payload)
        except Exception as exc:
            err_msg = str(exc) or repr(exc)
            overview_text = f"Overview failed: {err_msg}"
            state.log(f"[Phase 0: Overview] ERROR: {err_msg}")

        if self.enable_overview_cache and err_msg is None and frames_used > 0:
            with self._overview_cache_lock:
                self._overview_cache[cache_key] = (overview_text, frames_used)

        t1 = time.time()
        # Coarse whole-video overview does NOT mark segments as covered for fallback.
        state.record_usage(
            phase="overview",
            frames=frames_used,
            coverage=[],
            mark_covered=False,
            token_usage=overview_usage,
            log_entry={
                "session_id": session_id,
                "phase": "overview",
                "hypothesis_id": None,
                "tool_name": "overview_observer",
                "tool_args": {"num_frames": self.overview_frames},
                "frames_used": frames_used,
                "duration": t1 - t0,
                "error": err_msg,
            },
        )
        return overview_text, None

    def _plan_hypotheses(
        self,
        *,
        question: str,
        overview_text: str,
        subtitles: Any,
        state: SharedVideoState,
        overview_skipped_reason: Optional[str] = None,
    ) -> Tuple[OrchestratorPlan, List[Dict[str, Any]]]:
        rem = state.remaining_budget
        reserve = min(self.verify_reserve_frames, max(0, rem - self.min_actor_frames))
        allocatable = max(1, rem - reserve)

        prompt = ORCHESTRATOR_PLAN_PROMPT.format(
            duration_sec=state.duration_sec,
            remaining_budget=rem,
            verify_reserve=reserve,
            allocatable_budget=allocatable,
            overview_summary=overview_text,
            subtitles_summary=_format_subtitles_for_planner(subtitles, question=question),
            question=question,
            min_actor_frames=min(self.min_actor_frames, allocatable),
        )
        messages = [{"role": "user", "content": prompt}]
        resp = call_chat_with_retry(
            self.llm_client,
            model=self.orchestrator_model,
            messages=messages,
            response_format={"type": "json_object"},
        )
        state.record_llm_usage(resp)
        raw_content = getattr(resp.choices[0].message, "content", "") or ""
        parsed = extract_json_object(raw_content)

        def _is_valid_plan(obj: Any) -> bool:
            if not isinstance(obj, dict):
                return False
            has_route = bool(str(obj.get("route") or "").strip())
            has_hyps = isinstance(obj.get("hypotheses"), list) and len(obj.get("hypotheses") or []) > 0
            return has_route or has_hyps

        if not _is_valid_plan(parsed):
            state.log("[Phase 1: Planner] Invalid JSON plan; retrying with compact JSON repair prompt...")
            repair_messages = messages + [
                {"role": "assistant", "content": raw_content[:1000]},
                {
                    "role": "user",
                    "content": (
                        "Your previous reply was not a valid JSON plan. "
                        "Return ONLY a valid JSON object with keys: "
                        "`route`, `query_type`, `direct_answer`, `global_scan_query`, "
                        "`global_scan_slices`, `reasoning`, `hypotheses`. No markdown or commentary."
                    ),
                },
            ]
            try:
                retry_resp = call_chat_with_retry(
                    self.llm_client,
                    model=self.orchestrator_model,
                    messages=repair_messages,
                    response_format={"type": "json_object"},
                    temperature=0.0,
                    max_tokens=512,
                )
                state.record_llm_usage(retry_resp)
                retry_content = getattr(retry_resp.choices[0].message, "content", "") or ""
                retry_parsed = extract_json_object(retry_content)
                if _is_valid_plan(retry_parsed):
                    parsed = retry_parsed
                    raw_content = retry_content
                else:
                    state.plan_parse_failed = True
            except Exception as exc:
                state.log(f"[Phase 1: Planner] JSON repair retry failed: {exc}")
                state.plan_parse_failed = True

        hypotheses: List[Hypothesis] = []
        reasoning = ""
        raw_route = ""
        query_type = ""
        direct_answer_raw: Any = None
        global_scan_query_raw: Any = None
        parsed_slices: Optional[int] = None

        if isinstance(parsed, dict):
            reasoning = str(parsed.get("reasoning") or "")
            raw_route = str(parsed.get("route") or "").strip().upper()
            query_type = str(parsed.get("query_type") or "").strip()
            direct_answer_raw = parsed.get("direct_answer")
            global_scan_query_raw = parsed.get("global_scan_query")
            slices_raw = parsed.get("global_scan_slices")
            if slices_raw is not None and not isinstance(slices_raw, bool):
                try:
                    parsed_slices = max(2, min(12, int(slices_raw)))
                except (TypeError, ValueError):
                    parsed_slices = None

            for idx, h_raw in enumerate(parsed.get("hypotheses") or []):
                if not isinstance(h_raw, dict):
                    continue
                itv_raw = h_raw.get("interval") or {}
                try:
                    h = Hypothesis(
                        hypothesis_id=str(h_raw.get("hypothesis_id") or f"H{idx + 1}"),
                        interval=TimeInterval(
                            start_sec=float(itv_raw.get("start_sec", 0.0)),
                            end_sec=float(itv_raw.get("end_sec", state.duration_sec)),
                        ),
                        sub_query=str(h_raw.get("sub_query") or question),
                        rationale=str(h_raw.get("rationale") or ""),
                        allocated_frames=int(h_raw.get("allocated_frames") or max(1, allocatable)),
                    )
                    hypotheses.append(h)
                except Exception:
                    continue

        hypotheses = _deduplicate_overlapping_hypotheses(hypotheses, state.duration_sec)
        has_scan_tool = bool(self.dispatcher.get_tool_schemas({"scan_observer"}))

        if not self.enable_routing:
            # Ablation w/o Query-Aware Routing: bypass DIRECT_ANSWER and GLOBAL_SCAN.
            raw_route = "MULTI_HYPOTHESIS"

        if raw_route == "DIRECT_ANSWER":
            has_visual_or_text_context = (overview_skipped_reason is None) or bool(subtitles)
            direct_answer_str = str(direct_answer_raw).strip() if direct_answer_raw is not None else ""
            qt_norm = query_type.strip().lower()
            query_type_allowed = qt_norm in _DIRECT_ANSWER_ALLOWED_QUERY_TYPES
            if has_visual_or_text_context and direct_answer_str and query_type_allowed:
                plan = OrchestratorPlan(
                    route="DIRECT_ANSWER",
                    query_type=query_type,
                    reasoning=reasoning or "Direct answer from overview/subtitles.",
                    hypotheses=[],
                    direct_answer=direct_answer_str,
                )
                return plan, messages + [{"role": "assistant", "content": raw_content}]

            state.log(
                "[Phase 1: Guardrail] Rejected DIRECT_ANSWER "
                f"(overview_skipped_reason={overview_skipped_reason}, has_subtitles={bool(subtitles)}, "
                f"empty_answer={not direct_answer_str}, query_type={query_type!r}); downgrading."
            )
            prefer_global_scan = qt_norm not in {"local_event", "comparison"}
            if (
                not hypotheses
                and prefer_global_scan
                and state.remaining_budget >= self.min_actor_frames
                and has_scan_tool
                and state.remaining_budget >= 4
            ):
                plan = OrchestratorPlan(
                    route="GLOBAL_SCAN",
                    query_type=query_type,
                    reasoning=(
                        f"{reasoning} [Guardrail downgraded DIRECT_ANSWER to GLOBAL_SCAN due to insufficient grounding or disallowed query_type.]"
                    ).strip(),
                    hypotheses=[],
                    global_scan_query=str(global_scan_query_raw or question),
                    global_scan_slices=parsed_slices,
                )
                return plan, messages + [{"role": "assistant", "content": raw_content}]

        elif raw_route == "GLOBAL_SCAN":
            if has_scan_tool and state.remaining_budget >= 4:
                plan = OrchestratorPlan(
                    route="GLOBAL_SCAN",
                    query_type=query_type,
                    reasoning=reasoning or "Chronological global scan.",
                    hypotheses=[],
                    global_scan_query=str(global_scan_query_raw or question),
                    global_scan_slices=parsed_slices,
                )
                return plan, messages + [{"role": "assistant", "content": raw_content}]
            state.log("[Phase 1: Guardrail] GLOBAL_SCAN unavailable; falling back to hypothesis flow.")

        if not hypotheses:
            hypotheses = [
                Hypothesis(
                    hypothesis_id="H1",
                    interval=TimeInterval(start_sec=0.0, end_sec=round(state.duration_sec, 2)),
                    sub_query=question,
                    rationale="Fallback full-video hypothesis when plan parsing returned no valid intervals.",
                    allocated_frames=allocatable,
                )
            ]
        if not self.enable_parallel_actors and len(hypotheses) > 1:
            # Ablation w/o Parallel Bounded Actors: collapse to one sequential actor over combined span.
            min_s = min(h.interval.start_sec for h in hypotheses)
            max_e = max(h.interval.end_sec for h in hypotheses)
            hypotheses = [
                Hypothesis(
                    hypothesis_id="H1",
                    interval=TimeInterval(start_sec=round(min_s, 2), end_sec=round(max_e, 2)),
                    sub_query=question,
                    rationale="Collapsed single-actor window (ablation: parallel actors disabled).",
                    allocated_frames=allocatable,
                )
            ]
        hypotheses = _normalize_budget_split(hypotheses, allocatable)
        norm_route = "SINGLE_HYPOTHESIS" if len(hypotheses) == 1 else "MULTI_HYPOTHESIS"
        plan = OrchestratorPlan(
            route=norm_route,  # type: ignore[arg-type]
            query_type=query_type,
            reasoning=reasoning or "Normalized plan.",
            hypotheses=hypotheses,
        )
        return plan, messages + [{"role": "assistant", "content": raw_content}]

    def _run_actors_parallel(
        self,
        *,
        hypotheses: List[Hypothesis],
        question: str,
        video_path: str,
        state: SharedVideoState,
        session_id: Any,
        subtitles: Any,
        phase: str = "actor",
    ) -> Tuple[List[ActorReport], Dict[str, List[Dict[str, Any]]]]:
        reports: List[ActorReport] = []
        actor_histories: Dict[str, List[Dict[str, Any]]] = {}

        def _failed_report(hyp: Hypothesis, exc: Exception) -> ActorReport:
            err_msg = str(exc) or repr(exc)
            state.log(f"[Actor {hyp.hypothesis_id}] ERROR: {err_msg}")
            return ActorReport(
                hypothesis_id=hyp.hypothesis_id,
                status="NOT_FOUND",
                candidate_answer=None,
                confidence="low",
                evidences=[],
                uncertainties=f"Actor failed: {err_msg}",
                covered_intervals=[],
                used_frames=0,
            )

        if len(hypotheses) == 1:
            h0 = hypotheses[0]
            try:
                rep, hist = self.actor_runner.run(
                    hypothesis=h0,
                    question=question,
                    video_path=video_path,
                    duration_sec=state.duration_sec,
                    state=state,
                    session_id=session_id,
                    subtitles=subtitles,
                    phase=phase,
                )
            except Exception as exc:
                rep, hist = _failed_report(h0, exc), []
            reports.append(rep)
            actor_histories[h0.hypothesis_id] = hist
        else:
            workers = min(self.max_actor_workers, len(hypotheses))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                future_map = {
                    pool.submit(
                        self.actor_runner.run,
                        hypothesis=h,
                        question=question,
                        video_path=video_path,
                        duration_sec=state.duration_sec,
                        state=state,
                        session_id=session_id,
                        subtitles=subtitles,
                        phase=phase,
                    ): h
                    for h in hypotheses
                }
                for fut, hyp in future_map.items():
                    try:
                        rep, hist = fut.result()
                    except Exception as exc:
                        rep, hist = _failed_report(hyp, exc), []
                    reports.append(rep)
                    actor_histories[hyp.hypothesis_id] = hist

        reports.sort(key=lambda r: r.hypothesis_id)
        state.add_reports(reports)
        return reports, actor_histories

    def _synthesize_decision(
        self,
        *,
        question: str,
        state: SharedVideoState,
    ) -> Tuple[CoordinatorDecision, str]:
        uncovered = state.get_uncovered_intervals(min_span=10.0)
        covered = state.get_covered_intervals()
        reports_payload = [r.model_dump() for r in state.actor_reports]

        prompt = ORCHESTRATOR_SYNTHESIS_PROMPT.format(
            question=question,
            duration_sec=state.duration_sec,
            remaining_budget=state.remaining_budget,
            replan_count=state.replan_count,
            max_replans=self.max_replans,
            has_stitched_verified=state.has_stitched_verified,
            covered_intervals=format_intervals(covered),
            uncovered_intervals=format_intervals(uncovered),
            subject_registry=json.dumps(state.subject_registry.subject_registry, ensure_ascii=False),
            actor_reports_json=json.dumps(reports_payload, ensure_ascii=False, indent=2),
        )
        resp = call_chat_with_retry(
            self.llm_client,
            model=self.orchestrator_model,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
        )
        state.record_llm_usage(resp)
        raw_text = getattr(resp.choices[0].message, "content", "") or ""
        parsed = extract_json_object(raw_text) or {}

        action = str(parsed.get("action", "FINISH")).upper()
        if action not in {"FINISH", "STITCHED_VERIFY", "FALLBACK_REPLAN"}:
            action = "FINISH"

        verify_segments: Optional[List[VerifySegmentSpec]] = None
        if action == "STITCHED_VERIFY":
            verify_segments = []
            for seg in parsed.get("verify_segments") or []:
                if not isinstance(seg, dict):
                    continue
                itv = seg.get("interval") if isinstance(seg.get("interval"), dict) else seg
                try:
                    verify_segments.append(
                        VerifySegmentSpec(
                            interval=TimeInterval(
                                start_sec=float(itv.get("start_sec", 0.0)),
                                end_sec=float(itv.get("end_sec", 0.0)),
                            ),
                            fps=float(seg.get("fps") or 1.0),
                        )
                    )
                except Exception:
                    continue

        fallback_intervals: Optional[List[TimeInterval]] = None
        if action == "FALLBACK_REPLAN":
            fallback_intervals = []
            for itv in parsed.get("fallback_intervals") or []:
                if not isinstance(itv, dict):
                    continue
                try:
                    fallback_intervals.append(
                        TimeInterval(
                            start_sec=float(itv.get("start_sec", 0.0)),
                            end_sec=float(itv.get("end_sec", 0.0)),
                        )
                    )
                except Exception:
                    continue

        decision = CoordinatorDecision(
            action=action,  # type: ignore[arg-type]
            reasoning=str(parsed.get("reasoning") or raw_text),
            final_answer=parsed.get("final_answer"),
            verify_segments=verify_segments,
            verify_query=parsed.get("verify_query"),
            fallback_intervals=fallback_intervals,
            fallback_query=parsed.get("fallback_query"),
        )
        return decision, raw_text

    def _should_auto_stitched_verify(self, state: SharedVideoState) -> Tuple[bool, str]:
        """Upgrade FINISH -> STITCHED_VERIFY only on conflicting or weak/partial Actor evidence."""
        if not self.enable_stitched_verify or not self.enable_auto_stitched_verify:
            return False, ""
        if state.has_stitched_verified or state.remaining_budget < 8 or not state.actor_reports:
            return False, ""
        has_high_found = any(
            r.status == "FOUND" and r.confidence == "high"
            for r in state.actor_reports
        )
        answers = {
            str(r.candidate_answer).strip().upper()
            for r in state.actor_reports
            if r.status != "NOT_FOUND" and r.candidate_answer and str(r.candidate_answer).strip()
        }
        if len(answers) >= 2:
            return True, "conflicting_actor_answers"
        if has_high_found:
            return False, ""
        has_partial_or_weak_found = any(
            r.status in {"FOUND", "PARTIAL"} for r in state.actor_reports
        )
        if has_partial_or_weak_found:
            return True, "weak_or_partial_actor_evidence"
        # Skip blind stitched verification when all Actors returned NOT_FOUND.
        return False, ""

    def _build_auto_verify_segments(
        self,
        state: SharedVideoState,
        max_segments: int = 3,
    ) -> List[VerifySegmentSpec]:
        """Build up to ``max_segments`` focused verify windows from Actor evidences/coverage."""
        dur = max(0.0, float(state.duration_sec))
        if dur <= 0.0:
            return []

        min_win = min(6.0, dur)
        max_win = min(20.0, dur)

        def _focus_window(start_s: float, end_s: float) -> Optional[TimeInterval]:
            s = max(0.0, min(float(start_s), dur))
            e = max(0.0, min(float(end_s), dur))
            if e < s:
                s, e = e, s
            span = e - s
            target_span = min(max_win, max(min_win, span))
            center = (s + e) / 2.0
            win_s = max(0.0, center - target_span / 2.0)
            win_e = min(dur, win_s + target_span)
            if win_e - win_s < target_span:
                win_s = max(0.0, win_e - target_span)
            if win_e <= win_s:
                return None
            return TimeInterval(start_sec=round(win_s, 2), end_sec=round(win_e, 2))

        raw_candidates: List[Tuple[float, float]] = []
        ordered_reports = sorted(
            state.actor_reports,
            key=lambda r: 0 if r.status != "NOT_FOUND" else 1,
        )
        for rep in ordered_reports:
            for ev in rep.evidences:
                if ev.relevance in {"direct", "partial"}:
                    raw_candidates.append((ev.interval.start_sec, ev.interval.end_sec))

        if len(raw_candidates) < 2:
            uncovered = sorted(
                state.get_uncovered_intervals(min_span=10.0),
                key=lambda iv: iv.end_sec - iv.start_sec,
                reverse=True,
            )
            for iv in uncovered[:2]:
                raw_candidates.append((iv.start_sec, iv.end_sec))

        if not raw_candidates:
            for iv in state.get_covered_intervals()[:2]:
                raw_candidates.append((iv.start_sec, iv.end_sec))

        selected: List[TimeInterval] = []
        for s_raw, e_raw in raw_candidates:
            win = _focus_window(s_raw, e_raw)
            if win is None:
                continue
            mid = (win.start_sec + win.end_sec) / 2.0
            if any(prev.start_sec <= mid <= prev.end_sec for prev in selected):
                continue
            selected.append(win)
            if len(selected) >= max_segments:
                break

        return [VerifySegmentSpec(interval=itv, fps=1.0) for itv in selected]

    def _run_stitched_verify(
        self,
        *,
        decision: CoordinatorDecision,
        question: str,
        video_path: str,
        subtitles: Any,
        state: SharedVideoState,
        session_id: Any,
        max_verify_frames: Optional[int] = None,
    ) -> Tuple[str, str]:
        """Run final ``stitched_observer`` verification and finalize the answer."""
        state.has_stitched_verified = True
        segments_arg = [
            {
                "interval": seg.interval.model_dump(),
                "fps": seg.fps,
            }
            for seg in (decision.verify_segments or [])
        ]
        verify_query = decision.verify_query or question
        cap_limit = 64 if max_verify_frames is None else max(8, int(max_verify_frames))
        verify_cap = max(8, min(state.remaining_budget, cap_limit))

        t0 = time.time()
        err_msg: Optional[str] = None
        frames_used = 0
        stitched_obs_text = "Stitched verification failed."
        try:
            res = self.dispatcher.call_tool(
                {
                    "name": "stitched_observer",
                    "arguments": {
                        "segments": segments_arg,
                        "query": verify_query,
                        "max_total_frames": verify_cap,
                    },
                },
                video_path=video_path,
                subtitles=subtitles,
                duration_sec=state.duration_sec,
                max_budget_cap=verify_cap,
            )
            obs_text, payload = _extract_payload_and_text(res)
            stitched_obs_text = obs_text
            cov: List[TimeInterval] = []
            subject_updates: Dict[str, Any] = {}
            tool_usage: Optional[Dict[str, int]] = None
            if isinstance(payload, dict):
                frames_used = int((payload.get("used_budget") or {}).get("sampled_frames_count") or 0)
                for cv_item in payload.get("coverage") or []:
                    if isinstance(cv_item, dict):
                        cov.append(TimeInterval(**cv_item))
                subject_updates = _extract_subject_updates(payload)
                tool_usage = _extract_token_usage_from_payload(payload)
            t1 = time.time()
            state.record_usage(
                phase="verify",
                frames=frames_used,
                coverage=cov,
                mark_covered=True,
                subject_updates=subject_updates,
                token_usage=tool_usage,
                log_entry={
                    "session_id": session_id,
                    "phase": "verify",
                    "hypothesis_id": None,
                    "tool_name": "stitched_observer",
                    "tool_args": {"segments": segments_arg, "query": verify_query},
                    "interval": [c.model_dump() for c in cov],
                    "frames_used": frames_used,
                    "duration": t1 - t0,
                    "error": None,
                },
            )
        except Exception as exc:
            err_msg = str(exc) or repr(exc)
            t1 = time.time()
            state.record_usage(
                phase="verify",
                frames=0,
                log_entry={
                    "session_id": session_id,
                    "phase": "verify",
                    "hypothesis_id": None,
                    "tool_name": "stitched_observer",
                    "tool_args": {"segments": segments_arg, "query": verify_query},
                    "frames_used": 0,
                    "duration": t1 - t0,
                    "error": err_msg,
                },
            )
            stitched_obs_text = f"[Stitched verify error] {err_msg}"

        reports_payload = [r.model_dump() for r in state.actor_reports]
        post_prompt = ORCHESTRATOR_POST_VERIFY_PROMPT.format(
            question=question,
            actor_reports_json=json.dumps(reports_payload, ensure_ascii=False, indent=2),
            stitched_observation=stitched_obs_text,
        )
        resp = call_chat_with_retry(
            self.llm_client,
            model=self.orchestrator_model,
            messages=[{"role": "user", "content": post_prompt}],
            response_format={"type": "json_object"},
        )
        state.record_llm_usage(resp)
        raw_text = getattr(resp.choices[0].message, "content", "") or ""
        parsed = extract_json_object(raw_text) or {}
        final_answer = str(parsed.get("final_answer") or raw_text).strip()
        return final_answer, stitched_obs_text

    def _run_global_scan(
        self,
        *,
        plan: OrchestratorPlan,
        question: str,
        overview_text: str,
        video_path: str,
        subtitles: Any,
        state: SharedVideoState,
        session_id: Any,
    ) -> Tuple[str, str, str]:
        """Run a chronological whole-video ``scan_observer`` pass and synthesize the final answer."""
        scan_cap = max(4, min(state.remaining_budget, 96))
        if plan.global_scan_slices is not None:
            num_slices = int(plan.global_scan_slices)
        else:
            num_slices = min(8, max(2, int(round(state.duration_sec / 60.0)) or 4))
        num_slices = max(2, min(12, num_slices, scan_cap))
        fps = round(max(0.05, min(1.0, scan_cap / max(1.0, state.duration_sec))), 4)
        scan_query = plan.global_scan_query or question
        global_itv = {"start_sec": 0.0, "end_sec": round(state.duration_sec, 2)}

        t0 = time.time()
        err_msg: Optional[str] = None
        frames_used = 0
        scan_obs_text = "Global scan unavailable."
        try:
            res = self.dispatcher.call_tool(
                {
                    "name": "scan_observer",
                    "arguments": {
                        "global_interval": global_itv,
                        "num_slices": num_slices,
                        "query": scan_query,
                        "fps": fps,
                        "max_total_frames": scan_cap,
                    },
                },
                video_path=video_path,
                subtitles=subtitles,
                duration_sec=state.duration_sec,
                max_budget_cap=scan_cap,
            )
            obs_text, payload = _extract_payload_and_text(res)
            scan_obs_text = obs_text
            cov: List[TimeInterval] = []
            subject_updates: Dict[str, Any] = {}
            tool_usage: Optional[Dict[str, int]] = None
            if isinstance(payload, dict):
                frames_used = int((payload.get("used_budget") or {}).get("sampled_frames_count") or 0)
                for cv_item in payload.get("coverage") or []:
                    if isinstance(cv_item, dict):
                        cov.append(TimeInterval(**cv_item))
                subject_updates = _extract_subject_updates(payload)
                tool_usage = _extract_token_usage_from_payload(payload)
            t1 = time.time()
            state.record_usage(
                phase="global_scan",
                frames=frames_used,
                coverage=cov,
                mark_covered=True,
                subject_updates=subject_updates,
                token_usage=tool_usage,
                log_entry={
                    "session_id": session_id,
                    "phase": "global_scan",
                    "hypothesis_id": None,
                    "tool_name": "scan_observer",
                    "tool_args": {
                        "global_interval": global_itv,
                        "num_slices": num_slices,
                        "query": scan_query,
                        "fps": fps,
                        "max_total_frames": scan_cap,
                    },
                    "interval": [c.model_dump() for c in cov],
                    "frames_used": frames_used,
                    "duration": t1 - t0,
                    "error": None,
                },
            )
        except Exception as exc:
            err_msg = str(exc) or repr(exc)
            t1 = time.time()
            state.record_usage(
                phase="global_scan",
                frames=0,
                log_entry={
                    "session_id": session_id,
                    "phase": "global_scan",
                    "hypothesis_id": None,
                    "tool_name": "scan_observer",
                    "tool_args": {
                        "global_interval": global_itv,
                        "num_slices": num_slices,
                        "query": scan_query,
                        "fps": fps,
                        "max_total_frames": scan_cap,
                    },
                    "frames_used": 0,
                    "duration": t1 - t0,
                    "error": err_msg,
                },
            )
            scan_obs_text = f"[Global scan error] {err_msg}"

        synth_prompt = ORCHESTRATOR_GLOBAL_SCAN_SYNTHESIS_PROMPT.format(
            question=question,
            duration_sec=state.duration_sec,
            overview_summary=overview_text,
            subtitles_summary=_format_subtitles_for_planner(subtitles, question=question),
            global_scan_observation=scan_obs_text,
            subject_registry=json.dumps(state.subject_registry.subject_registry, ensure_ascii=False),
        )
        resp = call_chat_with_retry(
            self.llm_client,
            model=self.orchestrator_model,
            messages=[{"role": "user", "content": synth_prompt}],
            response_format={"type": "json_object"},
        )
        state.record_llm_usage(resp)
        raw_text = getattr(resp.choices[0].message, "content", "") or ""
        parsed = extract_json_object(raw_text) or {}
        final_answer = str(parsed.get("final_answer") or raw_text).strip()
        synth_reasoning = str(parsed.get("reasoning") or raw_text).strip()
        return final_answer, synth_reasoning, scan_obs_text

    def run(
        self,
        *,
        question: str,
        video_path: str,
        duration_sec: Optional[float] = None,
        subtitles: Any = None,
        session_id: Any = None,
        force_overview: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Run full Orchestrator - Parallel Actors - Stitched Verify pipeline on one video QA."""
        if duration_sec is None or float(duration_sec) <= 0:
            _, _, probed_dur = probe_video_metadata(video_path)
            duration_sec = probed_dur

        state = SharedVideoState(
            duration_sec=float(duration_sec),
            total_frame_budget=self.total_frame_budget,
            verbose=self.verbose,
        )
        state.log(
            f"[Session {session_id or '0'}] Video duration={state.duration_sec:.1f}s | "
            f"total_frame_budget={self.total_frame_budget}"
        )

        # 1. Conditional Overview
        state.log("[Phase 0: Overview] Evaluating whether overview is needed...")
        overview_text, overview_skip_reason = self._run_conditional_overview(
            question=question,
            video_path=video_path,
            subtitles=subtitles,
            state=state,
            session_id=session_id,
            force_overview=force_overview,
        )
        if overview_skip_reason:
            state.log(f"[Phase 0: Overview] Skipped ({overview_skip_reason})")
        else:
            state.log(
                f"[Phase 0: Overview] Completed | frames={state.overview_frames} | "
                f"remaining_budget={state.remaining_budget}"
            )

        # 2. Orchestrator Phase 1: Query-Aware Routing & Hypothesis Generation
        state.log("[Phase 1: Orchestrator Plan] Evaluating query route and hypotheses...")
        plan, plan_messages = self._plan_hypotheses(
            question=question,
            overview_text=overview_text,
            subtitles=subtitles,
            state=state,
            overview_skipped_reason=overview_skip_reason,
        )
        state.log(
            f"[Phase 1: Orchestrator Plan] route={plan.route}"
            + (f" | query_type={plan.query_type}" if plan.query_type else "")
        )

        decision_trace: List[Dict[str, Any]] = []
        actor_histories: Dict[str, List[Dict[str, Any]]] = {}
        stitched_observation: Optional[str] = None
        global_scan_observation: Optional[str] = None
        final_answer: Optional[str] = None

        if plan.route == "DIRECT_ANSWER":
            state.log("[Phase 1: Direct Answer] Overview/subtitles sufficient; skipping Actors and Phase 2.")
            final_answer = (plan.direct_answer or "").strip()
            decision_trace.append(
                {
                    "action": "DIRECT_ANSWER",
                    "reasoning": plan.reasoning,
                    "raw": "",
                }
            )
        elif plan.route == "GLOBAL_SCAN":
            state.log("[Phase 1b: Global Scan] Running chronological scan_observer across whole video...")
            final_answer, scan_reasoning, global_scan_observation = self._run_global_scan(
                plan=plan,
                question=question,
                overview_text=overview_text,
                video_path=video_path,
                subtitles=subtitles,
                state=state,
                session_id=session_id,
            )
            state.log(
                f"[Phase 1b: Global Scan] Completed | global_scan_frames={state.global_scan_frames}"
            )
            decision_trace.append(
                {
                    "action": "GLOBAL_SCAN",
                    "reasoning": scan_reasoning,
                    "raw": "",
                }
            )
        else:
            hyp_desc = ", ".join(
                f"{h.hypothesis_id}[{h.interval.start_sec:.1f}-{h.interval.end_sec:.1f}s, {h.allocated_frames}f]"
                for h in plan.hypotheses
            )
            state.log(f"[Phase 1: Orchestrator Plan] K={len(plan.hypotheses)} -> {hyp_desc}")

            # 3. Parallel Actor Execution
            state.log(f"[Phase 1b: Actors] Launching {len(plan.hypotheses)} Actor(s)...")
            _, actor_histories = self._run_actors_parallel(
                hypotheses=plan.hypotheses,
                question=question,
                video_path=video_path,
                state=state,
                session_id=session_id,
                subtitles=subtitles,
                phase="actor",
            )

            # 4. Orchestrator Phase 2: Synthesis, Fallback Replan, and Stitched Verify
            for _ in range(self.max_replans + 2):
                state.log("[Phase 2: Synthesis] Reviewing Actor reports...")
                decision, raw_decision = self._synthesize_decision(question=question, state=state)
                state.log(f"[Phase 2: Synthesis] Decision={decision.action} | {decision.reasoning}")
                decision_trace.append(
                    {
                        "action": decision.action,
                        "reasoning": decision.reasoning,
                        "raw": raw_decision,
                    }
                )

                if decision.action == "FALLBACK_REPLAN":
                    uncovered = state.get_uncovered_intervals(min_span=10.0)
                    if (
                        state.replan_count < self.max_replans
                        and state.remaining_budget >= self.min_actor_frames
                        and uncovered
                    ):
                        state.replan_count += 1
                        chosen_intervals = decision.fallback_intervals or uncovered[:2]
                        fb_query = decision.fallback_query or question
                        fb_hypotheses = [
                            Hypothesis(
                                hypothesis_id=f"F{state.replan_count}_{idx + 1}",
                                interval=itv,
                                sub_query=fb_query,
                                rationale="Fallback exploration of previously uncovered intervals.",
                                allocated_frames=max(
                                    1,
                                    min(state.remaining_budget, state.remaining_budget // min(2, len(chosen_intervals))),
                                ),
                            )
                            for idx, itv in enumerate(chosen_intervals[:2])
                        ]
                        fb_hypotheses = _deduplicate_overlapping_hypotheses(fb_hypotheses, state.duration_sec)
                        if fb_hypotheses:
                            fb_hypotheses = _normalize_budget_split(fb_hypotheses, state.remaining_budget)
                            state.log(
                                f"[Phase 2: Fallback Replan #{state.replan_count}] "
                                f"Running {len(fb_hypotheses)} fallback Actor(s)..."
                            )
                            _, fb_hist = self._run_actors_parallel(
                                hypotheses=fb_hypotheses,
                                question=fb_query,
                                video_path=video_path,
                                state=state,
                                session_id=session_id,
                                subtitles=subtitles,
                                phase="fallback",
                            )
                            actor_histories.update(fb_hist)
                            continue

                if (
                    self.enable_stitched_verify
                    and decision.action == "STITCHED_VERIFY"
                    and not state.has_stitched_verified
                    and state.remaining_budget >= 8
                    and decision.verify_segments
                ):
                    segs_desc = ", ".join(
                        f"[{s.interval.start_sec:.1f}-{s.interval.end_sec:.1f}s@{s.fps}fps]"
                        for s in decision.verify_segments
                    )
                    state.log(f"[Phase 2: Stitched Verify] Calling stitched_observer on {segs_desc}...")
                    final_answer, stitched_observation = self._run_stitched_verify(
                        decision=decision,
                        question=question,
                        video_path=video_path,
                        subtitles=subtitles,
                        state=state,
                        session_id=session_id,
                    )
                    state.log(f"[Phase 2: Stitched Verify] Completed | verify_frames={state.verify_frames}")
                    break

                # Guardrail: automatically upgrade FINISH to STITCHED_VERIFY on weak/conflicting Actors
                if decision.action == "FINISH":
                    should_verify, verify_reason = self._should_auto_stitched_verify(state)
                    if should_verify:
                        auto_segs = self._build_auto_verify_segments(state)
                        if auto_segs:
                            state.log(
                                f"[Phase 2: Guardrail] Upgrading FINISH -> STITCHED_VERIFY "
                                f"(reason={verify_reason}, remaining_budget={state.remaining_budget})"
                            )
                            auto_decision = CoordinatorDecision(
                                action="STITCHED_VERIFY",
                                reasoning=f"Guardrail auto-triggered stitched verification ({verify_reason}).",
                                verify_segments=auto_segs,
                                verify_query=question,
                            )
                            decision_trace.append(
                                {
                                    "action": "STITCHED_VERIFY_GUARDRAIL",
                                    "reasoning": auto_decision.reasoning,
                                    "raw": "",
                                }
                            )
                            final_answer, stitched_observation = self._run_stitched_verify(
                                decision=auto_decision,
                                question=question,
                                video_path=video_path,
                                subtitles=subtitles,
                                state=state,
                                session_id=session_id,
                                max_verify_frames=max(16, self.verify_reserve_frames),
                            )
                            state.log(
                                f"[Phase 2: Stitched Verify] Completed | verify_frames={state.verify_frames}"
                            )
                            break

                # FINISH (or fallback when guardrails prevent extra actions)
                if decision.final_answer is not None and str(decision.final_answer).strip():
                    final_answer = str(decision.final_answer).strip()
                    break

                # If Orchestrator requested a disallowed action without final_answer, pick best candidate.
                candidates = [
                    r.candidate_answer
                    for r in state.actor_reports
                    if r.status != "NOT_FOUND" and r.candidate_answer
                ]
                final_answer = candidates[0] if candidates else decision.reasoning
                break

        raw_final = (final_answer or "").strip()
        coerced_answer = self._coerce_mcq_answer(
            question=question,
            raw_answer=raw_final,
            reasoning=(decision_trace[-1].get("reasoning", "") if decision_trace else ""),
            state=state,
        )
        return {
            "final_answer": coerced_answer,
            "route": plan.route,
            "query_type": plan.query_type,
            "plan_parse_failed": state.plan_parse_failed,
            "overview_skipped_reason": overview_skip_reason,
            "overview_text": overview_text,
            "plan": plan.model_dump(),
            "plan_messages": plan_messages,
            "actor_reports": [r.model_dump() for r in state.actor_reports],
            "actor_histories": actor_histories,
            "decision_trace": decision_trace,
            "stitched_observation": stitched_observation,
            "global_scan_observation": global_scan_observation,
            "budget": state.budget_breakdown(),
            "usage": state.usage_breakdown(),
            "covered_intervals": [iv.model_dump() for iv in state.get_covered_intervals()],
            "replan_count": state.replan_count,
            "has_stitched_verified": state.has_stitched_verified,
            "subject_registry": state.subject_registry.subject_registry,
            "tool_call_logs": state.tool_call_logs,
        }

    def _coerce_mcq_answer(
        self,
        *,
        question: str,
        raw_answer: str,
        reasoning: str = "",
        state: Optional[SharedVideoState] = None,
    ) -> str:
        """Ensure multiple-choice questions always yield a single valid option letter."""
        opts = _detect_mcq_options(question)
        cleaned = (raw_answer or "").strip()
        if not opts:
            return cleaned

        allowed = set(opts)
        # 1. Direct single letter or prefix like "A", "(B)", "C. ...", "D: ..."
        m_direct = re.match(r"^\(?([A-E])\)?(?:\s*$|[.):]\s+)", cleaned, flags=re.IGNORECASE)
        if m_direct and m_direct.group(1).upper() in allowed:
            return m_direct.group(1).upper()

        # 2. Explicit JSON field or phrase in raw_answer or reasoning
        for text in (cleaned, reasoning or ""):
            m_json = re.search(r'"final_answer"\s*:\s*"\(?([A-E])\)?', text, flags=re.IGNORECASE)
            if m_json and m_json.group(1).upper() in allowed:
                return m_json.group(1).upper()
            m_phrase = re.search(
                r"(?:option|answer(?:\s+is)?|select|choose|pick)\s*[:\-]?\s*\(?([A-E])\b",
                text,
                flags=re.IGNORECASE,
            )
            if m_phrase and m_phrase.group(1).upper() in allowed:
                return m_phrase.group(1).upper()

        # 3. Compact LLM tie-breaker call when model refused ("None of the above") or truncated
        opts_str = ", ".join(opts)
        context_snippet = (cleaned if cleaned and cleaned != reasoning else "") or reasoning
        prompt = (
            f"Question:\n{question}\n\n"
            f"Previous analysis:\n{str(context_snippet)[:1200]}\n\n"
            f"Choose ONLY ONE letter from [{opts_str}] that best answers the question. "
            "Never reply with 'None of the above' or explanations. Reply with a single letter only."
        )
        try:
            resp = call_chat_with_retry(
                self.llm_client,
                model=self.orchestrator_model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=16,
                max_retries=2,
            )
            if state is not None:
                state.record_llm_usage(resp)
            reply = (getattr(resp.choices[0].message, "content", "") or "").strip()
            for ch in re.findall(r"\b([A-E])\b", reply.upper()):
                if ch in allowed:
                    return ch
        except Exception:
            pass

        return opts[0]
