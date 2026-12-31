"""Pixel-Grounded Uncertainty-Guided Bounded Agent for Small Open-Weight VLMs."""
from __future__ import annotations

import json
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from ..multi_agent.orchestrator import _detect_mcq_options, _format_subtitles_for_planner
from ..multi_agent.state import call_chat_with_retry, extract_json_object, extract_token_usage
from .memory import CrossQuestionVideoMemory, InEpisodeLedger, LedgerEntry
from .runtime_executor import (
    AdaptiveFPSSolver,
    AnchorSet,
    CoarseAnchorCache,
    extract_hd_pixel_frames,
    retrieve_interval_subtitles,
)
from .uncertainty import (
    UncertaintyResult,
    evaluate_mcq_response,
    evaluate_open_ended_response,
    fuse_mcq_predictions,
    fuse_open_ended_predictions,
)


def _select_context_anchors(
    coarse: AnchorSet,
    exclude_intervals: List[Tuple[float, float]],
    max_count: int,
    *,
    allow_empty_if_covered: bool = False,
) -> List[Tuple[int, float, str]]:
    """Select up to ``max_count`` evenly spaced Turn-0 anchors outside zoomed spans.

    Returns 1-indexed ``(global_idx, timestamp, data_url)`` tuples preserving ``G01..GN`` IDs.
    """
    if max_count <= 0 or not coarse.data_urls:
        return []
    candidates: List[Tuple[int, float, str]] = []
    for g_idx, (ts, url) in enumerate(zip(coarse.timestamps, coarse.data_urls), start=1):
        if any(s - 1.0 <= ts <= e + 1.0 for s, e in exclude_intervals):
            continue
        candidates.append((g_idx, ts, url))
    if not candidates:
        if allow_empty_if_covered:
            return []
        candidates = [
            (g_idx, ts, url)
            for g_idx, (ts, url) in enumerate(zip(coarse.timestamps, coarse.data_urls), start=1)
        ]
    if len(candidates) <= max_count:
        return candidates
    step = (len(candidates) - 1) / max(1, max_count - 1) if max_count > 1 else 0.0
    idxs = [int(round(k * step)) for k in range(max_count)]
    return [candidates[i] for i in dict.fromkeys(idxs)]


def _merge_hd_subtitles(
    iv_sub_text: str,
    bm25_sub_text: str,
    max_total_chars: int = 6000,
) -> str:
    """Keep BOTH local zoomed-clip subtitles and global BM25 subtitles within ``max_total_chars``."""
    def _clean(txt: str) -> str:
        s = (txt or "").strip()
        return "" if s == "No subtitles provided." else s

    local = _clean(iv_sub_text)
    glob = _clean(bm25_sub_text)
    cap = max(200, int(max_total_chars))
    if local and glob:
        local_cap = min(1800, max(600, cap // 3))
        if len(local) > local_cap:
            local = local[:local_cap] + "..."
        glob_cap = max(200, cap - len(local) - 80)
        if len(glob) > glob_cap:
            glob = glob[:glob_cap] + "..."
        return (
            f"[Zoomed Clip Subtitles]\n{local}\n\n"
            f"[Global Relevant Subtitles (BM25)]\n{glob}"
        )
    if local:
        return local[:cap] + ("..." if len(local) > cap else "")
    if glob:
        return glob[:cap] + ("..." if len(glob) > cap else "")
    return ""


_GLOBAL_SCOPE_RE = re.compile(
    r"(does not appear|not appear|not shown|not mentioned|not in the video|never appear|"
    r"which\b.{0,40}\bis not\b|sequence of events|scene orders?|chronological order|"
    r"happens first|order of (?:the )?(?:events|scenes|actions))",
    flags=re.IGNORECASE,
)


def _is_global_negation_or_order_question(question: str) -> bool:
    """Detect global negation/absence or full-video event-ordering questions."""
    return bool(_GLOBAL_SCOPE_RE.search(question or ""))


def _pick_fallback_anchor(sub_text: str, coarse: AnchorSet) -> int:
    """Pick the closest anchor to the first timestamp mentioned in BM25 subtitles, else middle."""
    import re

    m = re.search(r"\[(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)\]", sub_text or "")
    if m and coarse.timestamps:
        mid_t = (float(m.group(1)) + float(m.group(2))) / 2.0
        best_i = min(range(len(coarse.timestamps)), key=lambda i: abs(coarse.timestamps[i] - mid_t))
        return best_i + 1
    return max(1, (len(coarse.timestamps) + 1) // 2)


class PixelGroundedAgent:
    """Bounded pixel-in-context video agent with logprob gating & anchor-indexed actions."""

    def __init__(
        self,
        *,
        llm_client: Any,
        model_name: str,
        total_frame_budget: int = 96,
        coarse_frames: int = 48,
        coarse_max_edge: int = 320,
        mid_res_edge: int = 512,
        high_res_edge: int = 720,
        max_agent_turns: int = 3,
        margin_threshold: float = 0.75,
        context_anchors: int = 4,
        hw_max_images: int = 64,
        max_subtitle_chars: int = 6000,
        enable_logprob_gate: bool = True,
        enable_contrastive_prompt: bool = True,
        enable_high_res: bool = True,
        enable_spatial_crop: bool = True,
        enable_confidence_fusion: bool = True,
        enable_cross_question_memory: bool = True,
        enable_hybrid_context: bool = True,
        verbose: bool = False,
    ) -> None:
        self.llm_client = llm_client
        self.model_name = model_name
        self.total_frame_budget = max(8, int(total_frame_budget))
        self.coarse_frames = max(4, min(int(coarse_frames), self.total_frame_budget))
        self.coarse_max_edge = int(coarse_max_edge)
        self.mid_res_edge = int(mid_res_edge)
        self.high_res_edge = int(high_res_edge)
        self.max_agent_turns = max(1, int(max_agent_turns))
        self.margin_threshold = float(margin_threshold)
        self.context_anchors = max(0, int(context_anchors))
        self.hw_max_images = max(8, int(hw_max_images))
        self.max_subtitle_chars = int(max_subtitle_chars)
        self.enable_logprob_gate = bool(enable_logprob_gate)
        self.enable_contrastive_prompt = bool(enable_contrastive_prompt)
        self.enable_high_res = bool(enable_high_res)
        self.enable_spatial_crop = bool(enable_spatial_crop)
        self.enable_confidence_fusion = bool(enable_confidence_fusion)
        self.enable_cross_question_memory = bool(enable_cross_question_memory)
        self.enable_hybrid_context = bool(enable_hybrid_context)
        self.verbose = bool(verbose)

        self.anchor_cache = CoarseAnchorCache(max_entries=2)
        self.video_memory = CrossQuestionVideoMemory(max_facts_per_video=24)

    def _build_eval_messages(
        self,
        *,
        question: str,
        anchors: AnchorSet,
        duration_sec: float,
        sub_text: str,
        is_mcq: bool,
        opts: List[str],
        ledger_text: str = "",
        context_frames: Optional[List[Tuple[int, float, str]]] = None,
        contrastive_hint: str = "",
        crop_label: str = "",
        is_global_scope: bool = False,
        hybrid_chronological: bool = False,
    ) -> List[Dict[str, Any]]:
        use_hybrid = bool(hybrid_chronological and context_frames)
        header_lines = [f"Video duration: {duration_sec:.1f}s."]
        if use_hybrid and context_frames:
            header_lines.append(
                f"Below are {len(context_frames) + len(anchors.data_urls)} frames in chronological order across the FULL video: "
                f"{len(context_frames)} Global Context Anchors (Gxx, low-res timeline) interleaved with "
                f"{len(anchors.data_urls)} Zoomed Inspection Frames (Fxx [HD], high detail)."
            )
            header_lines.append(
                "Use BOTH global context anchors (Gxx) and high-detail zoomed frames (Fxx [HD]) together; "
                "absence of an object in a zoomed clip does NOT mean it never appeared elsewhere in the video."
            )
        else:
            header_lines.append(
                f"Below are {len(anchors.data_urls)} video frames labeled with Anchor IDs and timestamps."
            )
            if is_global_scope and context_frames:
                header_lines.append(
                    "Note: Absence of an object in this zoomed clip does NOT mean it never appeared elsewhere "
                    "in the video; consider both Global Context Anchors and Zoomed Frames."
                )
        if crop_label:
            header_lines.append(f"Note: The Fxx [HD] frames are spatially zoomed on region `{crop_label}`.")
        if ledger_text:
            header_lines.append(f"\nPrior Evidence Ledger:\n{ledger_text}")
        if sub_text and sub_text != "No subtitles provided.":
            header_lines.append(f"\nRelevant Transcript / Memory:\n{sub_text}")

        content: List[Dict[str, Any]] = [{"type": "text", "text": "\n".join(header_lines)}]
        if use_hybrid and context_frames:
            content.append(
                {
                    "type": "text",
                    "text": (
                        f"\n[Zoomed Inspection Frames (high detail) — Hybrid-Resolution Chronological Timeline: "
                        f"{len(context_frames)} Global (Gxx) + {len(anchors.data_urls)} HD (Fxx)]"
                    ),
                }
            )
            interleaved: List[Tuple[float, int, str, str]] = []
            for g_idx, ts, url in context_frames:
                interleaved.append((float(ts), 0, f"G{g_idx:02d} [{ts:.1f}s]", url))
            for f_idx, (ts, url) in enumerate(zip(anchors.timestamps, anchors.data_urls), start=1):
                interleaved.append((float(ts), 1, f"F{f_idx:02d} [{ts:.1f}s HD]", url))
            interleaved.sort(key=lambda item: (item[0], item[1], item[2]))
            for _, _, label, url in interleaved:
                content.append({"type": "text", "text": label})
                content.append({"type": "image_url", "image_url": {"url": url}})
        else:
            if context_frames:
                content.append({"type": "text", "text": "\n[Global Context Anchors (low-res reference)]"})
                for _, ts, url in context_frames:
                    content.append({"type": "text", "text": f"CTX [{ts:.1f}s]"})
                    content.append({"type": "image_url", "image_url": {"url": url}})
                content.append({"type": "text", "text": "\n[Zoomed Inspection Frames (high detail)]"})

            for idx, (ts, url) in enumerate(zip(anchors.timestamps, anchors.data_urls), start=1):
                content.append({"type": "text", "text": f"F{idx:02d} [{ts:.1f}s]"})
                content.append({"type": "image_url", "image_url": {"url": url}})

        if is_mcq:
            opts_str = ", ".join(opts)
            hint_block = f"\nFocus check: {contrastive_hint}\n" if contrastive_hint else ""
            prompt_tail = (
                f"\n\nQuestion:\n{question}\n{hint_block}\n"
                f"Answer with ONLY ONE single option letter from [{opts_str}]. "
                "No explanation or punctuation."
            )
        else:
            hint_block = f"\nFocus check: {contrastive_hint}\n" if contrastive_hint else ""
            prompt_tail = (
                f"\n\nQuestion:\n{question}\n{hint_block}\n"
                "Provide a concise, direct answer grounded strictly in what you see."
            )

        content.append({"type": "text", "text": prompt_tail})
        return [
            {"role": "system", "content": "You are a precise video understanding assistant."},
            {"role": "user", "content": content},
        ]

    def _build_action_prompt(
        self,
        *,
        anchors: AnchorSet,
        ledger_text: str,
        turn: int,
        max_turns: int,
        remaining_budget: int,
        is_mcq: bool,
        top2: Tuple[str, str],
        provisional_ans: str,
        coarse_anchors: Optional[AnchorSet] = None,
        is_global_scope: bool = False,
    ) -> str:
        id_list = ", ".join(
            f"F{i:02d}={ts:.1f}s" for i, ts in enumerate(anchors.timestamps, start=1)
        )
        show_global = turn >= 2 and coarse_anchors is not None and bool(coarse_anchors.timestamps)
        actions_doc = (
            '- "zoom": inspect around 1 anchor or range, e.g. {"action":"zoom","frames":[14],"reason":"..."}'
            + (' or jump globally via {"action":"zoom","frames":["G18"],"reason":"jump to another segment"}\n' if show_global else "\n")
            + '- "compare": stitch 2-3 distant anchors, e.g. {"action":"compare","frames":[8,35],"reason":"..."}\n'
        )
        if self.enable_spatial_crop:
            actions_doc += (
                '- "crop": magnify one region of 1 anchor '
                '(region in ["top_left","top_right","bottom_left","bottom_right","center"]), '
                'e.g. {"action":"crop","frame":14,"region":"top_right","reason":"..."}\n'
            )
        actions_doc += '- "finish": stop if current pixels already suffice, e.g. {"action":"finish","reason":"..."}'

        focus_line = ""
        if is_mcq and self.enable_contrastive_prompt and top2[0] and top2[1]:
            focus_line = f"You are currently uncertain between options `{top2[0]}` and `{top2[1]}`.\n"
        elif provisional_ans:
            focus_line = f"Your provisional answer is `{provisional_ans}`, but visual confidence is low.\n"

        if show_global and coarse_anchors is not None:
            g_list = ", ".join(
                f"G{i:02d}={ts:.1f}s" for i, ts in enumerate(coarse_anchors.timestamps, start=1)
            )
            anchor_block = (
                f"Local Zoom Anchors (for finer zoom/crop): {id_list}\n"
                'Global Video Timeline (use "G<id>" to jump to a DIFFERENT part of the video if this clip missed the target): '
                f"{g_list}\n\n"
            )
        else:
            anchor_block = f"Current Anchor IDs: {id_list}\n\n"

        return (
            f"[Turn {turn}/{max_turns} | Remaining frame budget: {remaining_budget}]\n"
            f"{focus_line}"
            f"Evidence Ledger:\n{ledger_text}\n\n"
            f"{anchor_block}"
            f"Choose the single best NEXT action to resolve your uncertainty:\n{actions_doc}\n"
            "Return ONLY a valid JSON object (no markdown, no timestamps; use integer local IDs"
            + (' or "G<id>" global IDs).' if show_global else ").")
        )

    def run(
        self,
        *,
        question: str,
        video_path: str,
        duration_sec: Optional[float] = None,
        subtitles: Any = None,
        session_id: Any = None,
        is_mcq: bool = True,
    ) -> Dict[str, Any]:
        opts = _detect_mcq_options(question) if is_mcq else []
        if is_mcq and not opts:
            opts = ["A", "B", "C", "D"]
        is_global_scope = _is_global_negation_or_order_question(question)

        # Combine subtitles with Cross-Question Video Memory for BM25 lookup (0 GPU frames).
        combined_subs: List[Any] = list(subtitles) if isinstance(subtitles, list) else []
        if self.enable_cross_question_memory:
            mem_rows = self.video_memory.as_subtitle_rows(video_path)
            if mem_rows:
                combined_subs = combined_subs + mem_rows
        bm25_sub_text = (
            _format_subtitles_for_planner(combined_subs, question=question, max_chars=self.max_subtitle_chars)
            if combined_subs
            else ""
        )

        # Turn 0: Direct coarse visual probe
        coarse_n = min(self.coarse_frames, self.total_frame_budget)
        coarse_anchors = self.anchor_cache.get_or_decode(
            video_path, coarse_n, self.coarse_max_edge, duration_hint=duration_sec
        )
        dur = coarse_anchors.duration_sec
        used_frames = len(coarse_anchors.data_urls)
        remaining_budget = max(0, self.total_frame_budget - used_frames)

        prompt_tokens = 0
        completion_tokens = 0
        llm_calls = 0
        tool_logs: List[Dict[str, Any]] = []
        actions_taken: List[str] = []
        ledger = InEpisodeLedger()

        def _add_usage(resp: Any) -> None:
            nonlocal prompt_tokens, completion_tokens, llm_calls
            u = extract_token_usage(resp)
            prompt_tokens += u["prompt_tokens"]
            completion_tokens += u["completion_tokens"]
            llm_calls += 1

        turn0_messages = self._build_eval_messages(
            question=question,
            anchors=coarse_anchors,
            duration_sec=dur,
            sub_text=bm25_sub_text,
            is_mcq=is_mcq,
            opts=opts,
        )
        resp0 = call_chat_with_retry(
            self.llm_client,
            model=self.model_name,
            messages=turn0_messages,
            temperature=0.0,
            max_tokens=8 if is_mcq else 128,
            logprobs=True,
            top_logprobs=5,
        )
        _add_usage(resp0)

        res0: UncertaintyResult = (
            evaluate_mcq_response(resp0, question, opts)
            if is_mcq
            else evaluate_open_ended_response(resp0)
        )
        ledger.add(
            LedgerEntry(
                turn=0,
                action="coarse_probe",
                intervals=[(0.0, round(dur, 1))],
                resolution=self.coarse_max_edge,
                frames_used=used_frames,
                note="Global coarse scan",
                candidate_answer=res0.answer,
                margin=res0.margin,
            )
        )
        if self.verbose:
            print(
                f"[PixelAgent {session_id} | T0] ans={res0.answer!r} margin={res0.margin:.3f} "
                f"has_lp={res0.has_logprobs} frames={used_frames}/{self.total_frame_budget}",
                flush=True,
            )

        early_exit = bool(
            self.enable_logprob_gate
            and res0.has_logprobs
            and not res0.invalid_format
            and res0.margin >= self.margin_threshold
        )

        best_hd: Optional[UncertaintyResult] = None
        hd_results: List[UncertaintyResult] = []
        current_anchors = coarse_anchors
        current_res = res0
        active_messages = turn0_messages + [
            {"role": "assistant", "content": res0.raw_text or res0.answer}
        ]

        if not early_exit:
            for turn in range(1, self.max_agent_turns + 1):
                if remaining_budget < 4:
                    break
                act_prompt = self._build_action_prompt(
                    anchors=current_anchors,
                    ledger_text=ledger.format_compact(),
                    turn=turn,
                    max_turns=self.max_agent_turns,
                    remaining_budget=remaining_budget,
                    is_mcq=is_mcq,
                    top2=current_res.top2,
                    provisional_ans=current_res.answer,
                    coarse_anchors=(coarse_anchors if turn >= 2 else None),
                    is_global_scope=is_global_scope,
                )
                act_messages = active_messages + [{"role": "user", "content": act_prompt}]
                t0 = time.time()
                act_resp = call_chat_with_retry(
                    self.llm_client,
                    model=self.model_name,
                    messages=act_messages,
                    response_format={"type": "json_object"},
                    temperature=0.0,
                    max_tokens=160,
                )
                _add_usage(act_resp)
                raw_act_txt = (getattr(act_resp.choices[0].message, "content", "") or "").strip()
                act_dict = extract_json_object(raw_act_txt)
                if not isinstance(act_dict, dict) or not act_dict.get("action"):
                    if turn == 1:
                        fallback_id = _pick_fallback_anchor(bm25_sub_text, current_anchors)
                        act_dict = {"action": "zoom", "frames": [fallback_id], "reason": "fallback_parse"}
                    else:
                        act_dict = {"action": "finish", "reason": "fallback_parse"}

                act_name = str(act_dict.get("action") or "finish").strip().lower()
                if act_name == "finish":
                    if self.verbose:
                        print(f"[PixelAgent {session_id} | T{turn}] action=finish", flush=True)
                    break

                plan = AdaptiveFPSSolver.resolve_action(
                    act_dict,
                    current_anchors,
                    remaining_budget,
                    turns_remaining=(self.max_agent_turns - turn + 1),
                    ledger=ledger,
                    coarse_anchors=coarse_anchors,
                    hw_max_images=self.hw_max_images,
                    context_anchors=self.context_anchors,
                    mid_res_edge=self.mid_res_edge,
                    high_res_edge=self.high_res_edge,
                    enable_high_res=self.enable_high_res,
                    enable_spatial_crop=self.enable_spatial_crop,
                )
                hd_urls, hd_ts = extract_hd_pixel_frames(
                    video_path,
                    plan.intervals_with_fps,
                    max_edge=plan.max_edge,
                    max_total_frames=plan.max_total_frames,
                    crop_region=plan.crop_region,
                )
                if not hd_urls:
                    break

                frames_new = len(hd_urls)
                used_frames += frames_new
                remaining_budget = max(0, self.total_frame_budget - used_frames)
                actions_taken.append(plan.action)

                spans_only = [(s, e) for s, e, _ in plan.intervals_with_fps]
                iv_sub_text = retrieve_interval_subtitles(subtitles, spans_only)
                max_ctx_slots = max(0, self.hw_max_images - len(hd_urls))
                if self.enable_hybrid_context:
                    ctx_frames = _select_context_anchors(
                        coarse_anchors,
                        spans_only,
                        max_ctx_slots,
                        allow_empty_if_covered=True,
                    )
                    hd_sub_text = _merge_hd_subtitles(
                        iv_sub_text, bm25_sub_text, self.max_subtitle_chars
                    )
                else:
                    ctx_count = (
                        min(12, max(self.context_anchors, max_ctx_slots))
                        if is_global_scope
                        else self.context_anchors
                    )
                    ctx_count = min(ctx_count, max_ctx_slots)
                    ctx_frames = _select_context_anchors(
                        coarse_anchors,
                        spans_only,
                        ctx_count,
                        allow_empty_if_covered=False,
                    )
                    hd_sub_text = iv_sub_text or bm25_sub_text[:1500]

                hd_anchors = AnchorSet(
                    data_urls=hd_urls,
                    timestamps=hd_ts,
                    duration_sec=dur,
                    video_fps=coarse_anchors.video_fps,
                    delta0=(max(spans_only[0][1] - spans_only[0][0], 1.0) / max(1, len(hd_ts) - 1)),
                    resolution=plan.max_edge,
                )
                contrastive_hint = ""
                if self.enable_contrastive_prompt:
                    if is_mcq and current_res.top2[0] and current_res.top2[1]:
                        contrastive_hint = (
                            f"Distinguish carefully between option `{current_res.top2[0]}` and "
                            f"`{current_res.top2[1]}` using the high-detail frames below."
                        )
                    elif not is_mcq and current_res.answer:
                        contrastive_hint = (
                            f"Verify or refine provisional answer `{current_res.answer[:120]}` "
                            "using the high-detail frames below."
                        )

                # One-Turn Frame Release for prior HD pixels; optionally interleave full Turn-0 global anchors.
                hd_messages = self._build_eval_messages(
                    question=question,
                    anchors=hd_anchors,
                    duration_sec=dur,
                    sub_text=hd_sub_text,
                    is_mcq=is_mcq,
                    opts=opts,
                    ledger_text=ledger.format_compact(),
                    context_frames=ctx_frames,
                    contrastive_hint=contrastive_hint,
                    crop_label=plan.crop_region or "",
                    is_global_scope=is_global_scope,
                    hybrid_chronological=self.enable_hybrid_context,
                )
                hd_resp = call_chat_with_retry(
                    self.llm_client,
                    model=self.model_name,
                    messages=hd_messages,
                    temperature=0.0,
                    max_tokens=8 if is_mcq else 128,
                    logprobs=True,
                    top_logprobs=5,
                )
                _add_usage(hd_resp)
                t1 = time.time()

                res_t = (
                    evaluate_mcq_response(hd_resp, question, opts)
                    if is_mcq
                    else evaluate_open_ended_response(hd_resp)
                )
                reason_str = str(act_dict.get("reason") or "")[:90]
                ledger.add(
                    LedgerEntry(
                        turn=turn,
                        action=plan.action,
                        intervals=spans_only,
                        resolution=plan.max_edge,
                        frames_used=frames_new,
                        note=reason_str,
                        candidate_answer=res_t.answer,
                        margin=res_t.margin,
                    )
                )
                if self.enable_cross_question_memory and spans_only:
                    fact_txt = f"{reason_str} (ans={res_t.answer[:60]})" if reason_str else f"inspected for: {question[:70]}"
                    self.video_memory.add_fact(video_path, spans_only[0][0], spans_only[0][1], fact_txt)

                tool_logs.append(
                    {
                        "session_id": session_id,
                        "turn": turn,
                        "action": plan.action,
                        "raw_action": act_dict,
                        "intervals_with_fps": [
                            {"start_sec": s, "end_sec": e, "fps": f}
                            for s, e, f in plan.intervals_with_fps
                        ],
                        "resolution": plan.max_edge,
                        "crop_region": plan.crop_region,
                        "anti_revisit": plan.anti_revisit_applied,
                        "timestamp_recovered": plan.timestamp_recovered,
                        "global_jump": plan.global_jump_applied,
                        "frames_used": frames_new,
                        "context_frames_reused": len(ctx_frames),
                        "total_prompt_images": len(ctx_frames) + frames_new,
                        "candidate_answer": res_t.answer,
                        "margin": res_t.margin,
                        "duration": round(t1 - t0, 3),
                    }
                )
                if self.verbose:
                    print(
                        f"[PixelAgent {session_id} | T{turn}] action={plan.action} spans={spans_only} "
                        f"@{plan.max_edge}px frames={frames_new} ctx_reused={len(ctx_frames)} "
                        f"prompt_imgs={len(ctx_frames) + frames_new} -> ans={res_t.answer!r} margin={res_t.margin:.3f}",
                        flush=True,
                    )

                if not res_t.invalid_format:
                    hd_results.append(res_t)
                    if best_hd is None or res_t.margin >= best_hd.margin:
                        best_hd = res_t
                current_anchors = hd_anchors
                current_res = res_t
                active_messages = hd_messages + [
                    {"role": "assistant", "content": res_t.raw_text or res_t.answer}
                ]
                if self.enable_logprob_gate and res_t.has_logprobs and not res_t.invalid_format and res_t.margin >= self.margin_threshold:
                    break

        # Confidence-gated answer fusion / rollback
        rolled_back = False
        final_probs: Dict[str, float] = dict(res0.probs)
        if not actions_taken or best_hd is None:
            final_answer = res0.answer
            final_margin = res0.margin
        elif is_mcq:
            final_answer, final_margin, final_probs, rolled_back = fuse_mcq_predictions(
                res0,
                best_hd,
                enable_fusion=self.enable_confidence_fusion,
                hd_turns=hd_results,
                is_global_scope=is_global_scope,
            )
        else:
            final_answer, final_margin, rolled_back = fuse_open_ended_predictions(
                res0,
                best_hd,
                enable_fusion=self.enable_confidence_fusion,
                is_global_scope=is_global_scope,
            )

        if not actions_taken:
            route = "PIXEL_EARLY_EXIT"
        elif len(set(actions_taken)) > 1:
            route = "PIXEL_MULTI_STEP"
        elif actions_taken[0] == "compare":
            route = "PIXEL_COMPARE"
        elif actions_taken[0] == "crop":
            route = "PIXEL_CROP"
        else:
            route = "PIXEL_ZOOM"

        invalid_fmt = (final_answer not in set(opts)) if is_mcq else (not bool(final_answer.strip()))
        zoom_frames = max(0, used_frames - len(coarse_anchors.data_urls))
        return {
            "final_answer": final_answer,
            "raw_response": (best_hd.raw_text if best_hd and not rolled_back else res0.raw_text),
            "invalid_format": bool(invalid_fmt),
            "route": route,
            "early_exit": early_exit,
            "rolled_back": bool(rolled_back),
            "turn0_answer": res0.answer,
            "turn0_margin": res0.margin,
            "turn0_has_logprobs": res0.has_logprobs,
            "turn0_probs": res0.probs,
            "final_margin": final_margin,
            "final_probs": final_probs,
            "actions_taken": actions_taken,
            "budget": {
                "total_frame_budget": self.total_frame_budget,
                "overview_frames": len(coarse_anchors.data_urls),
                "cached_overview_frames": 0,
                "global_scan_frames": 0,
                "actor_frames": zoom_frames,
                "verify_frames": 0,
                "fallback_frames": 0,
                "total_frames_used": used_frames,
                "real_gpu_frames": used_frames,
                "remaining_budget": remaining_budget,
                "budget_overflow": bool(used_frames > self.total_frame_budget),
            },
            "real_gpu_frames": used_frames,
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
                "llm_calls": llm_calls,
            },
            "tool_call_logs": tool_logs,
            "ledger": ledger.format_compact(),
        }
