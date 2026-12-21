"""Controlled VideoSeek ReAct baseline runner (Sec. 3.2 & 4.1 of VideoSeek paper).

Implements the exact 3-tool hierarchy parameterized by ``--alpha`` (default alpha=2
for LongVideoBench & Video-MME):
  - ``overview``: uniformly samples ``16 * alpha`` frames (no cross-question cache).
  - ``skim``: interval span >= ``4 * alpha`` sec, uniformly samples ``4 * alpha`` frames (320px).
  - ``focus``: 1 FPS high-res (720px), clip length capped at ``4 * alpha`` sec.
  - ``finish``: returns final answer and stops.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Optional, Tuple

from benchmarks.benchmarks import load_benchmark
from eval.infer_bench_multi_agent import (
    _load_subtitles_any,
    _query_peak_vram_gb,
    _safe_path_label,
    _str2bool,
)
from eval.infer_uniform_baseline import _parse_mcq_prediction
from utils.eval_utils import eval_open_ended
from utils.tool_patch import ToolDispatcher
from vcs.llm_client import build_llm_client
from vcs.multi_agent.actor import _extract_payload_and_text, _extract_token_usage_from_payload
from vcs.multi_agent.orchestrator import _detect_mcq_options, _format_subtitles_for_planner
from vcs.multi_agent.state import call_chat_with_retry, extract_token_usage
from vcs.utils import probe_video_metadata
from vcs.vcs_dispatcher import VCSDispatcher
from vcs.vcs_utils import StopException, strip_image_urls

RUN_START_TIME = time.strftime("%Y%m%d_%H%M%S")

VIDEOSEEK_SYSTEM_PROMPT = """You are VideoSeek, an agentic video-question-answering assistant operating in a THINK -> ACT -> OBSERVE loop.
You have at most {max_turns} turns to inspect the video and call `finish`.

Available Tools (alpha={alpha}):
1. `overview`: Rapidly samples {overview_frames} uniform frames across the entire video to build a coarse storyline.
2. `skim`: Low-cost coarse glance over a candidate interval (minimum {min_skim_span:.0f}s) sampling {skim_frames} frames.
3. `focus`: Fine-grained 1 FPS inspection of a short clip (capped at {focus_max_span:.0f}s) at high resolution.
4. `finish`: Submit the final answer and terminate.

Workflow:
- Start with `overview` to locate candidate time spans (unless the question gives an explicit timestamp or subtitles already pinpoint the moment).
- Use `skim` on promising spans to narrow down where the evidence appears.
- Use `focus` on short clips to verify fine visual details (text, counts, actions) before answering.
- Once confident, call `finish`. For multiple-choice questions, `answer` MUST be ONLY ONE single option letter (e.g., "A", "B", "C", "D", or "E")."""


def _enforce_videoseek_args(
    tool_name: str,
    raw_args: Dict[str, Any],
    *,
    alpha: int,
    duration_sec: float,
    remaining_budget: Optional[int] = None,
) -> Dict[str, Any]:
    """Enforce VideoSeek paper's alpha-scaled tool constraints."""
    args = dict(raw_args or {})
    name = tool_name.lower()
    dur = max(0.1, float(duration_sec))
    overview_n = max(8, 16 * alpha)
    skim_n = max(4, 4 * alpha)
    span_unit = float(4 * alpha)

    if name == "overview":
        n = overview_n
        if remaining_budget is not None:
            n = max(8, min(n, remaining_budget))
        args["num_frames"] = n
        return args

    if name in {"skim", "focus"}:
        itv = args.get("interval")
        if isinstance(itv, dict):
            s = float(itv.get("start_sec", 0.0))
            e = float(itv.get("end_sec", min(dur, s + span_unit)))
        else:
            s, e = 0.0, min(dur, span_unit)
        if e < s:
            s, e = e, s
        s = max(0.0, min(s, dur))
        e = max(0.0, min(e, dur))
        span = e - s

        if name == "skim":
            target_min = min(span_unit, dur)
            if span < target_min:
                center = (s + e) / 2.0
                s = max(0.0, center - target_min / 2.0)
                e = min(dur, s + target_min)
                if e - s < target_min:
                    s = max(0.0, e - target_min)
                span = max(0.1, e - s)
            frame_cap = skim_n
            if remaining_budget is not None:
                frame_cap = max(1, min(frame_cap, remaining_budget))
            args["interval"] = {"start_sec": round(s, 2), "end_sec": round(e, 2)}
            args["fps"] = round(max(0.01, frame_cap / max(0.1, span)), 4)
            args["detail_level"] = "low"
            args["max_total_frames"] = frame_cap
            return args

        # focus: 1 FPS capped at 4*alpha seconds
        if span > span_unit:
            center = (s + e) / 2.0
            s = max(0.0, center - span_unit / 2.0)
            e = min(dur, s + span_unit)
            if e - s < span_unit:
                s = max(0.0, e - span_unit)
        elif span < 1.0:
            center = (s + e) / 2.0
            s = max(0.0, center - min(2.0, dur / 2.0))
            e = min(dur, s + min(4.0, dur))
            if e - s < min(4.0, dur):
                s = max(0.0, e - min(4.0, dur))
        frame_cap = skim_n
        if remaining_budget is not None:
            frame_cap = max(1, min(frame_cap, remaining_budget))
        args["interval"] = {"start_sec": round(s, 2), "end_sec": round(e, 2)}
        args["fps"] = 1.0
        args["detail_level"] = "high"
        args["max_total_frames"] = frame_cap
        return args

    return args


class VideoSeekAgent:
    """Single-agent ReAct VideoSeek runner reusing LensWalk's VCSDispatcher & observers."""

    def __init__(
        self,
        *,
        dispatcher: VCSDispatcher,
        llm_client: Any,
        model_name: str,
        alpha: int = 2,
        max_turns: int = 10,
        max_frame_budget: int = 0,
        max_subtitle_chars: int = 6000,
        verbose: bool = False,
    ) -> None:
        self.dispatcher = dispatcher
        self.llm_client = llm_client
        self.model_name = model_name
        self.alpha = max(1, int(alpha))
        self.max_turns = max(1, int(max_turns))
        self.max_frame_budget = max(0, int(max_frame_budget))
        self.max_subtitle_chars = int(max_subtitle_chars)
        self.verbose = bool(verbose)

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
        if duration_sec is None or float(duration_sec) <= 0:
            _, _, probed_dur = probe_video_metadata(video_path)
            duration_sec = float(probed_dur)
        dur = float(duration_sec)

        overview_n = max(8, 16 * self.alpha)
        skim_n = max(4, 4 * self.alpha)
        span_unit = float(4 * self.alpha)

        sys_prompt = VIDEOSEEK_SYSTEM_PROMPT.format(
            max_turns=self.max_turns,
            alpha=self.alpha,
            overview_frames=overview_n,
            min_skim_span=span_unit,
            skim_frames=skim_n,
            focus_max_span=span_unit,
        )
        usr_lines = [
            f"Total video duration: {dur:.1f} seconds.",
        ]
        if subtitles:
            sub_txt = _format_subtitles_for_planner(
                subtitles, question=question, max_chars=self.max_subtitle_chars
            )
            if sub_txt and sub_txt != "No subtitles provided.":
                usr_lines.append(f"\nSubtitles:\n{sub_txt}")
        usr_lines.append(f"\nQuestion:\n{question}")
        if is_mcq:
            opts = _detect_mcq_options(question)
            opts_str = ", ".join(opts) if opts else "A, B, C, D"
            usr_lines.append(
                f"\nWhen calling `finish`, set `answer` to ONLY ONE option letter from [{opts_str}]."
            )

        chat_history: List[Dict[str, Any]] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": "\n".join(usr_lines)},
        ]

        tool_logs: List[Dict[str, Any]] = []
        total_frames = 0
        overview_frames = 0
        skim_frames = 0
        focus_frames = 0
        tool_errors = 0
        hit_max_turns = False
        prompt_tokens = 0
        completion_tokens = 0
        llm_calls = 0
        raw_answer = ""

        def _add_usage(u: Dict[str, int]) -> None:
            nonlocal prompt_tokens, completion_tokens, llm_calls
            prompt_tokens += max(0, int(u.get("prompt_tokens") or 0))
            completion_tokens += max(0, int(u.get("completion_tokens") or 0))
            calls = int(u.get("calls") or 0)
            if calls > 0:
                llm_calls += calls
            elif u.get("prompt_tokens") or u.get("completion_tokens"):
                llm_calls += 1

        all_schemas = self.dispatcher.get_tool_schemas({"overview", "skim", "focus", "finish"})
        finished = False

        for turn in range(self.max_turns):
            rem_budget: Optional[int] = (
                max(0, self.max_frame_budget - total_frames) if self.max_frame_budget > 0 else None
            )
            if rem_budget is not None and rem_budget <= 0:
                hit_max_turns = True
                break

            resp = call_chat_with_retry(
                self.llm_client,
                model=self.model_name,
                messages=chat_history,
                tools=all_schemas or None,
            )
            llm_usage = extract_token_usage(resp)
            llm_usage["calls"] = 1
            _add_usage(llm_usage)

            msg = resp.choices[0].message
            msg_dict = msg.model_dump() if hasattr(msg, "model_dump") else {
                "role": "assistant",
                "content": getattr(msg, "content", None),
            }
            chat_history.append(msg_dict)

            tool_calls = getattr(msg, "tool_calls", None) or []
            if not tool_calls:
                content_txt = (getattr(msg, "content", "") or "").strip()
                if content_txt:
                    raw_answer = content_txt
                    if is_mcq:
                        cand, bad = _parse_mcq_prediction(content_txt, question)
                        if not bad:
                            raw_answer = cand
                            finished = True
                            break
                chat_history.append(
                    {
                        "role": "user",
                        "content": "Please invoke one of `overview`, `skim`, `focus`, or `finish`.",
                    }
                )
                continue

            for tc in tool_calls:
                parsed = self.dispatcher.parse_tool_call(tc)
                if isinstance(parsed, tuple):
                    parsed_call, tc_json = parsed
                else:
                    parsed_call, tc_json = parsed, tc
                tc_id = tc_json.get("id") if isinstance(tc_json, dict) else getattr(tc, "id", f"vs_{turn}")
                if not parsed_call:
                    tool_errors += 1
                    chat_history.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc_id,
                            "name": "unknown",
                            "content": "[Tool error] Could not parse tool call JSON arguments.",
                        }
                    )
                    continue

                tool_name = str(parsed_call.get("name") or "").strip().lower()
                if tool_name not in {"overview", "skim", "focus", "finish"}:
                    tool_errors += 1
                    chat_history.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc_id,
                            "name": tool_name,
                            "content": f"[Tool error] Unknown tool `{tool_name}`. Use overview, skim, focus, or finish.",
                        }
                    )
                    continue

                enforced_args = _enforce_videoseek_args(
                    tool_name,
                    parsed_call.get("arguments") or {},
                    alpha=self.alpha,
                    duration_sec=dur,
                    remaining_budget=rem_budget,
                )
                t0 = time.time()
                err_msg: Optional[str] = None
                frames_used = 0
                obs_text = ""
                payload: Optional[Dict[str, Any]] = None
                try:
                    if self.verbose:
                        print(
                            f"[VideoSeek {session_id} | Turn {turn + 1}/{self.max_turns}] "
                            f"{tool_name}({json.dumps(enforced_args, ensure_ascii=False)})",
                            flush=True,
                        )
                    raw_res = self.dispatcher.call_tool(
                        {"name": tool_name, "arguments": enforced_args},
                        video_path=video_path,
                        subtitles=subtitles,
                        duration_sec=dur,
                        max_budget_cap=enforced_args.get("max_total_frames")
                        if tool_name in {"skim", "focus"}
                        else (enforced_args.get("num_frames") if tool_name == "overview" else None),
                    )
                    obs_text, payload = _extract_payload_and_text(raw_res)
                except StopException as stop_exc:
                    raw_answer = str(stop_exc).strip()
                    t1 = time.time()
                    tool_logs.append(
                        {
                            "session_id": session_id,
                            "turn": turn + 1,
                            "tool_name": "finish",
                            "tool_args": enforced_args,
                            "frames_used": 0,
                            "duration": round(t1 - t0, 3),
                            "error": None,
                        }
                    )
                    finished = True
                    break
                except Exception as exc:
                    err_msg = str(exc) or repr(exc)
                    tool_errors += 1
                    obs_text = f"[Tool error] {err_msg}"

                t1 = time.time()
                if isinstance(payload, dict):
                    frames_used = int((payload.get("used_budget") or {}).get("sampled_frames_count") or 0)
                    _add_usage(_extract_token_usage_from_payload(payload))
                total_frames += frames_used
                if tool_name == "overview":
                    overview_frames += frames_used
                elif tool_name == "skim":
                    skim_frames += frames_used
                elif tool_name == "focus":
                    focus_frames += frames_used

                tool_logs.append(
                    {
                        "session_id": session_id,
                        "turn": turn + 1,
                        "tool_name": tool_name,
                        "tool_args": enforced_args,
                        "frames_used": frames_used,
                        "duration": round(t1 - t0, 3),
                        "error": err_msg,
                    }
                )
                chat_history.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "name": tool_name,
                        "content": obs_text,
                    }
                )
                if self.max_frame_budget > 0:
                    rem_budget = max(0, self.max_frame_budget - total_frames)

            if finished:
                break

        # VideoSeek Sec. 3.2 fallback: direct-answer instruction I_answer when turn limit is reached.
        if not finished:
            hit_max_turns = True
            if is_mcq:
                opts = _detect_mcq_options(question)
                opts_str = ", ".join(opts) if opts else "A, B, C, D"
                final_prompt = (
                    "Turn or budget limit reached. Based strictly on your previous observations, "
                    f"answer the question with ONLY ONE single option letter from [{opts_str}]. "
                    "Do not output explanations."
                )
            else:
                final_prompt = (
                    "Turn or budget limit reached. Based strictly on your previous observations, "
                    "provide a concise direct answer to the question."
                )
            chat_history.append({"role": "user", "content": final_prompt})
            resp = call_chat_with_retry(
                self.llm_client,
                model=self.model_name,
                messages=chat_history,
                temperature=0.0,
                max_tokens=64,
            )
            llm_usage = extract_token_usage(resp)
            llm_usage["calls"] = 1
            _add_usage(llm_usage)
            raw_answer = (getattr(resp.choices[0].message, "content", "") or "").strip()

        if is_mcq:
            final_answer, invalid_fmt = _parse_mcq_prediction(raw_answer, question)
        else:
            final_answer, invalid_fmt = raw_answer, (not bool(raw_answer))

        budget_dict: Dict[str, Any] = {
            "total_frame_budget": self.max_frame_budget,
            "overview_frames": overview_frames,
            "cached_overview_frames": 0,
            "global_scan_frames": skim_frames,
            "actor_frames": focus_frames,
            "verify_frames": 0,
            "fallback_frames": 0,
            "total_frames_used": total_frames,
            "real_gpu_frames": total_frames,
            "remaining_budget": max(0, self.max_frame_budget - total_frames) if self.max_frame_budget > 0 else 0,
            "budget_overflow": bool(self.max_frame_budget > 0 and total_frames > self.max_frame_budget),
        }
        return {
            "final_answer": final_answer,
            "raw_response": raw_answer,
            "invalid_format": bool(invalid_fmt),
            "hit_max_turns": bool(hit_max_turns),
            "tool_errors": tool_errors,
            "route": "VIDEOSEEK",
            "budget": budget_dict,
            "real_gpu_frames": total_frames,
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
                "llm_calls": llm_calls,
            },
            "tool_call_logs": tool_logs,
            "chat_history": strip_image_urls(chat_history),
        }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run VideoSeek ReAct single-agent baseline.")
    p.add_argument("--tool_config", default="tool_configs/videoseek.yaml")
    p.add_argument("--bench_name", required=True, help="JSON/JSONL benchmark path.")
    p.add_argument("--video_root", default="")
    p.add_argument("--subtitle_root", default="")
    p.add_argument("--use_subtitle", type=_str2bool, default=False)
    p.add_argument("--question_type", default="multiple-choice", choices=["multiple-choice", "open-ended"])

    p.add_argument("--model_name_or_path", default="Qwen/Qwen3-VL-8B-Instruct")
    p.add_argument("--mllm_backend", default="")
    p.add_argument("--llm_backend", default="auto", choices=["auto", "litellm", "openai"])

    p.add_argument("--alpha", type=int, default=2, help="VideoSeek scaling factor (alpha=2 for LVB/VMME).")
    p.add_argument("--max_turns", type=int, default=10)
    p.add_argument("--max_frame_budget", type=int, default=0, help="0 = uncapped (paper default).")
    p.add_argument("--max_subtitle_chars", type=int, default=6000)
    p.add_argument("--tool_call_strict_schema", type=_str2bool, default=False)

    p.add_argument("--data_start", type=int, default=0)
    p.add_argument("--data_end", type=int, default=-1)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--output_dir", default="results")
    p.add_argument("--custom_name", default="")
    p.add_argument("--resume", type=_str2bool, default=False)
    p.add_argument("--resume_log_path", default="")
    p.add_argument("--verbose", action="store_true")
    return p


def main(argv: Optional[List[str]] = None) -> Dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    if args.mllm_backend:
        os.environ["MLLM_BACKEND"] = args.mllm_backend
    elif not os.getenv("MLLM_BACKEND"):
        os.environ["MLLM_BACKEND"] = args.model_name_or_path
    if args.llm_backend != "auto":
        os.environ["LENSWALK_LLM_BACKEND"] = args.llm_backend

    dispatcher = VCSDispatcher(
        agent_tool_call="return",
        strict_call=args.tool_call_strict_schema,
        subject_registry=False,
    )
    dispatcher.load_config(args.tool_config)
    llm_client = build_llm_client(for_tool=False, backend=args.llm_backend)

    agent = VideoSeekAgent(
        dispatcher=dispatcher,
        llm_client=llm_client,
        model_name=args.model_name_or_path,
        alpha=args.alpha,
        max_turns=args.max_turns,
        max_frame_budget=args.max_frame_budget,
        max_subtitle_chars=args.max_subtitle_chars,
        verbose=args.verbose,
    )

    label = _safe_path_label(args.bench_name)
    model_short = args.model_name_or_path.split("/")[-1]
    if args.resume and args.resume_log_path:
        save_dir = Path(args.resume_log_path)
        save_dir.mkdir(parents=True, exist_ok=True)
        settings_path = save_dir / "run_settings.json"
        if settings_path.exists():
            settings_path = save_dir / f"run_settings_resume_{RUN_START_TIME}.json"
    else:
        run_name = f"run_videoseek/{label}_{model_short}_a{args.alpha}_T{args.max_turns}_{RUN_START_TIME}"
        if args.custom_name:
            run_name += f"_{args.custom_name}"
        save_dir = Path(args.output_dir) / run_name
        save_dir.mkdir(parents=True, exist_ok=True)
        settings_path = save_dir / "run_settings.json"

    conversations_file = save_dir / "all_conversations.jsonl"
    tool_calls_file = save_dir / "all_tool_calls.jsonl"
    settings_path.write_text(
        json.dumps({"start_time": RUN_START_TIME, "args": vars(args)}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    ds = load_benchmark(
        args.bench_name,
        data_root=args.video_root or None,
        subtitle_root=args.subtitle_root or None,
        shuffle=False,
    )
    prior_by_idx: Dict[int, Dict[str, Any]] = {}
    if args.resume and args.resume_log_path and conversations_file.exists():
        with conversations_file.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    prior_by_idx[int(rec["index"])] = rec
                except Exception:
                    pass
    completed = {idx for idx, rec in prior_by_idx.items() if not rec.get("error")}

    pending = [
        (idx, item)
        for idx, item in enumerate(ds)
        if idx >= args.data_start
        and (args.data_end <= 0 or idx < args.data_end)
        and idx not in completed
    ]

    write_lock = Lock()
    all_records_by_idx: Dict[int, Dict[str, Any]] = dict(prior_by_idx)

    def _run_item(idx: int, item: Dict[str, Any]) -> Dict[str, Any]:
        video_path = item.get("video_path") or item.get("video_path_abs")
        duration = float(item.get("duration") or item.get("video_duration") or 0.0) or None
        question = item["question"]
        gt = item.get("golden_answer") or item.get("answer")
        if isinstance(gt, list):
            gt = gt[0]
        q_type = item.get("question_type") or args.question_type
        is_mcq = q_type != "open-ended"

        t0 = time.time()
        tool_logs_to_write: List[Dict[str, Any]] = []
        try:
            subtitles = None
            if args.use_subtitle and item.get("subtitle_path"):
                subtitles = _load_subtitles_any(item["subtitle_path"])

            out = agent.run(
                question=question,
                video_path=video_path,
                duration_sec=duration,
                subtitles=subtitles,
                session_id=item.get("id", idx),
                is_mcq=is_mcq,
            )
            elapsed = time.time() - t0
            pred = out["final_answer"]
            if gt is not None:
                if is_mcq:
                    score = ToolDispatcher.compute_score(pred, str(gt))
                else:
                    if pred and pred.lower() == str(gt).strip().lower():
                        score = 1.0
                    else:
                        ok, _, _ = eval_open_ended(
                            {"id": idx, "question": question, "answer": gt, "response": pred},
                            llm_client,
                            model=args.model_name_or_path,
                        )
                        score = 1.0 if ok else 0.0
            else:
                score = 0.0

            rec: Dict[str, Any] = {
                "index": idx,
                "id": item.get("id", idx),
                "question": question,
                "golden_answer": gt,
                "answer": pred,
                "raw_response": out["raw_response"],
                "invalid_format": out["invalid_format"],
                "hit_max_turns": out["hit_max_turns"],
                "tool_errors": out["tool_errors"],
                "score": float(score),
                "route": out["route"],
                "budget": out["budget"],
                "real_gpu_frames": out["real_gpu_frames"],
                "usage": out["usage"],
                "chat_history": out["chat_history"],
                "elapsed_sec": round(elapsed, 2),
            }
            tool_logs_to_write = list(out.get("tool_call_logs") or [])
        except Exception as exc:
            elapsed = time.time() - t0
            err_str = str(exc) or repr(exc)
            print(f"[VideoSeek idx {idx}] ERROR: {err_str}", flush=True)
            rec = {
                "index": idx,
                "id": item.get("id", idx),
                "question": question,
                "golden_answer": gt,
                "answer": "",
                "raw_response": "",
                "invalid_format": True,
                "hit_max_turns": False,
                "tool_errors": 0,
                "score": 0.0,
                "error": err_str,
                "route": "VIDEOSEEK",
                "budget": {
                    "total_frame_budget": args.max_frame_budget,
                    "overview_frames": 0,
                    "cached_overview_frames": 0,
                    "global_scan_frames": 0,
                    "actor_frames": 0,
                    "verify_frames": 0,
                    "fallback_frames": 0,
                    "total_frames_used": 0,
                    "real_gpu_frames": 0,
                    "remaining_budget": args.max_frame_budget,
                    "budget_overflow": False,
                },
                "real_gpu_frames": 0,
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "llm_calls": 0},
                "chat_history": [],
                "elapsed_sec": round(elapsed, 2),
            }

        with write_lock:
            with conversations_file.open("a", encoding="utf-8") as cf:
                cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if tool_logs_to_write:
                with tool_calls_file.open("a", encoding="utf-8") as tf:
                    for row in tool_logs_to_write:
                        tf.write(json.dumps(row, ensure_ascii=False) + "\n")
        return rec

    if args.workers <= 1 or len(pending) <= 1:
        for idx, item in pending:
            rec = _run_item(idx, item)
            all_records_by_idx[int(rec["index"])] = rec
            print(
                f"[VideoSeek idx {idx}] score={rec['score']} frames={rec['real_gpu_frames']} "
                f"ans={rec['answer']} invalid={rec['invalid_format']} ({rec['elapsed_sec']}s)",
                flush=True,
            )
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_run_item, idx, item) for idx, item in pending]
            for fut in as_completed(futs):
                rec = fut.result()
                all_records_by_idx[int(rec["index"])] = rec
                print(
                    f"[VideoSeek idx {rec['index']}] score={rec['score']} frames={rec['real_gpu_frames']} "
                    f"ans={rec['answer']} invalid={rec['invalid_format']} ({rec['elapsed_sec']}s)",
                    flush=True,
                )

    all_records = [all_records_by_idx[k] for k in sorted(all_records_by_idx.keys())]
    n = len(all_records)
    summary = {
        "method": f"VIDEOSEEK_a{args.alpha}",
        "model": args.model_name_or_path,
        "total_items": n,
        "error_items": sum(1 for r in all_records if r.get("error")),
        "invalid_format_rate": (sum(1 for r in all_records if r.get("invalid_format")) / n) if n else 0.0,
        "hit_max_turns_rate": (sum(1 for r in all_records if r.get("hit_max_turns")) / n) if n else 0.0,
        "total_tool_errors": sum(int(r.get("tool_errors", 0)) for r in all_records),
        "accuracy": (sum(r.get("score", 0.0) for r in all_records) / n) if n else 0.0,
        "avg_total_frames": (sum(r["budget"]["total_frames_used"] for r in all_records) / n) if n else 0.0,
        "avg_real_gpu_frames": (sum(r.get("real_gpu_frames", 0) for r in all_records) / n) if n else 0.0,
        "avg_overview_frames": (sum(r["budget"]["overview_frames"] for r in all_records) / n) if n else 0.0,
        "avg_skim_frames": (sum(r["budget"]["global_scan_frames"] for r in all_records) / n) if n else 0.0,
        "avg_focus_frames": (sum(r["budget"]["actor_frames"] for r in all_records) / n) if n else 0.0,
        "budget_overflow_rate": (sum(1 for r in all_records if bool(r["budget"].get("budget_overflow"))) / n) if n else 0.0,
        "avg_prompt_tokens": (sum(int((r.get("usage") or {}).get("prompt_tokens", 0)) for r in all_records) / n) if n else 0.0,
        "avg_completion_tokens": (sum(int((r.get("usage") or {}).get("completion_tokens", 0)) for r in all_records) / n) if n else 0.0,
        "avg_total_tokens": (sum(int((r.get("usage") or {}).get("total_tokens", 0)) for r in all_records) / n) if n else 0.0,
        "avg_llm_calls": (sum(int((r.get("usage") or {}).get("llm_calls", 0)) for r in all_records) / n) if n else 0.0,
        "avg_elapsed_sec": (sum(float(r.get("elapsed_sec", 0.0)) for r in all_records) / n) if n else 0.0,
        "peak_vram_gb": _query_peak_vram_gb(),
    }
    (save_dir / "summary_metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Summary: {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return {"summary": summary, "save_dir": str(save_dir)}


if __name__ == "__main__":
    main()
