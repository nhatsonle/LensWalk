"""Single-pass Uniform Sampling baseline runner for controlled VLM comparison.

Supports Qwen3-VL-8B-Instruct, Qwen2.5-VL-7B-Instruct, or any OpenAI-compatible
vLLM/API endpoint using the exact same dataset loader, BM25 subtitle retrieval,
and scoring pipeline as Multi-Agent LensWalk.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from benchmarks.benchmarks import load_benchmark
from eval.infer_bench_multi_agent import (
    _load_subtitles_any,
    _query_peak_vram_gb,
    _safe_path_label,
    _str2bool,
)
from utils.eval_utils import eval_open_ended
from utils.tool_patch import ToolDispatcher, _extract_answer
from vcs.llm_client import build_llm_client
from vcs.multi_agent.orchestrator import _detect_mcq_options, _format_subtitles_for_planner
from vcs.multi_agent.state import call_chat_with_retry, extract_token_usage
from vcs.utils import probe_video_metadata, sample_uniform_frames_rgb

RUN_START_TIME = time.strftime("%Y%m%d_%H%M%S")


def _encode_rgb_max_edge_to_data_url(frame_rgb: np.ndarray, max_edge_length: int) -> str:
    """Resize an RGB frame preserving aspect ratio (longest edge <= max_edge_length) and JPEG-encode."""
    img = Image.fromarray(frame_rgb)
    w, h = img.size
    if max_edge_length > 0 and max(w, h) > max_edge_length:
        if h >= w:
            new_h = max_edge_length
            new_w = max(1, int(round(w * (max_edge_length / h))))
        else:
            new_w = max_edge_length
            new_h = max(1, int(round(h * (max_edge_length / w))))
        img = img.resize((new_w, new_h), Image.BICUBIC)
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


def _sample_uniform_encoded_frames(
    video_path: str,
    num_frames: int,
    max_edge_length: int,
) -> Tuple[List[str], List[float], float]:
    """Decode ``num_frames`` uniformly spaced RGB frames and return ``(data_urls, timestamps, duration)``."""
    # Read with short_side large enough to avoid premature downscaling, then cap longest edge cleanly.
    video_fps, total_frames, duration = probe_video_metadata(video_path)
    if total_frames <= 0:
        raise ValueError(f"Video has no frames: {video_path}")
    target_n = max(1, min(int(num_frames), total_frames))
    try:
        from decord import VideoReader, cpu as decord_cpu  # type: ignore

        vr = VideoReader(video_path, ctx=decord_cpu(0))
        real_total = len(vr)
        indices = np.linspace(0, real_total - 1, min(target_n, real_total)).astype(int).tolist()
        timestamps = [round(idx / video_fps, 1) for idx in indices]
        batch = vr.get_batch(indices).asnumpy()
        urls = [_encode_rgb_max_edge_to_data_url(fr, max_edge_length) for fr in batch]
        return urls, timestamps, float(duration)
    except Exception:
        # Fallback via vcs.utils.sample_uniform_frames_rgb (supports cv2 when decord is absent).
        frames_rgb, _, timestamps, dur = sample_uniform_frames_rgb(
            video_path=video_path,
            num_frames=target_n,
            short_side=max_edge_length,
        )
        urls = [_encode_rgb_max_edge_to_data_url(fr, max_edge_length) for fr in frames_rgb]
        return urls, timestamps, float(dur)


class _FrameDecodeCache:
    """Small thread-safe LRU cache avoiding redundant CPU video decode across same-video QA.

    NOTE: This caches ONLY decoded base64 images on CPU/RAM. Every question still sends
    all ``num_frames`` images to the VLM GPU, so ``real_gpu_frames == total_frames_used``.
    """

    def __init__(self, max_entries: int = 2) -> None:
        self.max_entries = max(1, int(max_entries))
        self._store: OrderedDict[Tuple[str, int, int], Tuple[List[str], List[float], float]] = OrderedDict()
        self._lock = Lock()

    def get_or_decode(
        self,
        video_path: str,
        num_frames: int,
        max_edge_length: int,
    ) -> Tuple[List[str], List[float], float]:
        key = (os.path.abspath(video_path), int(num_frames), int(max_edge_length))
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
                return self._store[key]
        result = _sample_uniform_encoded_frames(video_path, num_frames, max_edge_length)
        with self._lock:
            self._store[key] = result
            self._store.move_to_end(key)
            while len(self._store) > self.max_entries:
                self._store.popitem(last=False)
        return result


def build_uniform_messages(
    *,
    question: str,
    data_urls: List[str],
    timestamps: List[float],
    duration_sec: float,
    subtitles: Any = None,
    max_subtitle_chars: int = 6000,
    is_mcq: bool = True,
) -> List[Dict[str, Any]]:
    """Build single-pass multimodal messages for Uniform Sampling inference."""
    header_parts = [
        f"You are analyzing a video of duration {duration_sec:.1f}s.",
        f"Below are {len(data_urls)} frames uniformly sampled in chronological order with timestamps.",
    ]
    if subtitles:
        sub_txt = _format_subtitles_for_planner(subtitles, question=question, max_chars=max_subtitle_chars)
        if sub_txt and sub_txt != "No subtitles provided.":
            header_parts.append(f"\nSubtitles:\n{sub_txt}")

    content: List[Dict[str, Any]] = [{"type": "text", "text": "\n".join(header_parts)}]
    for ts, url in zip(timestamps, data_urls):
        content.append({"type": "text", "text": f"[{ts:.1f}s]"})
        content.append({"type": "image_url", "image_url": {"url": url}})

    if is_mcq:
        opts = _detect_mcq_options(question)
        opts_str = ", ".join(opts) if opts else "A, B, C, D"
        instruction = (
            f"\n\nQuestion:\n{question}\n\n"
            f"Answer with ONLY ONE single option letter from [{opts_str}]. "
            "Do NOT include explanations, punctuation, or phrases like 'None of the above'."
        )
    else:
        instruction = f"\n\nQuestion:\n{question}\n\nProvide a concise, direct answer."

    content.append({"type": "text", "text": instruction})
    return [
        {"role": "system", "content": "You are a precise video understanding assistant."},
        {"role": "user", "content": content},
    ]


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Single-pass Uniform Sampling VLM baseline.")
    p.add_argument("--bench_name", required=True, help="JSON/JSONL benchmark path.")
    p.add_argument("--video_root", default="")
    p.add_argument("--subtitle_root", default="")
    p.add_argument("--use_subtitle", type=_str2bool, default=False)
    p.add_argument("--question_type", default="multiple-choice", choices=["multiple-choice", "open-ended"])

    p.add_argument("--model_name_or_path", default="Qwen/Qwen3-VL-8B-Instruct")
    p.add_argument("--llm_backend", default="auto", choices=["auto", "litellm", "openai"])

    p.add_argument("--num_frames", type=int, default=64)
    p.add_argument("--max_edge_length", type=int, default=320)
    p.add_argument("--max_subtitle_chars", type=int, default=6000)

    p.add_argument("--data_start", type=int, default=0)
    p.add_argument("--data_end", type=int, default=-1)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--output_dir", default="results")
    p.add_argument("--custom_name", default="")
    p.add_argument("--resume", type=_str2bool, default=False)
    p.add_argument("--resume_log_path", default="")
    p.add_argument("--verbose", action="store_true")
    return p


def _parse_mcq_prediction(raw_text: str, question: str) -> Tuple[str, bool]:
    """Return ``(predicted_answer, invalid_format)`` for an MCQ response."""
    opts = _detect_mcq_options(question)
    allowed = set(opts) if opts else {"A", "B", "C", "D", "E"}
    cleaned = (raw_text or "").strip()
    if not cleaned:
        return "", True
    m_single = re.fullmatch(r"\(?([A-E])\)?\.?", cleaned, flags=re.IGNORECASE)
    if m_single and m_single.group(1).upper() in allowed:
        return m_single.group(1).upper(), False
    extracted = _extract_answer(cleaned)
    if extracted and extracted.upper() in allowed:
        return extracted.upper(), False
    return cleaned, True


def main(argv: Optional[List[str]] = None) -> Dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    if args.llm_backend != "auto":
        os.environ["LENSWALK_LLM_BACKEND"] = args.llm_backend

    llm_client = build_llm_client(for_tool=False, backend=args.llm_backend)
    frame_cache = _FrameDecodeCache(max_entries=2)

    label = _safe_path_label(args.bench_name)
    model_short = args.model_name_or_path.split("/")[-1]
    if args.resume and args.resume_log_path:
        save_dir = Path(args.resume_log_path)
        save_dir.mkdir(parents=True, exist_ok=True)
        settings_path = save_dir / "run_settings.json"
        if settings_path.exists():
            settings_path = save_dir / f"run_settings_resume_{RUN_START_TIME}.json"
    else:
        run_name = f"run_uniform/{label}_{model_short}_F{args.num_frames}_{RUN_START_TIME}"
        if args.custom_name:
            run_name += f"_{args.custom_name}"
        save_dir = Path(args.output_dir) / run_name
        save_dir.mkdir(parents=True, exist_ok=True)
        settings_path = save_dir / "run_settings.json"

    conversations_file = save_dir / "all_conversations.jsonl"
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
    route_label = f"UNIFORM_{args.num_frames}F"

    def _run_item(idx: int, item: Dict[str, Any]) -> Dict[str, Any]:
        video_path = item.get("video_path") or item.get("video_path_abs")
        question = item["question"]
        gt = item.get("golden_answer") or item.get("answer")
        if isinstance(gt, list):
            gt = gt[0]
        q_type = item.get("question_type") or args.question_type
        is_mcq = q_type != "open-ended"

        t0 = time.time()
        try:
            subtitles = None
            if args.use_subtitle and item.get("subtitle_path"):
                subtitles = _load_subtitles_any(item["subtitle_path"])

            data_urls, timestamps, probed_dur = frame_cache.get_or_decode(
                video_path, args.num_frames, args.max_edge_length
            )
            dur = float(item.get("duration") or item.get("video_duration") or probed_dur or 0.0)
            actual_frames = len(data_urls)

            messages = build_uniform_messages(
                question=question,
                data_urls=data_urls,
                timestamps=timestamps,
                duration_sec=dur,
                subtitles=subtitles,
                max_subtitle_chars=args.max_subtitle_chars,
                is_mcq=is_mcq,
            )
            resp = call_chat_with_retry(
                llm_client,
                model=args.model_name_or_path,
                messages=messages,
                temperature=0.0,
                max_tokens=64,
            )
            raw_reply = (getattr(resp.choices[0].message, "content", "") or "").strip()
            usage = extract_token_usage(resp)
            usage["llm_calls"] = 1

            if is_mcq:
                pred, invalid_fmt = _parse_mcq_prediction(raw_reply, question)
                score = ToolDispatcher.compute_score(pred, str(gt)) if gt is not None else 0.0
            else:
                pred, invalid_fmt = raw_reply, (not bool(raw_reply))
                if gt is not None:
                    if pred.lower() == str(gt).strip().lower():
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

            elapsed = time.time() - t0
            rec: Dict[str, Any] = {
                "index": idx,
                "id": item.get("id", idx),
                "question": question,
                "golden_answer": gt,
                "answer": pred,
                "raw_response": raw_reply,
                "invalid_format": bool(invalid_fmt),
                "score": float(score),
                "route": route_label,
                "budget": {
                    "total_frame_budget": args.num_frames,
                    "overview_frames": 0,
                    "cached_overview_frames": 0,
                    "global_scan_frames": 0,
                    "actor_frames": 0,
                    "verify_frames": 0,
                    "fallback_frames": 0,
                    "total_frames_used": actual_frames,
                    "real_gpu_frames": actual_frames,
                    "remaining_budget": max(0, args.num_frames - actual_frames),
                    "budget_overflow": False,
                },
                "real_gpu_frames": actual_frames,
                "usage": usage,
                "elapsed_sec": round(elapsed, 2),
            }
        except Exception as exc:
            elapsed = time.time() - t0
            err_str = str(exc) or repr(exc)
            print(f"[Uniform idx {idx}] ERROR: {err_str}", flush=True)
            rec = {
                "index": idx,
                "id": item.get("id", idx),
                "question": question,
                "golden_answer": gt,
                "answer": "",
                "raw_response": "",
                "invalid_format": True,
                "score": 0.0,
                "error": err_str,
                "route": route_label,
                "budget": {
                    "total_frame_budget": args.num_frames,
                    "overview_frames": 0,
                    "cached_overview_frames": 0,
                    "global_scan_frames": 0,
                    "actor_frames": 0,
                    "verify_frames": 0,
                    "fallback_frames": 0,
                    "total_frames_used": 0,
                    "real_gpu_frames": 0,
                    "remaining_budget": args.num_frames,
                    "budget_overflow": False,
                },
                "real_gpu_frames": 0,
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "llm_calls": 0},
                "elapsed_sec": round(elapsed, 2),
            }

        with write_lock:
            with conversations_file.open("a", encoding="utf-8") as cf:
                cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    if args.workers <= 1 or len(pending) <= 1:
        for idx, item in pending:
            rec = _run_item(idx, item)
            all_records_by_idx[int(rec["index"])] = rec
            if args.verbose:
                print(
                    f"[Uniform idx {idx}] score={rec['score']} frames={rec['real_gpu_frames']} "
                    f"ans={rec['answer']} invalid={rec['invalid_format']} ({rec['elapsed_sec']}s)",
                    flush=True,
                )
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_run_item, idx, item) for idx, item in pending]
            for fut in as_completed(futs):
                rec = fut.result()
                all_records_by_idx[int(rec["index"])] = rec
                if args.verbose:
                    print(
                        f"[Uniform idx {rec['index']}] score={rec['score']} frames={rec['real_gpu_frames']} "
                        f"ans={rec['answer']} invalid={rec['invalid_format']} ({rec['elapsed_sec']}s)",
                        flush=True,
                    )

    all_records = [all_records_by_idx[k] for k in sorted(all_records_by_idx.keys())]
    n = len(all_records)
    summary = {
        "method": route_label,
        "model": args.model_name_or_path,
        "total_items": n,
        "error_items": sum(1 for r in all_records if r.get("error")),
        "invalid_format_rate": (sum(1 for r in all_records if r.get("invalid_format")) / n) if n else 0.0,
        "accuracy": (sum(r.get("score", 0.0) for r in all_records) / n) if n else 0.0,
        "avg_total_frames": (sum(r["budget"]["total_frames_used"] for r in all_records) / n) if n else 0.0,
        "avg_real_gpu_frames": (sum(r.get("real_gpu_frames", 0) for r in all_records) / n) if n else 0.0,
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
