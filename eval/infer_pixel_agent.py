"""Benchmark runner for Pixel-Grounded Uncertainty-Guided Bounded Agent."""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Optional

from benchmarks.benchmarks import load_benchmark
from eval.infer_bench_multi_agent import (
    _load_subtitles_any,
    _query_peak_vram_gb,
    _safe_path_label,
    _str2bool,
)
from utils.eval_utils import eval_open_ended
from utils.tool_patch import ToolDispatcher
from vcs.llm_client import build_llm_client
from vcs.pixel_agent import PixelGroundedAgent

RUN_START_TIME = time.strftime("%Y%m%d_%H%M%S")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run Pixel-Grounded Uncertainty-Guided Agent.")
    p.add_argument("--bench_name", required=True, help="JSON/JSONL benchmark path.")
    p.add_argument("--video_root", default="")
    p.add_argument("--subtitle_root", default="")
    p.add_argument("--use_subtitle", type=_str2bool, default=False)
    p.add_argument("--question_type", default="multiple-choice", choices=["multiple-choice", "open-ended"])

    p.add_argument("--model_name_or_path", default="Qwen/Qwen3-VL-8B-Instruct")
    p.add_argument("--llm_backend", default="auto", choices=["auto", "litellm", "openai"])

    p.add_argument("--total_frame_budget", type=int, default=96)
    p.add_argument("--coarse_frames", type=int, default=48)
    p.add_argument("--coarse_max_edge", type=int, default=320)
    p.add_argument("--mid_res_edge", type=int, default=512)
    p.add_argument("--high_res_edge", type=int, default=720)
    p.add_argument("--max_agent_turns", type=int, default=3)
    p.add_argument("--margin_threshold", type=float, default=0.75)
    p.add_argument("--context_anchors", type=int, default=4)
    p.add_argument("--hw_max_images", type=int, default=64)
    p.add_argument("--max_subtitle_chars", type=int, default=6000)

    # Ablation switches (all True by default)
    p.add_argument("--enable_logprob_gate", type=_str2bool, default=True)
    p.add_argument("--enable_contrastive_prompt", type=_str2bool, default=True)
    p.add_argument("--enable_high_res", type=_str2bool, default=True)
    p.add_argument("--enable_spatial_crop", type=_str2bool, default=True)
    p.add_argument("--enable_confidence_fusion", type=_str2bool, default=True)
    p.add_argument("--enable_cross_question_memory", type=_str2bool, default=True)
    p.add_argument("--enable_hybrid_context", type=_str2bool, default=True)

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
    if args.llm_backend != "auto":
        os.environ["LENSWALK_LLM_BACKEND"] = args.llm_backend

    llm_client = build_llm_client(for_tool=False, backend=args.llm_backend)
    agent = PixelGroundedAgent(
        llm_client=llm_client,
        model_name=args.model_name_or_path,
        total_frame_budget=args.total_frame_budget,
        coarse_frames=args.coarse_frames,
        coarse_max_edge=args.coarse_max_edge,
        mid_res_edge=args.mid_res_edge,
        high_res_edge=args.high_res_edge,
        max_agent_turns=args.max_agent_turns,
        margin_threshold=args.margin_threshold,
        context_anchors=args.context_anchors,
        hw_max_images=args.hw_max_images,
        max_subtitle_chars=args.max_subtitle_chars,
        enable_logprob_gate=args.enable_logprob_gate,
        enable_contrastive_prompt=args.enable_contrastive_prompt,
        enable_high_res=args.enable_high_res,
        enable_spatial_crop=args.enable_spatial_crop,
        enable_confidence_fusion=args.enable_confidence_fusion,
        enable_cross_question_memory=args.enable_cross_question_memory,
        enable_hybrid_context=args.enable_hybrid_context,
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
        tau_lbl = f"{args.margin_threshold:.2f}".replace(".", "p")
        run_name = (
            f"run_pixel_agent/{label}_{model_short}_B{args.total_frame_budget}"
            f"_t{tau_lbl}_{RUN_START_TIME}"
        )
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
                "score": float(score),
                "route": out["route"],
                "early_exit": out["early_exit"],
                "rolled_back": out["rolled_back"],
                "turn0_answer": out["turn0_answer"],
                "turn0_margin": out["turn0_margin"],
                "turn0_has_logprobs": out["turn0_has_logprobs"],
                "turn0_probs": out["turn0_probs"],
                "final_margin": out["final_margin"],
                "final_probs": out["final_probs"],
                "actions_taken": out["actions_taken"],
                "budget": out["budget"],
                "real_gpu_frames": out["real_gpu_frames"],
                "usage": out["usage"],
                "ledger": out["ledger"],
                "elapsed_sec": round(elapsed, 2),
            }
            tool_logs_to_write = list(out.get("tool_call_logs") or [])
        except Exception as exc:
            elapsed = time.time() - t0
            err_str = str(exc) or repr(exc)
            print(f"[PixelAgent idx {idx}] ERROR: {err_str}", flush=True)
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
                "route": "PIXEL_EARLY_EXIT",
                "early_exit": False,
                "rolled_back": False,
                "turn0_answer": "",
                "turn0_margin": 0.0,
                "turn0_has_logprobs": False,
                "turn0_probs": {},
                "final_margin": 0.0,
                "final_probs": {},
                "actions_taken": [],
                "budget": {
                    "total_frame_budget": args.total_frame_budget,
                    "overview_frames": 0,
                    "cached_overview_frames": 0,
                    "global_scan_frames": 0,
                    "actor_frames": 0,
                    "verify_frames": 0,
                    "fallback_frames": 0,
                    "total_frames_used": 0,
                    "real_gpu_frames": 0,
                    "remaining_budget": args.total_frame_budget,
                    "budget_overflow": False,
                },
                "real_gpu_frames": 0,
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "llm_calls": 0},
                "ledger": "",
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
                f"[PixelAgent idx {idx}] score={rec['score']} route={rec['route']} "
                f"frames={rec['real_gpu_frames']} t0_m={rec['turn0_margin']:.2f} "
                f"ans={rec['answer']} ({rec['elapsed_sec']}s)",
                flush=True,
            )
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_run_item, idx, item) for idx, item in pending]
            for fut in as_completed(futs):
                rec = fut.result()
                all_records_by_idx[int(rec["index"])] = rec
                print(
                    f"[PixelAgent idx {rec['index']}] score={rec['score']} route={rec['route']} "
                    f"frames={rec['real_gpu_frames']} t0_m={rec['turn0_margin']:.2f} "
                    f"ans={rec['answer']} ({rec['elapsed_sec']}s)",
                    flush=True,
                )

    all_records = [all_records_by_idx[k] for k in sorted(all_records_by_idx.keys())]
    n = len(all_records)
    action_counts = Counter(
        act for r in all_records for act in (r.get("actions_taken") or [])
    )
    summary = {
        "method": "PIXEL_AGENT",
        "model": args.model_name_or_path,
        "total_items": n,
        "error_items": sum(1 for r in all_records if r.get("error")),
        "invalid_format_rate": (sum(1 for r in all_records if r.get("invalid_format")) / n) if n else 0.0,
        "accuracy": (sum(r.get("score", 0.0) for r in all_records) / n) if n else 0.0,
        "turn0_accuracy": (
            sum(
                1.0
                for r in all_records
                if r.get("golden_answer") is not None
                and str(r.get("turn0_answer", "")).strip().upper() == str(r.get("golden_answer", "")).strip().upper()
            )
            / n
        )
        if n
        else 0.0,
        "early_exit_rate": (sum(1 for r in all_records if r.get("early_exit")) / n) if n else 0.0,
        "rollback_rate": (sum(1 for r in all_records if r.get("rolled_back")) / n) if n else 0.0,
        "avg_turn0_margin": (sum(float(r.get("turn0_margin", 0.0)) for r in all_records) / n) if n else 0.0,
        "avg_final_margin": (sum(float(r.get("final_margin", 0.0)) for r in all_records) / n) if n else 0.0,
        "action_counts": dict(action_counts),
        "avg_total_frames": (sum(r["budget"]["total_frames_used"] for r in all_records) / n) if n else 0.0,
        "avg_real_gpu_frames": (sum(r.get("real_gpu_frames", 0) for r in all_records) / n) if n else 0.0,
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
