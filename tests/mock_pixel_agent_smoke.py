"""Offline smoke tests for the Pixel-Grounded Uncertainty-Guided Agent."""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import eval.infer_pixel_agent as pa_cli  # noqa: E402
from eval.run_longvideo_benchmarks import generate_generic_report  # noqa: E402
from eval.run_videomme_benchmark import (  # noqa: E402
    build_arg_parser as build_vmme_parser,
    build_mode_command,
)
from vcs.llm_client import _CompatMessage  # noqa: E402
from vcs.pixel_agent import (  # noqa: E402
    AdaptiveFPSSolver,
    AnchorSet,
    InEpisodeLedger,
    LedgerEntry,
    PixelGroundedAgent,
)
from vcs.pixel_agent.uncertainty import UncertaintyResult, fuse_mcq_predictions  # noqa: E402


def _ensure_synthetic_video(path: Path) -> None:
    """Create the synthetic 30s fixture video locally if missing (self-contained, no tests.* import)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        return
    try:
        import cv2
        import numpy as np

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(path), fourcc, 2.0, (96, 64))
        for i in range(60):  # 30 seconds at 2 fps
            frame = np.zeros((64, 96, 3), dtype=np.uint8)
            frame[:, :] = (255, 0, 0) if i < 30 else (0, 255, 0)
            writer.write(frame)
        writer.release()
        if path.exists() and path.stat().st_size > 0:
            return
    except Exception:
        pass
    cmd = [
        "ffmpeg", "-y", "-f", "lavfi",
        "-i", "color=c=blue:s=96x64:d=30:r=2",
        "-pix_fmt", "yuv420p", str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not path.exists():
        raise RuntimeError(f"Could not generate synthetic test video: {proc.stderr}")


def _make_lp_resp(content: str, probs_map: dict[str, float] | None = None, pt: int = 800, ct: int = 2):
    """Build an OpenAI-like response with logprobs matching ``probs_map``."""
    lp_obj = None
    if probs_map:
        tops = [
            SimpleNamespace(token=tok, logprob=math.log(max(p, 1e-9)))
            for tok, p in sorted(probs_map.items(), key=lambda kv: kv[1], reverse=True)
        ]
        lp_obj = SimpleNamespace(content=[SimpleNamespace(token=content, logprob=tops[0].logprob, top_logprobs=tops)])
    return SimpleNamespace(
        choices=[SimpleNamespace(message=_CompatMessage(content=content), logprobs=lp_obj)],
        usage=SimpleNamespace(prompt_tokens=pt, completion_tokens=ct, total_tokens=pt + ct),
    )


def _make_open_lp_resp(tokens_with_tops: list[tuple[str, list[tuple[str, float]]]]):
    text = "".join(tok for tok, _ in tokens_with_tops)
    content_lps = []
    for tok, tops in tokens_with_tops:
        t_objs = [SimpleNamespace(token=t, logprob=math.log(max(p, 1e-9))) for t, p in tops]
        content_lps.append(SimpleNamespace(token=tok, logprob=t_objs[0].logprob, top_logprobs=t_objs))
    return SimpleNamespace(
        choices=[SimpleNamespace(message=_CompatMessage(content=text), logprobs=SimpleNamespace(content=content_lps))],
        usage=SimpleNamespace(prompt_tokens=600, completion_tokens=10, total_tokens=610),
    )


class _ScenarioFakeCompletions:
    def __init__(self, scenario: str) -> None:
        self.scenario = scenario
        self.calls = 0
        self.seen_prompts: list[str] = []

    def create(self, **kwargs):
        self.calls += 1
        msgs = kwargs.get("messages") or []
        last_content = msgs[-1].get("content", "")
        if isinstance(last_content, list):
            txt = "\n".join(p.get("text", "") for p in last_content if isinstance(p, dict) and p.get("type") == "text")
        else:
            txt = str(last_content)
        self.seen_prompts.append(txt)

        is_action_turn = "Choose the single best NEXT action" in txt
        if is_action_turn:
            if self.scenario == "zoom_flip":
                return _make_lp_resp('{"action":"zoom","frames":[3],"reason":"verify green sign"}', None, 200, 18)
            if self.scenario == "rollback":
                return _make_lp_resp('{"action":"zoom","frames":[2],"reason":"double check"}', None, 200, 15)
            if self.scenario == "compare_crop":
                if "Turn 1/" in txt:
                    return _make_lp_resp('{"action":"compare","frames":[1,4],"reason":"compare start end"}', None, 200, 16)
                return _make_lp_resp('{"action":"crop","frame":2,"region":"top_right","reason":"read corner text"}', None, 200, 16)
            if self.scenario == "open_ended":
                return _make_lp_resp('{"action":"zoom","frames":[3],"reason":"inspect label"}', None, 200, 15)
            if self.scenario == "mem_q1":
                return _make_lp_resp('{"action":"zoom","frames":[4],"reason":"emerald compass vault"}', None, 200, 18)
            return _make_lp_resp('{"action":"finish","reason":"done"}', None, 100, 10)

        # Eval turns
        if self.scenario == "early_exit":
            return _make_lp_resp("B", {"B": 0.90, "A": 0.05, "C": 0.03, "D": 0.02})
        if self.scenario == "zoom_flip":
            if "[Zoomed Inspection Frames" in txt:
                return _make_lp_resp("B", {"B": 0.88, "A": 0.08, "C": 0.02, "D": 0.02})
            return _make_lp_resp("A", {"A": 0.40, "B": 0.35, "C": 0.15, "D": 0.10})
        if self.scenario == "rollback":
            if "[Zoomed Inspection Frames" in txt:
                # Zoom missed -> very weak/uncertain C vs B
                return _make_lp_resp("C", {"C": 0.30, "B": 0.28, "A": 0.22, "D": 0.20})
            return _make_lp_resp("B", {"B": 0.48, "A": 0.22, "C": 0.18, "D": 0.12})
        if self.scenario == "compare_crop":
            if "spatially zoomed on region `top_right`" in txt:
                return _make_lp_resp("D", {"D": 0.91, "C": 0.05, "B": 0.02, "A": 0.02})
            if "[Zoomed Inspection Frames" in txt:
                return _make_lp_resp("C", {"C": 0.40, "D": 0.34, "A": 0.15, "B": 0.11})
            return _make_lp_resp("A", {"A": 0.35, "D": 0.32, "B": 0.20, "C": 0.13})
        if self.scenario == "open_ended":
            if "[Zoomed Inspection Frames" in txt:
                return _make_open_lp_resp([
                    ("green", [("green", 0.92), ("blue", 0.05)]),
                    (" ", [(" ", 0.99)]),
                    ("square", [("square", 0.89), ("box", 0.08)]),
                ])
            return _make_open_lp_resp([
                ("blue", [("blue", 0.46), ("green", 0.41)]),
                (" ", [(" ", 0.99)]),
                ("box", [("box", 0.45), ("square", 0.38)]),
            ])
        if self.scenario == "mem_q1":
            if "[Zoomed Inspection Frames" in txt:
                return _make_lp_resp("C", {"C": 0.85, "A": 0.08, "B": 0.04, "D": 0.03})
            return _make_lp_resp("A", {"A": 0.36, "C": 0.33, "B": 0.20, "D": 0.11})
        if self.scenario == "mem_q2":
            return _make_lp_resp("C", {"C": 0.88, "A": 0.06, "B": 0.04, "D": 0.02})
        return _make_lp_resp("A", {"A": 0.90, "B": 0.05, "C": 0.03, "D": 0.02})


def main() -> None:
    os.chdir(ROOT)
    video_path = str(ROOT / "tests" / "fixtures" / "videos" / "mock_multi_agent.mp4")
    _ensure_synthetic_video(Path(video_path))
    assert Path(video_path).exists(), f"Missing fixture video: {video_path}"

    # Case 1: MCQ Early Exit
    c1 = _ScenarioFakeCompletions("early_exit")
    a1 = PixelGroundedAgent(
        llm_client=SimpleNamespace(chat=SimpleNamespace(completions=c1)),
        model_name="mock-vlm",
        total_frame_budget=32,
        coarse_frames=8,
        coarse_max_edge=128,
        margin_threshold=0.45,
    )
    o1 = a1.run(question="Color?\nOptions: A. Red, B. Blue, C. Green, D. Yellow", video_path=video_path, session_id="c1")
    assert o1["early_exit"] is True and o1["route"] == "PIXEL_EARLY_EXIT", o1
    assert o1["final_answer"] == "B" and o1["usage"]["llm_calls"] == 1 and o1["real_gpu_frames"] == 8, o1
    print("[PASS] Case 1 (MCQ Logprob Early Exit: 1 call, 8 frames)")

    # Case 2: MCQ Zoom Flip (wrong Turn 0 A -> HD B)
    c2 = _ScenarioFakeCompletions("zoom_flip")
    a2 = PixelGroundedAgent(
        llm_client=SimpleNamespace(chat=SimpleNamespace(completions=c2)),
        model_name="mock-vlm",
        total_frame_budget=40,
        coarse_frames=8,
        coarse_max_edge=128,
        mid_res_edge=256,
        high_res_edge=320,
        max_agent_turns=2,
        margin_threshold=0.45,
        context_anchors=2,
    )
    o2 = a2.run(question="Sign color?\nOptions: A. Red, B. Green, C. Black, D. White", video_path=video_path, session_id="c2")
    assert o2["route"] == "PIXEL_ZOOM" and o2["turn0_answer"] == "A" and o2["final_answer"] == "B", o2
    assert o2["rolled_back"] is False and o2["real_gpu_frames"] > 8 and o2["budget"]["budget_overflow"] is False, o2
    print("[PASS] Case 2 (MCQ Zoom flips Turn-0 A -> HD B via Confidence-Gated Fusion)")

    # Case 3: MCQ Rollback Protection
    c3 = _ScenarioFakeCompletions("rollback")
    a3 = PixelGroundedAgent(
        llm_client=SimpleNamespace(chat=SimpleNamespace(completions=c3)),
        model_name="mock-vlm",
        total_frame_budget=32,
        coarse_frames=8,
        coarse_max_edge=128,
        mid_res_edge=256,
        high_res_edge=320,
        max_agent_turns=1,
        margin_threshold=0.45,
        context_anchors=2,
    )
    o3 = a3.run(question="Object?\nOptions: A. Cup, B. Hat, C. Lamp, D. Book", video_path=video_path, session_id="c3")
    assert o3["turn0_answer"] == "B" and o3["final_answer"] == "B" and o3["rolled_back"] is True, o3
    print("[PASS] Case 3 (Confidence-Gated Rollback protects Turn-0 B when HD zoom is ambiguous)")

    # Case 4: Multi-step compare -> crop + Anti-Revisit resolution escalation
    c4 = _ScenarioFakeCompletions("compare_crop")
    a4 = PixelGroundedAgent(
        llm_client=SimpleNamespace(chat=SimpleNamespace(completions=c4)),
        model_name="mock-vlm",
        total_frame_budget=48,
        coarse_frames=8,
        coarse_max_edge=128,
        mid_res_edge=256,
        high_res_edge=320,
        max_agent_turns=2,
        margin_threshold=0.45,
        context_anchors=2,
    )
    o4 = a4.run(question="Corner text?\nOptions: A. One, B. Two, C. Three, D. Four", video_path=video_path, session_id="c4")
    assert o4["actions_taken"] == ["compare", "crop"] and o4["route"] == "PIXEL_MULTI_STEP", o4
    assert o4["final_answer"] == "D" and o4["tool_call_logs"][1]["crop_region"] == "top_right", o4

    # Direct Anti-Revisit unit check (wide span already seen at 512px -> narrows & escalates to 720px)
    ledger = InEpisodeLedger()
    ledger.add(LedgerEntry(turn=1, action="zoom", intervals=[(0.0, 30.0)], resolution=512, frames_used=12))
    dummy_anchors = AnchorSet(data_urls=[""] * 8, timestamps=[0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0, 105.0], duration_sec=105.0, video_fps=2.0, delta0=15.0, resolution=320)
    plan_ar = AdaptiveFPSSolver.resolve_action({"action": "zoom", "frames": [2]}, dummy_anchors, 30, 1, ledger)
    assert plan_ar.anti_revisit_applied is True and plan_ar.max_edge == 720, plan_ar
    print("[PASS] Case 4 (Multi-step compare -> crop & Anti-Revisit 512->720 escalation)")

    # Case 5: Open-Ended QA sequence token margin + zoom refinement
    c5 = _ScenarioFakeCompletions("open_ended")
    a5 = PixelGroundedAgent(
        llm_client=SimpleNamespace(chat=SimpleNamespace(completions=c5)),
        model_name="mock-vlm",
        total_frame_budget=32,
        coarse_frames=8,
        coarse_max_edge=128,
        mid_res_edge=256,
        high_res_edge=320,
        max_agent_turns=1,
        margin_threshold=0.45,
        context_anchors=2,
    )
    o5 = a5.run(question="What shape and color is shown?", video_path=video_path, session_id="c5", is_mcq=False)
    assert o5["turn0_answer"] == "blue box" and o5["final_answer"] == "green square", o5
    assert o5["final_margin"] > o5["turn0_margin"], o5
    print("[PASS] Case 5 (Open-Ended QA sequence margin triggers zoom & refines answer)")

    # Case 6: Cross-Question Video Memory reused on Q2
    c6 = _ScenarioFakeCompletions("mem_q1")
    a6 = PixelGroundedAgent(
        llm_client=SimpleNamespace(chat=SimpleNamespace(completions=c6)),
        model_name="mock-vlm",
        total_frame_budget=32,
        coarse_frames=8,
        coarse_max_edge=128,
        mid_res_edge=256,
        high_res_edge=320,
        max_agent_turns=1,
        margin_threshold=0.45,
        context_anchors=2,
        enable_cross_question_memory=True,
    )
    a6.run(question="Where is the vault?\nOptions: A. North, B. South, C. Waterfall, D. Cave", video_path=video_path, session_id="q1")
    c6_q2 = _ScenarioFakeCompletions("mem_q2")
    a6.llm_client = SimpleNamespace(chat=SimpleNamespace(completions=c6_q2))
    a6.run(question="What about the emerald compass vault?\nOptions: A. Closed, B. Missing, C. Inspected, D. Burned", video_path=video_path, session_id="q2")
    assert "[Video Memory]" in c6_q2.seen_prompts[0] and "emerald compass vault" in c6_q2.seen_prompts[0], c6_q2.seen_prompts[0][:400]
    print("[PASS] Case 6 (Cross-Question Video Memory injects Q1 zoomed fact into Q2 via BM25)")

    # Case 7: CLI runner + report compatibility + build_mode_command
    with tempfile.TemporaryDirectory() as tmp_str:
        tmp = Path(tmp_str)
        vdir = tmp / "videos"
        odir = tmp / "results"
        vdir.mkdir()
        odir.mkdir()
        shutil.copyfile(video_path, vdir / "v1.mp4")
        jsonl = tmp / "pa_mock.jsonl"
        jsonl.write_text(
            json.dumps({
                "id": "p1",
                "video_id": "v1",
                "video_path": "v1.mp4",
                "duration": 30.0,
                "duration_group": "long",
                "task_type": "T2O",
                "sub_group": "L1-Perception",
                "question": "Color?",
                "options": ["A. Red", "B. Blue", "C. Green", "D. Yellow"],
                "answer": "B",
                "question_type": "multiple-choice",
            }) + "\n",
            encoding="utf-8",
        )
        pa_cli.build_llm_client = lambda **kw: SimpleNamespace(
            chat=SimpleNamespace(completions=_ScenarioFakeCompletions("early_exit"))
        )
        res = pa_cli.main([
            "--bench_name", str(jsonl),
            "--video_root", str(vdir),
            "--model_name_or_path", "Qwen/Qwen3-VL-8B-Instruct",
            "--total_frame_budget", "32",
            "--coarse_frames", "8",
            "--coarse_max_edge", "128",
            "--output_dir", str(odir),
            "--custom_name", "smoke",
        ])
        sdir = Path(res["save_dir"])
        assert (sdir / "summary_metrics.json").exists() and res["summary"]["accuracy"] == 1.0
        rep = generate_generic_report(sdir, benchmark="longvideobench", jsonl_path=jsonl, save_files=False)
        assert "PIXEL_EARLY_EXIT" in rep["by_route"]

    vmme_args = build_vmme_parser().parse_args([
        "run", "--mode", "pixel_agent",
        "--model_name_or_path", "Qwen/Qwen3-VL-8B-Instruct",
        "--pixel_total_budget", "96",
        "--pixel_coarse_frames", "48",
        "--pixel_margin_threshold", "0.5",
        "--enable_spatial_crop", "False",
    ])
    cmd = build_mode_command(vmme_args, "pixel_agent")
    parsed = pa_cli.build_arg_parser().parse_args(cmd[3:])
    assert parsed.total_frame_budget == 96 and parsed.coarse_frames == 48 and parsed.max_agent_turns == 3 and parsed.enable_spatial_crop is False
    default_pa = pa_cli.build_arg_parser().parse_args(["--bench_name", "x.jsonl"])
    assert default_pa.margin_threshold == 0.75 and default_pa.max_agent_turns == 3, default_pa
    print("[PASS] Case 7 (CLI runner, summary_metrics, report compat & build_mode_command)")

    # Case 8: v1.1 patches (timestamp recovery, global G-jump, calibrated fusion, Turn-2 global timeline)
    coarse_48 = AnchorSet(
        data_urls=[""] * 48,
        timestamps=[round(i * (980.0 / 47.0), 1) for i in range(48)],
        duration_sec=980.0,
        video_fps=2.0,
        delta0=980.0 / 47.0,
        resolution=320,
    )
    local_24 = AnchorSet(
        data_urls=[""] * 24,
        timestamps=[round(589.5 + i * (31.5 / 23.0), 1) for i in range(24)],
        duration_sec=980.0,
        video_fps=2.0,
        delta0=31.5 / 23.0,
        resolution=512,
    )
    empty_ledger = InEpisodeLedger()
    # 8a: Timestamp recovery ([594, 595, 596] inside 980s video, NOT clamped to end of local 24-frame window)
    plan_ts = AdaptiveFPSSolver.resolve_action(
        {"action": "zoom", "frames": [594, 595, 596]},
        local_24,
        30,
        2,
        empty_ledger,
        coarse_anchors=coarse_48,
    )
    ts_s, ts_e, _ = plan_ts.intervals_with_fps[0]
    assert plan_ts.timestamp_recovered is True and ts_s <= 594.0 and ts_e >= 596.0 and ts_e < 605.0, plan_ts

    # 8b: Global escape hatch ("G03" jumps to coarse_48.timestamps[2])
    plan_gj = AdaptiveFPSSolver.resolve_action(
        {"action": "zoom", "frames": ["G03"]},
        local_24,
        30,
        2,
        empty_ledger,
        coarse_anchors=coarse_48,
    )
    gj_s, gj_e, _ = plan_gj.intervals_with_fps[0]
    target_g3 = coarse_48.timestamps[2]
    assert plan_gj.global_jump_applied is True and gj_s <= target_g3 <= gj_e, plan_gj

    # 8c: v1.2 Peak-Confidence Turn Selection & safety rollback
    # Pattern 1 (idx=49): T0=C(0.56), T1=C(0.57), T2=C(0.60), T3=B(0.77) -> selects T3=B
    t0_49 = UncertaintyResult(answer="C", raw_text="C", margin=0.56, has_logprobs=True, probs={"B": 0.15, "C": 0.71, "A": 0.14}, top2=("C", "B"))
    t1_49 = UncertaintyResult(answer="C", raw_text="C", margin=0.57, has_logprobs=True, probs={"B": 0.14, "C": 0.71, "A": 0.15}, top2=("C", "A"))
    t2_49 = UncertaintyResult(answer="C", raw_text="C", margin=0.60, has_logprobs=True, probs={"B": 0.12, "C": 0.72, "A": 0.16}, top2=("C", "A"))
    t3_49 = UncertaintyResult(answer="B", raw_text="B", margin=0.77, has_logprobs=True, probs={"B": 0.87, "C": 0.10, "A": 0.03}, top2=("B", "C"))
    ans_49, m_49, _, rb_49 = fuse_mcq_predictions(t0_49, t3_49, enable_fusion=True, hd_turns=[t1_49, t2_49, t3_49])
    assert ans_49 == "B" and m_49 == 0.77 and rb_49 is False, (ans_49, m_49, rb_49)

    # Pattern 2 (idx=32): T0=E(0.09), T1=B(0.44), T2=E(0.43) -> Peak-Confidence keeps T1=B; ablation(False) takes last_hd T2=E
    t0_32 = UncertaintyResult(answer="E", raw_text="E", margin=0.09, has_logprobs=True, probs={"B": 0.35, "E": 0.44, "A": 0.21}, top2=("E", "B"))
    t1_32 = UncertaintyResult(answer="B", raw_text="B", margin=0.44, has_logprobs=True, probs={"B": 0.67, "E": 0.23, "A": 0.10}, top2=("B", "E"))
    t2_32 = UncertaintyResult(answer="E", raw_text="E", margin=0.43, has_logprobs=True, probs={"E": 0.66, "B": 0.23, "A": 0.11}, top2=("E", "B"))
    ans_32, _, _, rb_32 = fuse_mcq_predictions(t0_32, t1_32, enable_fusion=True, hd_turns=[t1_32, t2_32])
    ans_32_last, _, _, rb_32_last = fuse_mcq_predictions(t0_32, t1_32, enable_fusion=False, hd_turns=[t1_32, t2_32])
    assert ans_32 == "B" and rb_32 is False, (ans_32, rb_32)
    assert ans_32_last == "E" and rb_32_last is False, (ans_32_last, rb_32_last)

    # Pattern 3: Weak-HD rollback (0.20 < 0.75 * 0.40) -> rolls back cleanly to T0=B
    t0_rb = UncertaintyResult(answer="B", raw_text="B", margin=0.40, has_logprobs=True, probs={"B": 0.60, "C": 0.20, "A": 0.20}, top2=("B", "C"))
    t1_rb = UncertaintyResult(answer="C", raw_text="C", margin=0.20, has_logprobs=True, probs={"C": 0.45, "B": 0.25, "A": 0.30}, top2=("C", "A"))
    ans_rb, m_rb, _, rb_rb = fuse_mcq_predictions(t0_rb, t1_rb, enable_fusion=True, hd_turns=[t1_rb])
    assert ans_rb == "B" and m_rb == 0.40 and rb_rb is True, (ans_rb, m_rb, rb_rb)

    # 8d: End-to-end Turn-2 action prompt includes Global Video Timeline & G01=
    c8 = _ScenarioFakeCompletions("compare_crop")
    a8 = PixelGroundedAgent(
        llm_client=SimpleNamespace(chat=SimpleNamespace(completions=c8)),
        model_name="mock-vlm",
        total_frame_budget=48,
        coarse_frames=8,
        coarse_max_edge=128,
        mid_res_edge=256,
        high_res_edge=320,
        max_agent_turns=3,
        margin_threshold=0.75,
        context_anchors=2,
    )
    o8 = a8.run(question="Corner text?\nOptions: A. One, B. Two, C. Three, D. Four", video_path=video_path, session_id="c8")
    t2_prompts = [p for p in c8.seen_prompts if "[Turn 2/" in p]
    assert t2_prompts and "Global Video Timeline" in t2_prompts[0] and "G01=" in t2_prompts[0], c8.seen_prompts
    assert "timestamp_recovered" in o8["tool_call_logs"][0] and "global_jump" in o8["tool_call_logs"][0]
    print("[PASS] Case 8 (v1.1: timestamp recovery, G-jump, calibrated fusion rollback/rescue, Turn-2 global timeline)")

    # Case 9: Hybrid-Resolution Global-Preserving Context (interleaved Gxx + Fxx [HD] & dual subtitles)
    import re as _re

    sample_subs = [
        {"start": 0.0, "end": 4.0, "line": "Intro talks about the golden key hidden early in the room."},
        {"start": 8.0, "end": 16.0, "line": "Zoomed clip mentions the green sign on the cabinet."},
        {"start": 24.0, "end": 29.0, "line": "Ending confirms the blue vault door is locked."},
    ]

    # 9a: enable_hybrid_context=True fills unused slots up to hw_max_images with chronological Gxx + Fxx [HD]
    c9_on = _ScenarioFakeCompletions("zoom_flip")
    a9_on = PixelGroundedAgent(
        llm_client=SimpleNamespace(chat=SimpleNamespace(completions=c9_on)),
        model_name="mock-vlm",
        total_frame_budget=40,
        coarse_frames=16,
        coarse_max_edge=128,
        mid_res_edge=256,
        high_res_edge=320,
        max_agent_turns=1,
        margin_threshold=0.75,
        context_anchors=2,
        hw_max_images=24,
        enable_hybrid_context=True,
    )
    o9_on = a9_on.run(
        question="What color sign is on the cabinet and what about the golden key?\nOptions: A. Red, B. Green, C. Black, D. White",
        video_path=video_path,
        subtitles=sample_subs,
        session_id="c9_on",
    )
    hd_prompt_on = [p for p in c9_on.seen_prompts if "Hybrid-Resolution Chronological Timeline" in p]
    assert hd_prompt_on, f"Expected hybrid timeline header, got: {c9_on.seen_prompts}"
    p9 = hd_prompt_on[0]
    labels_on = _re.findall(r"(G\d{2}|F\d{2})\s+\[(\d+\.\d+)s(?:\s+HD)?\]", p9)
    ts_on = [float(t) for _, t in labels_on]
    g_cnt = sum(1 for lbl, _ in labels_on if lbl.startswith("G"))
    f_cnt = sum(1 for lbl, _ in labels_on if lbl.startswith("F"))
    assert g_cnt > 2, f"Expected >2 global context anchors reused under hybrid mode, got {g_cnt}"
    assert f_cnt > 0 and (g_cnt + f_cnt) <= 24, f"Exceeded hw_max_images=24: g={g_cnt}, f={f_cnt}"
    assert ts_on == sorted(ts_on), f"Hybrid timeline timestamps not non-decreasing: {ts_on}"
    assert "[Zoomed Clip Subtitles]" in p9 and "[Global Relevant Subtitles (BM25)]" in p9, p9
    assert o9_on["tool_call_logs"][0]["total_prompt_images"] == (g_cnt + f_cnt) <= 24, o9_on["tool_call_logs"][0]
    assert o9_on["tool_call_logs"][0]["context_frames_reused"] == g_cnt, o9_on["tool_call_logs"][0]

    # 9b: enable_hybrid_context=False keeps legacy two-block format & <= context_anchors cap
    c9_off = _ScenarioFakeCompletions("zoom_flip")
    a9_off = PixelGroundedAgent(
        llm_client=SimpleNamespace(chat=SimpleNamespace(completions=c9_off)),
        model_name="mock-vlm",
        total_frame_budget=40,
        coarse_frames=16,
        coarse_max_edge=128,
        mid_res_edge=256,
        high_res_edge=320,
        max_agent_turns=1,
        margin_threshold=0.75,
        context_anchors=2,
        hw_max_images=24,
        enable_hybrid_context=False,
    )
    o9_off = a9_off.run(
        question="What color sign is on the cabinet?\nOptions: A. Red, B. Green, C. Black, D. White",
        video_path=video_path,
        subtitles=sample_subs,
        session_id="c9_off",
    )
    hd_prompt_off = [p for p in c9_off.seen_prompts if "[Global Context Anchors (low-res reference)]" in p]
    assert hd_prompt_off, f"Expected legacy Global Context Anchors header, got: {c9_off.seen_prompts}"
    ctx_cnt_off = len(_re.findall(r"CTX\s+\[\d+\.\d+s\]", hd_prompt_off[0]))
    assert ctx_cnt_off <= 2, f"Legacy mode exceeded context_anchors=2: got {ctx_cnt_off}"
    assert "Hybrid-Resolution Chronological Timeline" not in hd_prompt_off[0]
    assert o9_off["tool_call_logs"][0]["context_frames_reused"] == ctx_cnt_off
    print(f"[PASS] Case 9 (Hybrid-Resolution Context: on={g_cnt}G+{f_cnt}HD interleaved + dual subs; off={ctx_cnt_off}CTX legacy)")


if __name__ == "__main__":
    main()
