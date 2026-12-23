"""Offline smoke tests for Phase 0 controlled baselines (Uniform & VideoSeek)."""
from __future__ import annotations

import json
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

import eval.infer_uniform_baseline as uniform_mod  # noqa: E402
import eval.infer_videoseek_baseline as vs_mod  # noqa: E402
from eval.infer_bench_multi_agent import build_arg_parser as build_ma_parser  # noqa: E402
from eval.run_longvideo_benchmarks import generate_generic_report  # noqa: E402
from eval.run_videomme_benchmark import (  # noqa: E402
    build_arg_parser as build_vmme_parser,
    build_mode_command,
    generate_report,
)
from vcs.llm_client import _CompatMessage, _CompatToolCall  # noqa: E402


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


def _ensure_fixture_video(dest: Path) -> None:
    src = ROOT / "tests" / "fixtures" / "videos" / "mock_multi_agent.mp4"
    _ensure_synthetic_video(src)
    assert src.exists(), f"Missing fixture video: {src}"
    shutil.copyfile(src, dest)


class _UniformFakeCompletions:
    def create(self, **kwargs):
        return SimpleNamespace(
            choices=[SimpleNamespace(message=_CompatMessage(content="B"))],
            usage=SimpleNamespace(prompt_tokens=1500, completion_tokens=2, total_tokens=1502),
        )


class _VideoSeekFakeCompletions:
    def __init__(self) -> None:
        self.turns_by_q: dict[str, int] = {}

    def create(self, **kwargs):
        messages = kwargs.get("messages") or []
        tools = kwargs.get("tools")
        joined = "\n".join(str(m.get("content", "")) for m in messages)

        # Tool visual observer calls (no tools arg)
        if not tools:
            if "Turn or budget limit reached" in joined:
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=_CompatMessage(content="C"))],
                    usage=SimpleNamespace(prompt_tokens=100, completion_tokens=2, total_tokens=102),
                )
            if "2x4 grid images" in joined:
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=_CompatMessage(
                                content=json.dumps({"frames": [{"timestamp": "0.0s", "description": "Blue scene."}]})
                            )
                        )
                    ],
                    usage=SimpleNamespace(prompt_tokens=300, completion_tokens=20, total_tokens=320),
                )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=_CompatMessage(content="Observed transition to green."))],
                usage=SimpleNamespace(prompt_tokens=200, completion_tokens=15, total_tokens=215),
            )

        # Distinguish Q1 (overview->skim->focus->finish) vs Q2 (always skim -> hits max_turns fallback)
        key = "Q2" if "Q2_MAXTURN" in joined else "Q1"
        t = self.turns_by_q.get(key, 0) + 1
        self.turns_by_q[key] = t

        if key == "Q2":
            tc = _CompatToolCall(
                f"vs_q2_{t}",
                "skim",
                json.dumps({"interval": {"start_sec": 0.0, "end_sec": 3.0}, "query": "Check early part."}),
            )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=_CompatMessage(tool_calls=[tc]))],
                usage=SimpleNamespace(prompt_tokens=150, completion_tokens=20, total_tokens=170),
            )

        if t == 1:
            tc = _CompatToolCall("vs_1", "overview", json.dumps({}))
        elif t == 2:
            tc = _CompatToolCall(
                "vs_2",
                "skim",
                json.dumps({"interval": {"start_sec": 5.0, "end_sec": 20.0}, "query": "Where does green start?"}),
            )
        elif t == 3:
            tc = _CompatToolCall(
                "vs_3",
                "focus",
                json.dumps({"interval": {"start_sec": 0.0, "end_sec": 25.0}, "query": "Verify exact color."}),
            )
        else:
            tc = _CompatToolCall("vs_4", "finish", json.dumps({"answer": "B"}))
        return SimpleNamespace(
            choices=[SimpleNamespace(message=_CompatMessage(tool_calls=[tc]))],
            usage=SimpleNamespace(prompt_tokens=180, completion_tokens=25, total_tokens=205),
        )


def main() -> None:
    os.chdir(ROOT)
    with tempfile.TemporaryDirectory() as tmp_str:
        tmp = Path(tmp_str)
        vdir = tmp / "videos"
        sdir = tmp / "subtitles"
        odir = tmp / "results"
        vdir.mkdir()
        sdir.mkdir()
        odir.mkdir()

        _ensure_fixture_video(vdir / "v1.mp4")
        (sdir / "v1.json").write_text(
            json.dumps([{"start_time": 0.0, "end_time": 5.0, "subtitle": "Welcome to the color test."}]),
            encoding="utf-8",
        )
        jsonl_path = tmp / "phase0_mock.jsonl"
        rows = [
            {
                "id": "q1",
                "video_id": "v1",
                "video_path": "v1.mp4",
                "duration": 30.0,
                "duration_group": "long",
                "task_type": "Action Recognition",
                "subtitle_path": "v1.json",
                "question": "Q1: What happens?",
                "options": ["A. Red", "B. Blue to green", "C. Black", "D. White"],
                "answer": "B",
                "question_type": "multiple-choice",
            },
            {
                "id": "q2",
                "video_id": "v1",
                "video_path": "v1.mp4",
                "duration": 30.0,
                "duration_group": "long",
                "task_type": "Action Recognition",
                "subtitle_path": "v1.json",
                "question": "Q2_MAXTURN: Which color dominates?",
                "options": ["A. Red", "B. Yellow", "C. Blue", "D. White"],
                "answer": "C",
                "question_type": "multiple-choice",
            },
        ]
        jsonl_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

        # 1. Test Uniform Sampling Baseline (8 frames)
        uniform_mod.build_llm_client = lambda **kw: SimpleNamespace(
            chat=SimpleNamespace(completions=_UniformFakeCompletions())
        )
        u_res = uniform_mod.main(
            [
                "--bench_name", str(jsonl_path),
                "--video_root", str(vdir),
                "--subtitle_root", str(sdir),
                "--use_subtitle", "True",
                "--model_name_or_path", "Qwen/Qwen2.5-VL-7B-Instruct",
                "--num_frames", "8",
                "--max_edge_length", "128",
                "--output_dir", str(odir),
                "--custom_name", "smoke",
            ]
        )
        u_dir = Path(u_res["save_dir"])
        assert (u_dir / "summary_metrics.json").exists()
        u_sum = u_res["summary"]
        assert u_sum["total_items"] == 2
        assert u_sum["accuracy"] == 0.5, u_sum
        assert u_sum["avg_real_gpu_frames"] == 8.0, u_sum
        assert u_sum["invalid_format_rate"] == 0.0, u_sum
        assert u_sum["avg_total_tokens"] == 1502.0, u_sum
        u_rep = generate_report(u_dir, jsonl_path=jsonl_path, save_files=False)
        assert u_rep["overall"]["total_items"] == 2 and "UNIFORM_8F" in u_rep["by_route"]
        print("[PASS] 1. Uniform Sampling baseline (scoring, subtitle, telemetry, report compat)")

        # 2. Test VideoSeek ReAct Baseline (alpha=2, max_turns=4)
        fake_vs_client = SimpleNamespace(chat=SimpleNamespace(completions=_VideoSeekFakeCompletions()))
        import vcs.function.base_observer as base_observer

        class _VSFakeOpenAI:
            def __init__(self, *args, **kwargs):
                self.chat = fake_vs_client.chat

        base_observer.OpenAI = _VSFakeOpenAI
        os.environ["OPENAI_API_KEY"] = "mock-key"
        os.environ["OPENAI_API_BASE"] = "http://mock.local/v1"
        vs_mod.build_llm_client = lambda **kw: fake_vs_client

        # Verify alpha=2 arg enforcement directly (skim >=8s, focus <=8s)
        skim_args = vs_mod._enforce_videoseek_args("skim", {"interval": {"start_sec": 10, "end_sec": 12}}, alpha=2, duration_sec=30.0)
        assert skim_args["interval"]["end_sec"] - skim_args["interval"]["start_sec"] == 8.0, skim_args
        assert skim_args["max_total_frames"] == 8 and skim_args["detail_level"] == "low"
        focus_args = vs_mod._enforce_videoseek_args("focus", {"interval": {"start_sec": 0, "end_sec": 25}}, alpha=2, duration_sec=30.0)
        assert focus_args["interval"]["end_sec"] - focus_args["interval"]["start_sec"] == 8.0, focus_args
        assert focus_args["fps"] == 1.0 and focus_args["detail_level"] == "high"

        vs_res = vs_mod.main(
            [
                "--bench_name", str(jsonl_path),
                "--video_root", str(vdir),
                "--subtitle_root", str(sdir),
                "--use_subtitle", "True",
                "--model_name_or_path", "Qwen/Qwen3-VL-8B-Instruct",
                "--alpha", "2",
                "--max_turns", "4",
                "--output_dir", str(odir),
                "--custom_name", "smoke",
            ]
        )
        vs_dir = Path(vs_res["save_dir"])
        assert (vs_dir / "summary_metrics.json").exists() and (vs_dir / "all_tool_calls.jsonl").exists()
        vs_sum = vs_res["summary"]
        assert vs_sum["total_items"] == 2
        assert vs_sum["accuracy"] == 1.0, vs_sum
        assert vs_sum["hit_max_turns_rate"] == 0.5, vs_sum
        assert vs_sum["invalid_format_rate"] == 0.0, vs_sum
        assert vs_sum["avg_real_gpu_frames"] > 0, vs_sum
        vs_rep = generate_generic_report(vs_dir, benchmark="longvideobench", jsonl_path=jsonl_path, save_files=False)
        assert vs_rep["overall"]["total_items"] == 2 and "VIDEOSEEK" in vs_rep["by_route"]
        print("[PASS] 2. VideoSeek ReAct baseline (overview->skim->focus->finish, alpha=2 caps, max-turn fallback)")

        # 3. Validate build_mode_command for uniform, videoseek, and multi_agent ablation flags
        for mode in ("multi_agent", "uniform", "videoseek"):
            args = build_vmme_parser().parse_args(
                [
                    "run",
                    "--mode", mode,
                    "--model_name_or_path", "Qwen/Qwen3-VL-8B-Instruct",
                    "--llm_backend", "openai",
                    "--enable_routing", "False",
                    "--enable_overview_cache", "False",
                    "--uniform_frames", "64",
                    "--videoseek_alpha", "2",
                ]
            )
            cmd = build_mode_command(args, mode)
            if mode == "multi_agent":
                p = build_ma_parser().parse_args(cmd[3:])
                assert p.enable_routing is False and p.enable_overview_cache is False
            elif mode == "uniform":
                p = uniform_mod.build_arg_parser().parse_args(cmd[3:])
                assert p.num_frames == 64
            elif mode == "videoseek":
                p = vs_mod.build_arg_parser().parse_args(cmd[3:])
                assert p.alpha == 2
        print("[PASS] 3. build_mode_command validated for multi_agent (ablation flags), uniform & videoseek")


if __name__ == "__main__":
    main()
