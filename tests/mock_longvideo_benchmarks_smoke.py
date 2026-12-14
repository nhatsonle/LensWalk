"""Offline smoke tests for ``eval/run_longvideo_benchmarks.py``."""
from __future__ import annotations

import ast
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.benchmarks import load_benchmark  # noqa: E402
from eval.infer_bench_multi_agent import build_arg_parser as build_ma_arg_parser  # noqa: E402
from eval.run_longvideo_benchmarks import (  # noqa: E402
    LVBENCH_TASK_TYPES,
    build_arg_parser,
    export_longvideobench_jsonl,
    export_lvbench_jsonl,
    generate_generic_report,
    load_longvideobench_val_rows,
    load_lvbench_meta_rows,
    normalize_longvideobench_subtitles,
    select_longvideobench_subset,
    select_lvbench_subset,
)
from eval.run_videomme_benchmark import build_mode_command, compare_runs  # noqa: E402


def _ensure_synthetic_video(dest: Path) -> None:
    fixture = ROOT / "tests" / "fixtures" / "videos" / "mock_multi_agent.mp4"
    if fixture.exists() and fixture.stat().st_size > 0:
        shutil.copyfile(fixture, dest)
        return
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=blue:s=96x64:d=10:r=2",
        "-pix_fmt",
        "yuv420p",
        str(dest),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not dest.exists():
        raise RuntimeError(f"Could not generate synthetic video: {proc.stderr}")


def _build_synthetic_lvb_rows() -> list[dict]:
    cats = ("E3E", "SSS", "SOS", "T2A", "S2E", "T3O")
    rows: list[dict] = []
    # Mix duration_group=600 (should be filtered out) and duration_group=3600 (kept)
    for idx in range(24):
        dg = 3600 if idx < 18 else 600
        vid_num = idx % 4
        vid = f"lvb_vid_{vid_num}"
        cands = ["Opt zero", "Opt one", "Opt two", "Opt three", "Opt four"] if idx % 2 == 0 else ["A0", "B1", "C2", "D3"]
        rows.append(
            {
                "id": f"{vid}_{idx}",
                "video_id": vid,
                "video_path": f"{vid}.mp4",
                "subtitle_path": f"{vid}_en.json",
                "question": f"LongVideoBench synthetic question {idx}?",
                "candidates": cands,
                "correct_choice": len(cands) - 1,  # tests E for 5-choice, D for 4-choice
                "question_category": cats[idx % len(cats)],
                "level": "L2-Relation" if idx % 2 == 0 else "L1-Perception",
                "topic_category": "Knowledge",
                "duration_group": dg,
                "duration": 1850.5,
                "starting_timestamp_for_subtitles": 10.0,
            }
        )
    return rows


def _build_synthetic_lvbench_meta() -> list[dict]:
    meta: list[dict] = []
    for v_idx in range(6):
        key = f"lv_vid_{v_idx:02d}"
        qas = []
        for t_idx, qtype in enumerate(LVBENCH_TASK_TYPES):
            qas.append(
                {
                    "uid": f"{v_idx}_{t_idx}",
                    "question": f"LVBench question {v_idx}-{t_idx}\n(A) Alpha\n(B) Beta\n(C) Gamma\n(D) Delta",
                    "answer": ["A", "B", "C", "D"][(v_idx + t_idx) % 4],
                    "question_type": [qtype],
                    "time_reference": "01:00-02:00",
                }
            )
        meta.append(
            {
                "key": key,
                "type": "documentary" if v_idx % 2 == 0 else "sports",
                "video_info": {"duration_minutes": 45.0, "fps": 24.0},
                "qa": qas,
            }
        )
    return meta


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_dir = Path(tmp_str)
        base_mp4 = tmp_dir / "_base.mp4"
        _ensure_synthetic_video(base_mp4)

        # 1. LongVideoBench long-val filter, subtitle normalization, 5-choice A-E export
        lvb_json = tmp_dir / "lvb_val.json"
        lvb_json.write_text(json.dumps(_build_synthetic_lvb_rows()), encoding="utf-8")
        lvb_long = load_longvideobench_val_rows(tmp_dir, json_path=lvb_json, duration_group=3600)
        assert len(lvb_long) == 18, len(lvb_long)

        lvb_sub = select_longvideobench_subset(lvb_long, max_samples=12, full=False, seed=42, prefer_shared_videos=True)
        assert len(lvb_sub) == 12, len(lvb_sub)

        raw_sub = [{"timestamp": [0.5, 3.0], "text": "Hello LongVideoBench"}]
        norm_sub = normalize_longvideobench_subtitles(raw_sub, offset_sec=10.0)
        assert norm_sub == [{"start_time": 10.5, "end_time": 13.0, "subtitle": "Hello LongVideoBench"}], norm_sub

        lvb_vdir = tmp_dir / "lvb_videos"
        lvb_sdir = tmp_dir / "lvb_subs"
        lvb_vdir.mkdir()
        lvb_sdir.mkdir()
        for r in lvb_sub:
            shutil.copyfile(base_mp4, lvb_vdir / r["video_path"])
            (lvb_sdir / r["subtitle_path"]).write_text(json.dumps(norm_sub), encoding="utf-8")

        lvb_jsonl = tmp_dir / "lvb_lenswalk.jsonl"
        lvb_exp = export_longvideobench_jsonl(
            lvb_sub,
            jsonl_path=lvb_jsonl,
            video_dir=lvb_vdir,
            subtitle_dir=lvb_sdir,
        )
        assert lvb_exp["written"] == 12, lvb_exp
        loaded_lvb = list(load_benchmark(str(lvb_jsonl), data_root=str(lvb_vdir), subtitle_root=str(lvb_sdir), shuffle=False))
        assert len(loaded_lvb) == 12
        assert any(item["golden_answer"] == "E" for item in loaded_lvb), "Expected 5-choice E golden answer"
        assert all("Options:" in item["question"] and "subtitle_path" in item for item in loaded_lvb)
        print("[PASS] 1. LongVideoBench long-val filter, 5-choice A-E export, subtitle normalization & load_benchmark()")

        # 2. LVBench metadata flattening, stratified selection & export
        lv_meta_path = tmp_dir / "video_info.meta.jsonl"
        lv_meta_path.write_text(
            "\n".join(json.dumps(row) for row in _build_synthetic_lvbench_meta()) + "\n",
            encoding="utf-8",
        )
        lv_rows = load_lvbench_meta_rows(tmp_dir, meta_path=lv_meta_path)
        assert len(lv_rows) == 36, len(lv_rows)
        lv_sub = select_lvbench_subset(lv_rows, max_samples=12, full=False, seed=42, prefer_shared_videos=True)
        assert len(lv_sub) == 12, len(lv_sub)
        lv_vdir = tmp_dir / "lv_videos"
        lv_vdir.mkdir()
        for r in lv_sub:
            shutil.copyfile(base_mp4, lv_vdir / r["video_path"])

        lv_jsonl = tmp_dir / "lv_lenswalk.jsonl"
        lv_exp = export_lvbench_jsonl(lv_sub, jsonl_path=lv_jsonl, video_dir=lv_vdir)
        assert lv_exp["written"] == 12, lv_exp
        loaded_lv = list(load_benchmark(str(lv_jsonl), data_root=str(lv_vdir), shuffle=False))
        assert len(loaded_lv) == 12
        assert all(item["duration"] == 2700.0 and item["golden_answer"] in {"A", "B", "C", "D"} for item in loaded_lv)
        print("[PASS] 2. LVBench metadata flattening, 6-task stratified sampling & load_benchmark()")

        # 3. Report & compare_runs for both benchmarks
        for bench_name, subset, jsonl_file in (
            ("longvideobench", lvb_sub, lvb_jsonl),
            ("lvbench", lv_sub, lv_jsonl),
        ):
            ma_dir = tmp_dir / f"{bench_name}_ma"
            bl_dir = tmp_dir / f"{bench_name}_bl"
            ma_dir.mkdir()
            bl_dir.mkdir()
            with (ma_dir / "all_conversations.jsonl").open("w", encoding="utf-8") as mf, (
                bl_dir / "all_conversations.jsonl"
            ).open("w", encoding="utf-8") as bf:
                for idx, row in enumerate(subset):
                    ma_score = 1.0 if idx % 3 != 0 else 0.0
                    bl_score = 1.0 if idx % 2 == 0 else 0.0
                    mf.write(
                        json.dumps(
                            {
                                "index": idx,
                                "id": row["id"],
                                "question": row["question"],
                                "golden_answer": row.get("answer", "A"),
                                "answer": "A",
                                "route": "SINGLE_HYPOTHESIS" if idx % 2 else "DIRECT_ANSWER",
                                "score": ma_score,
                                "budget": {"total_frames_used": 64, "overview_frames": 32, "actor_frames": 32},
                                "elapsed_sec": 5.0,
                            }
                        )
                        + "\n"
                    )
                    bf.write(
                        json.dumps(
                            {
                                "index": idx,
                                "id": row["id"],
                                "question": row["question"],
                                "golden_answer": row.get("answer", "A"),
                                "answer": "A",
                                "score": bl_score,
                                "chat_history": [],
                            }
                        )
                        + "\n"
                    )
            rep_ma = generate_generic_report(ma_dir, benchmark=bench_name, jsonl_path=jsonl_file)
            rep_bl = generate_generic_report(bl_dir, benchmark=bench_name, jsonl_path=jsonl_file)
            comp_md = compare_runs(rep_ma, rep_bl, save_path=ma_dir / f"{bench_name}_comparison.md")
            assert (ma_dir / f"{bench_name}_detailed_report.json").exists()
            assert (ma_dir / f"{bench_name}_comparison.md").exists() and "## Accuracy by Task Type (%)" in comp_md
        print("[PASS] 3. Detailed breakdown & Multi-Agent vs Baseline comparison verified for both benchmarks")

    # 4. Validate CLI commands against infer_bench_multi_agent & ScriptArgs AST
    bl_tree = ast.parse((ROOT / "eval" / "infer_bench_summ_vcs.py").read_text(encoding="utf-8"))
    script_args_cls = next(
        node for node in bl_tree.body if isinstance(node, ast.ClassDef) and node.name == "ScriptArgs"
    )
    valid_bl_flags = {
        stmt.target.id
        for stmt in script_args_cls.body
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name)
    }

    for bench_name, sub_flag in (("longvideobench", "True"), ("lvbench", "False")):
        run_args = build_arg_parser().parse_args(
            [
                "run",
                "--benchmark",
                bench_name,
                "--mode",
                "both",
                "--model_name_or_path",
                "Qwen/Qwen3-VL-8B-Instruct",
                "--mllm_backend",
                "Qwen/Qwen3-VL-8B-Instruct",
                "--llm_backend",
                "openai",
                "--use_subtitle",
                sub_flag,
                "--tool_call_strict_schema",
                "False",
                "--workers",
                "1",
                "--max_actor_workers",
                "1",
                "--verbose",
            ]
        )
        ma_cmd = build_mode_command(run_args, "multi_agent")
        ma_parsed = build_ma_arg_parser().parse_args(ma_cmd[3:])
        assert ma_parsed.use_subtitle == (sub_flag == "True"), ma_parsed

        bl_cmd = build_mode_command(run_args, "baseline")
        unknown_bl = [tok[2:] for tok in bl_cmd[3:] if tok.startswith("--") and tok[2:] not in valid_bl_flags]
        assert not unknown_bl, f"Unknown baseline flags: {unknown_bl}"
    print("[PASS] 4. Generated CLI commands validated against multi_agent & baseline parsers")

    # 5. CLI --help for root & subcommands
    for args in (["--help"], ["prepare", "--help"], ["run", "--help"], ["report", "--help"], ["all", "--help"]):
        proc = subprocess.run(
            [sys.executable, str(ROOT / "eval" / "run_longvideo_benchmarks.py"), *args],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"CLI help failed for {args}: {proc.stderr}"
    print("[PASS] 5. CLI --help verified for root and prepare/run/report/all subcommands")


if __name__ == "__main__":
    main()
