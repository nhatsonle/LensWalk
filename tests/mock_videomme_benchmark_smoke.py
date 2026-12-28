"""Offline smoke tests for ``eval/run_videomme_benchmark.py``."""
from __future__ import annotations

import ast
import io
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.benchmarks import load_benchmark  # noqa: E402
from eval.infer_bench_multi_agent import build_arg_parser as build_ma_arg_parser  # noqa: E402
from eval.run_videomme_benchmark import (  # noqa: E402
    ALL_TASK_TYPES,
    RemoteRangeFile,
    build_arg_parser as build_videomme_arg_parser,
    build_mode_command,
    compare_runs,
    export_lenswalk_jsonl,
    generate_report,
    partition_jsonl_by_video_batches,
    select_stratified_subset,
)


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


def _build_synthetic_rows() -> list[dict]:
    """Build 72 synthetic Video-MME rows (12 task types x 3 durations x 2 videos) with video sharing."""
    rows: list[dict] = []
    # Pool of 6 shared videoIDs per duration group (short/medium/long).
    # Each task_type picks from two videos in each duration so shared-video sampling can compact downloads.
    q_counter = 1
    for dur in ("short", "medium", "long"):
        for t_idx, task_type in enumerate(ALL_TASK_TYPES):
            for v_offset in range(2):
                vid_num = (t_idx + v_offset) % 6
                vid_yt = f"vid_{dur}_{vid_num}"
                rows.append(
                    {
                        "video_id": f"{dur}_{vid_num:03d}",
                        "duration": dur,
                        "domain": "Knowledge",
                        "sub_category": "Science",
                        "url": f"https://www.youtube.com/watch?v={vid_yt}",
                        "videoID": vid_yt,
                        "question_id": f"q_{q_counter:03d}",
                        "task_type": task_type,
                        "question": f"Synthetic question {q_counter} for {task_type} ({dur})?",
                        "options": ["A. Alpha", "B. Beta", "C. Gamma", "D. Delta"],
                        "answer": ["A", "B", "C", "D"][q_counter % 4],
                    }
                )
                q_counter += 1
    return rows


def main() -> None:
    rows = _build_synthetic_rows()

    # 1. Stratified sampling across medium + long with shared-video minimization
    subset = select_stratified_subset(
        rows,
        durations=("medium", "long"),
        per_task=2,
        seed=42,
        prefer_shared_videos=True,
    )
    assert len(subset) == 24, f"Expected 24 rows, got {len(subset)}"
    task_counts: dict[str, int] = {}
    dur_counts: dict[str, int] = {}
    for r in subset:
        assert r["duration"] in {"medium", "long"}, r
        task_counts[r["task_type"]] = task_counts.get(r["task_type"], 0) + 1
        dur_counts[r["duration"]] = dur_counts.get(r["duration"], 0) + 1
    assert all(task_counts.get(t) == 2 for t in ALL_TASK_TYPES), task_counts
    assert dur_counts["medium"] == 12 and dur_counts["long"] == 12, dur_counts

    subset_no_share = select_stratified_subset(
        rows,
        durations=("medium", "long"),
        per_task=2,
        seed=42,
        prefer_shared_videos=False,
    )
    vids_shared = {r["videoID"] for r in subset}
    vids_noshare = {r["videoID"] for r in subset_no_share}
    assert len(vids_shared) <= len(vids_noshare), (len(vids_shared), len(vids_noshare))
    print(
        f"[PASS] 1. Stratified subset balanced (24 questions, 12 tasks x 2) | "
        f"unique videos shared={len(vids_shared)} <= unshared={len(vids_noshare)}"
    )

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_dir = Path(tmp_str)
        video_dir = tmp_dir / "videos"
        subtitle_dir = tmp_dir / "subtitles"
        video_dir.mkdir(parents=True, exist_ok=True)
        subtitle_dir.mkdir(parents=True, exist_ok=True)

        # Create real mp4 files for all videos in subset (plus dummy .srt for first video)
        first_vid = subset[0]["videoID"]
        base_mp4 = tmp_dir / "_base.mp4"
        _ensure_synthetic_video(base_mp4)
        for vid in vids_shared:
            shutil.copyfile(base_mp4, video_dir / f"{vid}.mp4")
        (subtitle_dir / f"{first_vid}.srt").write_text(
            "1\n00:00:00,000 --> 00:00:02,000\nHello Video-MME\n",
            encoding="utf-8",
        )

        # 2. Export JSONL and verify compatibility with LensWalk's load_benchmark()
        jsonl_path = tmp_dir / "videomme_lenswalk.jsonl"
        exp_info = export_lenswalk_jsonl(
            subset,
            jsonl_path=jsonl_path,
            video_dir=video_dir,
            subtitle_dir=subtitle_dir,
            include_missing_videos=False,
        )
        assert exp_info["written"] == 24 and exp_info["skipped_missing"] == 0, exp_info

        loaded = list(
            load_benchmark(
                str(jsonl_path),
                data_root=str(video_dir),
                subtitle_root=str(subtitle_dir),
                shuffle=False,
            )
        )
        assert len(loaded) == 24, len(loaded)
        for item in loaded:
            assert item["duration_group"] in {"medium", "long"}, item
            assert isinstance(item["duration"], float) and item["duration"] > 0, item
            assert "Options:" in item["question"], item["question"]
            assert item["golden_answer"] in {"A", "B", "C", "D"}, item
            assert Path(item["video_path"]).exists(), item["video_path"]
        assert any("subtitle_path" in item for item in loaded)
        print("[PASS] 2. Exported JSONL loaded cleanly via load_benchmark() with float duration & duration_group")

        # 3. Verify report generation & Multi-Agent vs Baseline comparison
        ma_dir = tmp_dir / "ma_run"
        bl_dir = tmp_dir / "bl_run"
        ma_dir.mkdir()
        bl_dir.mkdir()

        routes_cycle = ["DIRECT_ANSWER", "GLOBAL_SCAN", "SINGLE_HYPOTHESIS", "MULTI_HYPOTHESIS"]
        with (ma_dir / "all_conversations.jsonl").open("w", encoding="utf-8") as mf, (
            bl_dir / "all_conversations.jsonl"
        ).open("w", encoding="utf-8") as bf:
            for idx, row in enumerate(subset):
                rt = routes_cycle[idx % 4]
                ma_score = 1.0 if idx % 4 != 3 else 0.0  # 18/24 = 75.00%
                bl_score = 1.0 if idx % 2 == 0 else 0.0  # 12/24 = 50.00%
                mf.write(
                    json.dumps(
                        {
                            "index": idx,
                            "id": row["question_id"],
                            "question": row["question"],
                            "golden_answer": row["answer"],
                            "answer": row["answer"] if ma_score else "X",
                            "route": rt,
                            "score": ma_score,
                            "budget": {
                                "overview_frames": 16,
                                "global_scan_frames": 24 if rt == "GLOBAL_SCAN" else 0,
                                "actor_frames": 32 if "HYPOTHESIS" in rt else 0,
                                "verify_frames": 16 if rt == "MULTI_HYPOTHESIS" else 0,
                                "fallback_frames": 0,
                                "total_frames_used": 16
                                + (24 if rt == "GLOBAL_SCAN" else 0)
                                + (32 if "HYPOTHESIS" in rt else 0)
                                + (16 if rt == "MULTI_HYPOTHESIS" else 0),
                            },
                            "has_stitched_verified": rt == "MULTI_HYPOTHESIS",
                            "replan_count": 0,
                            "elapsed_sec": 2.0,
                        }
                    )
                    + "\n"
                )
                # Baseline record matches infer_bench_summ_vcs.py (no id, no budget, no route)
                bf.write(
                    json.dumps(
                        {
                            "index": idx,
                            "question": row["question"],
                            "golden_answer": row["answer"],
                            "answer": row["answer"] if bl_score else "X",
                            "score": bl_score,
                            "chat_history": [],
                            "subject_registry": {},
                        }
                    )
                    + "\n"
                )

        rep_ma = generate_report(ma_dir, jsonl_path=jsonl_path)
        rep_bl = generate_report(bl_dir, jsonl_path=jsonl_path)
        assert rep_ma["overall"]["accuracy"] == 75.0, rep_ma["overall"]
        assert rep_bl["overall"]["accuracy"] == 50.0, rep_bl["overall"]
        assert set(rep_ma["by_route"].keys()) == set(routes_cycle), rep_ma["by_route"]
        assert set(rep_ma["by_task_type"].keys()) == set(ALL_TASK_TYPES), rep_ma["by_task_type"]
        assert (ma_dir / "videomme_detailed_report.json").exists()
        assert (ma_dir / "videomme_detailed_report.md").exists()

        comp_path = ma_dir / "videomme_comparison.md"
        comp_md = compare_runs(rep_ma, rep_bl, save_path=comp_path)
        assert comp_path.exists() and "+25.00" in comp_md, comp_md
        print("[PASS] 3. Detailed per-duration / per-task / per-route report & baseline comparison verified")

    # 4. Verify CLI --help for main and all subcommands
    for args in (
        ["--help"],
        ["prepare", "--help"],
        ["run", "--help"],
        ["report", "--help"],
        ["all", "--help"],
    ):
        proc = subprocess.run(
            [sys.executable, str(ROOT / "eval" / "run_videomme_benchmark.py"), *args],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"CLI help failed for {args}: {proc.stderr}"
    print("[PASS] 4. CLI --help verified for root and prepare/run/report/all subcommands")

    # 5. Verify RemoteRangeFile works inside io.BufferedReader + zipfile.ZipFile (readinto regression)
    zip_buf = io.BytesIO()
    sample_payload = b"synthetic-mp4-stream-payload" * 128
    with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("data/sample_vid.mp4", sample_payload)
    raw_zip = zip_buf.getvalue()

    class _InMemoryRangeFile(RemoteRangeFile):
        def __init__(self, payload: bytes) -> None:
            io.RawIOBase.__init__(self)
            self._payload = payload
            self.size = len(payload)
            self.pos = 0

        def read(self, size: int = -1) -> bytes:
            if self.pos >= self.size:
                return b""
            if size is None or size < 0:
                chunk = self._payload[self.pos :]
            elif size == 0:
                return b""
            else:
                chunk = self._payload[self.pos : self.pos + size]
            self.pos += len(chunk)
            return chunk

    buffered = io.BufferedReader(_InMemoryRangeFile(raw_zip), buffer_size=1024)
    with zipfile.ZipFile(buffered) as zf:
        extracted = zf.read("data/sample_vid.mp4")
    assert extracted == sample_payload, "Extracted payload mismatch via BufferedReader(RemoteRangeFile)"
    print("[PASS] 5. RemoteRangeFile.readinto() works inside io.BufferedReader + zipfile.ZipFile")

    # 6. Validate generated CLI commands against multi_agent and baseline parsers
    run_args = build_videomme_arg_parser().parse_args(
        [
            "run",
            "--mode",
            "both",
            "--model_name_or_path",
            "Qwen/Qwen3-VL-8B-Instruct",
            "--mllm_backend",
            "Qwen/Qwen3-VL-8B-Instruct",
            "--llm_backend",
            "openai",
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
    assert ma_parsed.workers == 1 and ma_parsed.llm_backend == "openai", ma_parsed

    bl_cmd = build_mode_command(run_args, "baseline")
    bl_tree = ast.parse((ROOT / "eval" / "infer_bench_summ_vcs.py").read_text(encoding="utf-8"))
    script_args_cls = next(
        node for node in bl_tree.body if isinstance(node, ast.ClassDef) and node.name == "ScriptArgs"
    )
    valid_bl_flags = {
        stmt.target.id
        for stmt in script_args_cls.body
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name)
    }
    bl_flags = [tok[2:] for tok in bl_cmd[3:] if tok.startswith("--")]
    unknown_bl = [f for f in bl_flags if f not in valid_bl_flags]
    assert not unknown_bl, f"Unknown baseline flags: {unknown_bl}"
    try:
        from eval.infer_bench_summ_vcs import ScriptArgs  # type: ignore
        from transformers import HfArgumentParser  # type: ignore

        (bl_parsed,) = HfArgumentParser(ScriptArgs).parse_args_into_dataclasses(
            args=bl_cmd[3:], look_for_args_file=False
        )
        assert bl_parsed.workers == 1 and bl_parsed.batch_size == 1, bl_parsed
    except ImportError:
        pass
    print("[PASS] 6. Generated CLI commands validated against multi_agent and baseline parsers")

    # 7. Verify disk-safe video batch partitioning & --batch_videos CLI flag parsing
    with tempfile.TemporaryDirectory() as tmp_str:
        b_jsonl = Path(tmp_str) / "batch_test.jsonl"
        sample_rows = [
            {"id": "q0", "videoID": "v1", "video_path": "v1.mp4"},
            {"id": "q1", "videoID": "v1", "video_path": "v1.mp4"},
            {"id": "q2", "videoID": "v2", "video_path": "v2.mp4"},
            {"id": "q3", "videoID": "v2", "video_path": "v2.mp4"},
            {"id": "q4", "videoID": "v3", "video_path": "v3.mp4"},
            {"id": "q5", "videoID": "v4", "video_path": "v4.mp4"},
            {"id": "q6", "videoID": "v4", "video_path": "v4.mp4"},
        ]
        b_jsonl.write_text("\n".join(json.dumps(r) for r in sample_rows) + "\n", encoding="utf-8")
        batches = partition_jsonl_by_video_batches(b_jsonl, 0, -1, max_videos_per_batch=2)
        assert batches == [
            (0, 4, ["v1", "v2"], ["v1.mp4", "v2.mp4"]),
            (4, 7, ["v3", "v4"], ["v3.mp4", "v4.mp4"]),
        ], batches
        sub_batches = partition_jsonl_by_video_batches(b_jsonl, 1, 6, max_videos_per_batch=2)
        assert sub_batches == [
            (1, 4, ["v1", "v2"], ["v1.mp4", "v2.mp4"]),
            (4, 6, ["v3", "v4"], ["v3.mp4", "v4.mp4"]),
        ], sub_batches

    b_vmme = build_videomme_arg_parser().parse_args([
        "run", "--mode", "pixel_agent", "--batch_videos", "40", "--batch_delete_videos", "True",
    ])
    assert b_vmme.batch_videos == 40 and b_vmme.batch_delete_videos is True
    from eval.run_longvideo_benchmarks import build_arg_parser as build_lvb_arg_parser

    b_lvb = build_lvb_arg_parser().parse_args([
        "run", "--benchmark", "lvbench", "--mode", "pixel_agent", "--batch_videos", "15", "--batch_delete_videos", "True",
    ])
    assert b_lvb.batch_videos == 15 and b_lvb.batch_delete_videos is True
    print("[PASS] 7. Disk-safe video batch partitioning & --batch_videos CLI flags verified")


if __name__ == "__main__":
    main()
