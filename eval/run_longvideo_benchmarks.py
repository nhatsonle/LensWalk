"""End-to-end automated benchmark pipeline for LongVideoBench (long-val) and LVBench."""
from __future__ import annotations

import argparse
import copy
import io
import json
import os
import random
import shutil
import tarfile
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from eval.run_videomme_benchmark import (
    REPO_ROOT,
    ROUTE_ORDER,
    RemoteRangeFile,
    _add_run_args,
    _aggregate_group,
    _extract_member_atomic,
    _load_baseline_tool_frames,
    _load_meta_lookup,
    _parse_csv_arg,
    _probe_duration_safe,
    _str2bool,
    build_mode_command,
    compare_runs,
    partition_jsonl_by_video_batches,
    run_single_mode,
)

LVB_DEFAULT_REPO = "lccshunli/LongVideoBench"
LVB_VAL_FILENAME = "lvb_val.json"
LVB_SUBTITLES_TAR = "subtitles.tar"
LVB_DEFAULT_DURATION_GROUP = 3600

LVBENCH_META_REPO = "zai-org/LVBench"
LVBENCH_META_FILENAME = "video_info.meta.jsonl"
LVBENCH_VIDEO_REPO = "lmms-eval/LVBench"
LVBENCH_CHUNK_COUNT = 14
LVBENCH_TASK_TYPES = (
    "entity recognition",
    "event understanding",
    "key information retrieval",
    "temporal grounding",
    "reasoning",
    "summarization",
)


def _atomic_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    shutil.copyfile(src, tmp)
    tmp.replace(dst)


def _atomic_write_json(data: Any, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(dst)


# ---------------------------------------------------------------------------
# LongVideoBench helpers (long validation split: duration_group == 3600)
# ---------------------------------------------------------------------------


def load_longvideobench_val_rows(
    data_dir: Path,
    *,
    repo_id: str = LVB_DEFAULT_REPO,
    json_path: Optional[Path] = None,
    duration_group: Optional[int] = LVB_DEFAULT_DURATION_GROUP,
) -> List[Dict[str, Any]]:
    """Load ``lvb_val.json`` and optionally filter to ``duration_group`` (3600s = long)."""
    if json_path is None:
        local_candidate = data_dir / LVB_VAL_FILENAME
        if local_candidate.exists() and local_candidate.stat().st_size > 0:
            json_path = local_candidate
        else:
            from huggingface_hub import hf_hub_download

            downloaded = hf_hub_download(
                repo_id=repo_id,
                filename=LVB_VAL_FILENAME,
                repo_type="dataset",
                local_dir=str(data_dir),
            )
            json_path = Path(downloaded)

    rows = json.loads(json_path.read_text(encoding="utf-8"))
    if duration_group is not None and int(duration_group) > 0:
        target = int(duration_group)
        rows = [r for r in rows if int(r.get("duration_group") or 0) == target]
    return rows


def select_longvideobench_subset(
    rows: Sequence[Dict[str, Any]],
    *,
    max_samples: int = 50,
    full: bool = False,
    seed: int = 42,
    prefer_shared_videos: bool = True,
) -> List[Dict[str, Any]]:
    """Select full split or stratified subset across ``question_category`` buckets."""
    if full or max_samples <= 0 or max_samples >= len(rows):
        out = [dict(r) for r in rows]
        out.sort(key=lambda r: (str(r.get("video_id", "")), str(r.get("id", ""))))
        return out

    rng = random.Random(seed)
    by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    vid_freq: Counter[str] = Counter()
    for r in rows:
        cat = str(r.get("question_category") or "unknown")
        by_cat[cat].append(dict(r))
        vid_freq[str(r.get("video_id") or r.get("video_path") or "")] += 1

    ordered_cats = sorted(by_cat.keys(), key=lambda c: len(by_cat[c]))
    for cat in ordered_cats:
        rng.shuffle(by_cat[cat])

    selected: List[Dict[str, Any]] = []
    selected_ids: set[str] = set()
    chosen_videos: Counter[str] = Counter()

    def _pick_from_cat(cat: str) -> Optional[Dict[str, Any]]:
        candidates = [r for r in by_cat[cat] if str(r.get("id")) not in selected_ids]
        if not candidates:
            return None
        if prefer_shared_videos:
            candidates.sort(
                key=lambda r: (
                    0 if chosen_videos[str(r.get("video_id") or "")] > 0 else 1,
                    -vid_freq[str(r.get("video_id") or "")],
                )
            )
        picked = candidates[0]
        selected_ids.add(str(picked.get("id")))
        chosen_videos[str(picked.get("video_id") or "")] += 1
        return picked

    # Round-robin across categories until reaching max_samples
    while len(selected) < max_samples:
        progressed = False
        for cat in ordered_cats:
            if len(selected) >= max_samples:
                break
            picked = _pick_from_cat(cat)
            if picked is not None:
                selected.append(picked)
                progressed = True
        if not progressed:
            break

    selected.sort(key=lambda r: (str(r.get("video_id", "")), str(r.get("id", ""))))
    return selected


def normalize_longvideobench_subtitles(
    raw_rows: Any,
    *,
    offset_sec: float = 0.0,
) -> List[Dict[str, Any]]:
    """Convert LongVideoBench subtitle JSON into LensWalk ``start_time/end_time/subtitle`` rows."""
    if not isinstance(raw_rows, list):
        return []
    out: List[Dict[str, Any]] = []
    off = float(offset_sec or 0.0)
    for item in raw_rows:
        if not isinstance(item, dict):
            continue
        ts = item.get("timestamp")
        if isinstance(ts, (list, tuple)) and len(ts) >= 2:
            raw_s, raw_e = ts[0], ts[1]
        else:
            raw_s = item.get("start", item.get("start_time"))
            raw_e = item.get("end", item.get("end_time"))
        if raw_s is None or raw_e is None:
            continue
        try:
            s = float(raw_s) + off
            e = float(raw_e) + off
        except Exception:
            continue
        text = str(item.get("line", item.get("subtitle", item.get("text", ""))) or "").strip()
        if not text:
            continue
        out.append({"start_time": round(s, 2), "end_time": round(e, 2), "subtitle": text})
    return out


def download_longvideobench_videos(
    video_paths: Sequence[str],
    *,
    video_dir: Path,
    repo_id: str = LVB_DEFAULT_REPO,
    workers: int = 4,
) -> Dict[str, List[str]]:
    """Download requested LongVideoBench ``.mp4`` files from HuggingFace."""
    from huggingface_hub import hf_hub_download

    video_dir.mkdir(parents=True, exist_ok=True)
    unique = list(dict.fromkeys(str(v).strip() for v in video_paths if str(v).strip()))
    already = [v for v in unique if (video_dir / v).exists() and (video_dir / v).stat().st_size > 0]
    pending = [v for v in unique if v not in set(already)]
    print(
        f"[LongVideoBench Videos] Total unique={len(unique)} | already={len(already)} | to download={len(pending)}",
        flush=True,
    )
    downloaded: List[str] = []
    failed: List[str] = []
    if not pending:
        return {"present": already, "downloaded": downloaded, "failed": failed}

    def _fetch_one(vp: str) -> str:
        last_exc: Optional[Exception] = None
        for prefix in ("videos/videos", "videos", ""):
            remote_name = f"{prefix}/{vp}" if prefix else vp
            try:
                cached = Path(
                    hf_hub_download(
                        repo_id=repo_id,
                        filename=remote_name,
                        repo_type="dataset",
                    )
                )
                _atomic_copy_file(cached, video_dir / vp)
                return vp
            except Exception as exc:
                last_exc = exc
        raise RuntimeError(f"Failed downloading {vp} from {repo_id}: {last_exc}")

    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        futs = {pool.submit(_fetch_one, vp): vp for vp in pending}
        for fut in as_completed(futs):
            vp = futs[fut]
            try:
                fut.result()
                downloaded.append(vp)
                print(f"[HF] {vp}", flush=True)
            except Exception as exc:
                failed.append(vp)
                print(f"[HF ERROR] {vp}: {type(exc).__name__}: {exc}", flush=True)

    return {"present": already, "downloaded": downloaded, "failed": failed}


def download_longvideobench_subtitles(
    rows: Sequence[Dict[str, Any]],
    *,
    subtitle_dir: Path,
    data_dir: Path,
    repo_id: str = LVB_DEFAULT_REPO,
) -> int:
    """Download ``subtitles.tar`` once and extract/normalize needed ``*_en.json`` files."""
    from huggingface_hub import hf_hub_download

    subtitle_dir.mkdir(parents=True, exist_ok=True)
    needed: Dict[str, float] = {}
    for r in rows:
        sp = str(r.get("subtitle_path") or "").strip()
        if not sp:
            continue
        dest = subtitle_dir / sp
        if dest.exists() and dest.stat().st_size > 0:
            continue
        needed[sp] = float(r.get("starting_timestamp_for_subtitles") or 0.0)

    if not needed:
        return 0

    tar_path = data_dir / LVB_SUBTITLES_TAR
    if not tar_path.exists() or tar_path.stat().st_size == 0:
        downloaded = hf_hub_download(
            repo_id=repo_id,
            filename=LVB_SUBTITLES_TAR,
            repo_type="dataset",
            local_dir=str(data_dir),
        )
        tar_path = Path(downloaded)

    extracted = 0
    with tarfile.open(tar_path, "r:*") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            base = Path(member.name).name
            if base not in needed:
                continue
            fobj = tf.extractfile(member)
            if fobj is None:
                continue
            raw = json.load(fobj)
            norm = normalize_longvideobench_subtitles(raw, offset_sec=needed[base])
            _atomic_write_json(norm, subtitle_dir / base)
            extracted += 1
            if extracted >= len(needed):
                break
    print(f"[Subtitles] Extracted & normalized {extracted}/{len(needed)} subtitle file(s).", flush=True)
    return extracted


def export_longvideobench_jsonl(
    rows: Sequence[Dict[str, Any]],
    *,
    jsonl_path: Path,
    video_dir: Path,
    subtitle_dir: Optional[Path] = None,
    include_missing_videos: bool = False,
) -> Dict[str, Any]:
    """Export LongVideoBench rows into LensWalk's JSONL schema."""
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    duration_cache: Dict[str, Optional[float]] = {}
    written = 0
    skipped_missing = 0

    with jsonl_path.open("w", encoding="utf-8") as f:
        for row in rows:
            vp = str(row.get("video_path") or "").strip()
            if not vp:
                continue
            mp4_path = video_dir / vp
            has_video = mp4_path.exists() and mp4_path.stat().st_size > 0
            if not has_video and not include_missing_videos:
                skipped_missing += 1
                continue

            dur_val = row.get("duration")
            try:
                dur_float = float(dur_val) if dur_val is not None else 0.0
            except Exception:
                dur_float = 0.0
            if dur_float <= 0.0 and has_video:
                if vp not in duration_cache:
                    duration_cache[vp] = _probe_duration_safe(mp4_path)
                dur_float = float(duration_cache[vp] or 0.0)

            candidates = list(row.get("candidates") or [])
            options = [f"{chr(65 + i)}. {str(c).strip()}" for i, c in enumerate(candidates)]
            choice_idx = int(row.get("correct_choice", 0))
            golden = chr(65 + choice_idx) if 0 <= choice_idx < len(candidates) else str(choice_idx)

            record: Dict[str, Any] = {
                "id": str(row.get("id") or f"{row.get('video_id', 'lvb')}_{written}"),
                "video_id": str(row.get("video_id") or Path(vp).stem),
                "video_path": vp,
                "duration_group": "long" if int(row.get("duration_group") or 0) >= 3600 else str(row.get("duration_group") or "long"),
                "task_type": str(row.get("question_category") or "unknown"),
                "sub_group": str(row.get("level") or "unknown"),
                "topic_category": str(row.get("topic_category") or ""),
                "question": str(row.get("question") or "").strip(),
                "options": options,
                "answer": golden,
                "question_type": "multiple-choice",
            }
            if dur_float > 0.0:
                record["duration"] = round(dur_float, 2)
            sp = str(row.get("subtitle_path") or "").strip()
            if subtitle_dir is not None and sp and (subtitle_dir / sp).exists():
                record["subtitle_path"] = sp

            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1

    print(
        f"[Export: LongVideoBench] Wrote {written} question(s) to {jsonl_path}"
        + (f" (skipped {skipped_missing} with missing video)" if skipped_missing else ""),
        flush=True,
    )
    return {"jsonl_path": str(jsonl_path), "written": written, "skipped_missing": skipped_missing}


# ---------------------------------------------------------------------------
# LVBench helpers (full or stratified test via lmms-eval/LVBench HTTP-Range)
# ---------------------------------------------------------------------------


def load_lvbench_meta_rows(
    data_dir: Path,
    *,
    meta_repo: str = LVBENCH_META_REPO,
    meta_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Load ``video_info.meta.jsonl`` and flatten all QA entries."""
    if meta_path is None:
        local_candidate = data_dir / LVBENCH_META_FILENAME
        if local_candidate.exists() and local_candidate.stat().st_size > 0:
            meta_path = local_candidate
        else:
            from huggingface_hub import hf_hub_download

            downloaded = hf_hub_download(
                repo_id=meta_repo,
                filename=LVBENCH_META_FILENAME,
                repo_type="dataset",
                local_dir=str(data_dir),
            )
            meta_path = Path(downloaded)

    rows: List[Dict[str, Any]] = []
    with meta_path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            item = json.loads(s)
            key = str(item.get("key") or "").strip()
            if not key:
                continue
            vinfo = item.get("video_info") or {}
            dur_min = float(vinfo.get("duration_minutes") or 0.0)
            dur_sec = round(dur_min * 60.0, 2) if dur_min > 0 else 0.0
            v_cat = str(item.get("type") or "unknown")
            for qa_idx, qa in enumerate(item.get("qa") or []):
                qtypes = [str(qt) for qt in (qa.get("question_type") or []) if str(qt).strip()]
                primary_task = qtypes[0] if qtypes else "unknown"
                rows.append(
                    {
                        "id": f"{key}_{qa.get('uid', qa_idx)}",
                        "video_id": key,
                        "video_path": f"{key}.mp4",
                        "question": str(qa.get("question") or "").strip(),
                        "answer": str(qa.get("answer") or "").strip().upper(),
                        "task_type": primary_task,
                        "all_task_types": qtypes,
                        "sub_group": v_cat,
                        "duration": dur_sec,
                        "duration_group": "long",
                        "time_reference": str(qa.get("time_reference") or ""),
                    }
                )
    return rows


def select_lvbench_subset(
    rows: Sequence[Dict[str, Any]],
    *,
    max_samples: int = 50,
    full: bool = False,
    seed: int = 42,
    prefer_shared_videos: bool = True,
) -> List[Dict[str, Any]]:
    """Select full LVBench (1,549 QA) or stratified subset across primary ``task_type``."""
    if full or max_samples <= 0 or max_samples >= len(rows):
        out = [dict(r) for r in rows]
        out.sort(key=lambda r: (str(r.get("video_id", "")), str(r.get("id", ""))))
        return out

    rng = random.Random(seed)
    by_task: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    vid_freq: Counter[str] = Counter()
    for r in rows:
        t = str(r.get("task_type") or "unknown")
        by_task[t].append(dict(r))
        vid_freq[str(r.get("video_id") or "")] += 1

    ordered_tasks = [t for t in LVBENCH_TASK_TYPES if t in by_task] + sorted(
        t for t in by_task if t not in LVBENCH_TASK_TYPES
    )
    for t in ordered_tasks:
        rng.shuffle(by_task[t])

    selected: List[Dict[str, Any]] = []
    selected_ids: set[str] = set()
    chosen_videos: Counter[str] = Counter()

    def _pick_from_task(task: str) -> Optional[Dict[str, Any]]:
        candidates = [r for r in by_task[task] if str(r.get("id")) not in selected_ids]
        if not candidates:
            return None
        if prefer_shared_videos:
            candidates.sort(
                key=lambda r: (
                    0 if chosen_videos[str(r.get("video_id") or "")] > 0 else 1,
                    -vid_freq[str(r.get("video_id") or "")],
                )
            )
        picked = candidates[0]
        selected_ids.add(str(picked.get("id")))
        chosen_videos[str(picked.get("video_id") or "")] += 1
        return picked

    while len(selected) < max_samples:
        progressed = False
        for t in ordered_tasks:
            if len(selected) >= max_samples:
                break
            picked = _pick_from_task(t)
            if picked is not None:
                selected.append(picked)
                progressed = True
        if not progressed:
            break

    selected.sort(key=lambda r: (str(r.get("video_id", "")), str(r.get("id", ""))))
    return selected


def build_lvbench_chunk_index(
    cache_path: Path,
    *,
    video_repo: str = LVBENCH_VIDEO_REPO,
    chunks: Iterable[int] = range(1, LVBENCH_CHUNK_COUNT + 1),
    force_refresh: bool = False,
) -> Dict[str, Dict[str, str]]:
    """Map LVBench ``video_id -> {chunk, member}`` using HTTP-Range central directories."""
    if cache_path.exists() and not force_refresh:
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data:
                return data
        except Exception:
            pass

    chunk_names = [f"video_chunks/videos_chunk_{i:03d}.zip" for i in chunks]
    index: Dict[str, Dict[str, str]] = {}

    def _scan_chunk(chunk_name: str) -> List[Tuple[str, str, str]]:
        url = f"https://huggingface.co/datasets/{video_repo}/resolve/main/{chunk_name}"
        rf = RemoteRangeFile(url)
        out: List[Tuple[str, str, str]] = []
        with zipfile.ZipFile(rf) as zf:
            for member in zf.namelist():
                if not member.lower().endswith(".mp4"):
                    continue
                vid = Path(member).stem
                out.append((vid, chunk_name, member))
        return out

    print(f"[LVBench Index] Inspecting remote zip central directories for {len(chunk_names)} chunks...", flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = {pool.submit(_scan_chunk, cn): cn for cn in chunk_names}
        for fut in as_completed(futs):
            cn = futs[fut]
            entries = fut.result()
            for vid, chunk_name, member in entries:
                index[vid] = {"chunk": chunk_name, "member": member}
            print(f"[LVBench Index] {cn}: {len(entries)} video(s)", flush=True)

    _atomic_write_json(index, cache_path)
    return index


def download_lvbench_videos(
    video_ids: Sequence[str],
    *,
    video_dir: Path,
    data_dir: Path,
    video_repo: str = LVBENCH_VIDEO_REPO,
    download_workers: int = 3,
) -> Dict[str, List[str]]:
    """Stream required LVBench ``.mp4`` videos via HTTP Range from ``lmms-eval/LVBench``."""
    video_dir.mkdir(parents=True, exist_ok=True)
    unique = list(dict.fromkeys(str(v).strip() for v in video_ids if str(v).strip()))
    already = [v for v in unique if (video_dir / f"{v}.mp4").exists() and (video_dir / f"{v}.mp4").stat().st_size > 0]
    pending = [v for v in unique if v not in set(already)]
    print(
        f"[LVBench Videos] Total unique={len(unique)} | already={len(already)} | to download={len(pending)}",
        flush=True,
    )
    downloaded: List[str] = []
    failed: List[str] = []
    if not pending:
        return {"present": already, "downloaded": downloaded, "failed": failed}

    index = build_lvbench_chunk_index(data_dir / "lvbench_chunk_index.json", video_repo=video_repo)
    by_chunk: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for vid in pending:
        info = index.get(vid)
        if not info:
            print(f"[LVBench Warn] {vid} missing from remote chunk index.", flush=True)
            failed.append(vid)
            continue
        by_chunk[info["chunk"]].append((vid, info["member"]))

    def _stream_chunk(chunk_name: str, items: List[Tuple[str, str]]) -> List[str]:
        url = f"https://huggingface.co/datasets/{video_repo}/resolve/main/{chunk_name}"
        rf = io.BufferedReader(RemoteRangeFile(url), buffer_size=4 * 1024 * 1024)
        done: List[str] = []
        with zipfile.ZipFile(rf) as zf:
            for vid, member in items:
                _extract_member_atomic(zf, member, video_dir / f"{vid}.mp4")
                print(f"[Stream] {chunk_name} -> {vid}.mp4", flush=True)
                done.append(vid)
        return done

    with ThreadPoolExecutor(max_workers=max(1, int(download_workers))) as pool:
        futs = {pool.submit(_stream_chunk, cn, items): (cn, items) for cn, items in by_chunk.items()}
        for fut in as_completed(futs):
            cn, items = futs[fut]
            try:
                downloaded.extend(fut.result())
            except Exception as exc:
                print(f"[LVBench Stream ERROR] {cn}: {type(exc).__name__}: {exc}", flush=True)
                for vid, _ in items:
                    if not (video_dir / f"{vid}.mp4").exists():
                        failed.append(vid)

    return {"present": already, "downloaded": downloaded, "failed": failed}


def export_lvbench_jsonl(
    rows: Sequence[Dict[str, Any]],
    *,
    jsonl_path: Path,
    video_dir: Path,
    include_missing_videos: bool = False,
) -> Dict[str, Any]:
    """Export flattened LVBench QA rows into LensWalk's JSONL schema."""
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    duration_cache: Dict[str, Optional[float]] = {}
    written = 0
    skipped_missing = 0

    with jsonl_path.open("w", encoding="utf-8") as f:
        for row in rows:
            vid = str(row.get("video_id") or "").strip()
            if not vid:
                continue
            mp4_path = video_dir / f"{vid}.mp4"
            has_video = mp4_path.exists() and mp4_path.stat().st_size > 0
            if not has_video and not include_missing_videos:
                skipped_missing += 1
                continue

            dur = float(row.get("duration") or 0.0)
            if dur <= 0.0 and has_video:
                if vid not in duration_cache:
                    duration_cache[vid] = _probe_duration_safe(mp4_path)
                dur = float(duration_cache[vid] or 0.0)

            record: Dict[str, Any] = {
                "id": str(row.get("id") or f"{vid}_{written}"),
                "video_id": vid,
                "video_path": f"{vid}.mp4",
                "duration_group": "long",
                "task_type": str(row.get("task_type") or "unknown"),
                "all_task_types": list(row.get("all_task_types") or []),
                "sub_group": str(row.get("sub_group") or "unknown"),
                "time_reference": str(row.get("time_reference") or ""),
                "question": str(row.get("question") or "").strip(),
                "answer": str(row.get("answer") or "").strip().upper(),
                "question_type": "multiple-choice",
            }
            if dur > 0.0:
                record["duration"] = round(dur, 2)

            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1

    print(
        f"[Export: LVBench] Wrote {written} question(s) to {jsonl_path}"
        + (f" (skipped {skipped_missing} with missing video)" if skipped_missing else ""),
        flush=True,
    )
    return {"jsonl_path": str(jsonl_path), "written": written, "skipped_missing": skipped_missing}


# ---------------------------------------------------------------------------
# Unified Reporting (LongVideoBench & LVBench)
# ---------------------------------------------------------------------------


def generate_generic_report(
    run_dir: Path,
    *,
    benchmark: str,
    jsonl_path: Optional[Path] = None,
    save_files: bool = True,
) -> Dict[str, Any]:
    """Compute overall, per-duration, per-task, per-subgroup, and per-route metrics."""
    run_dir = Path(run_dir)
    conv_path = run_dir / "all_conversations.jsonl"
    if not conv_path.exists():
        raise FileNotFoundError(f"Missing all_conversations.jsonl in {run_dir}")

    if jsonl_path is None:
        settings_path = run_dir / "run_settings.json"
        if settings_path.exists():
            try:
                cfg = json.loads(settings_path.read_text(encoding="utf-8"))
                bench_name = (cfg.get("args") or {}).get("bench_name")
                if bench_name:
                    candidate = Path(bench_name)
                    if not candidate.is_absolute():
                        candidate = REPO_ROOT / candidate
                    if candidate.exists():
                        jsonl_path = candidate
            except Exception:
                pass

    meta_by_id, meta_by_idx, meta_by_q = _load_meta_lookup(jsonl_path)
    tool_frames_by_sid = _load_baseline_tool_frames(run_dir)

    latest_by_idx: Dict[int, Dict[str, Any]] = {}
    with conv_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f):
            s = line.strip()
            if not s:
                continue
            rec = json.loads(s)
            idx = int(rec.get("index", line_no))
            latest_by_idx[idx] = rec

    enriched: List[Dict[str, Any]] = []
    for idx in sorted(latest_by_idx.keys()):
        rec = latest_by_idx[idx]
        qid = rec.get("id")
        q_raw = str(rec.get("question") or "").split("\nOptions:", 1)[0].strip()
        meta = (
            (meta_by_id.get(str(qid)) if qid is not None else None)
            or meta_by_q.get(q_raw)
            or meta_by_idx.get(idx, {})
        )
        budget = rec.get("budget")
        if isinstance(budget, dict):
            total_frames = int(budget.get("total_frames_used") or 0)
            overview_frames = int(budget.get("overview_frames") or 0)
            global_scan_frames = int(budget.get("global_scan_frames") or 0)
            actor_frames = int(budget.get("actor_frames") or 0)
            verify_frames = int(budget.get("verify_frames") or 0)
            fallback_frames = int(budget.get("fallback_frames") or 0)
        else:
            meta_id = str(qid if qid is not None else meta.get("id", idx))
            total_frames = int(tool_frames_by_sid.get(meta_id, tool_frames_by_sid.get(str(idx), 0)))
            overview_frames = global_scan_frames = actor_frames = verify_frames = fallback_frames = 0

        route = rec.get("route")
        if not route:
            route = "BASELINE" if "chat_history" in rec else "UNKNOWN"

        enriched.append(
            {
                "index": idx,
                "id": str(qid if qid is not None else meta.get("id", idx)),
                "duration_group": str(meta.get("duration_group") or rec.get("duration_group") or "long").lower(),
                "task_type": str(meta.get("task_type") or rec.get("task_type") or "unknown"),
                "sub_group": str(meta.get("sub_group") or rec.get("sub_group") or "unknown"),
                "route": str(route),
                "score": float(rec.get("score") or 0.0),
                "total_frames": total_frames,
                "overview_frames": overview_frames,
                "global_scan_frames": global_scan_frames,
                "actor_frames": actor_frames,
                "verify_frames": verify_frames,
                "fallback_frames": fallback_frames,
                "elapsed_sec": float(rec.get("elapsed_sec") or 0.0),
                "has_stitched_verified": bool(rec.get("has_stitched_verified")),
                "replan_count": int(rec.get("replan_count") or 0),
                "error": rec.get("error"),
            }
        )

    n = len(enriched)
    route_counts = Counter(r["route"] for r in enriched)
    overall = {
        "benchmark": benchmark,
        "run_dir": str(run_dir),
        "total_items": n,
        "error_items": sum(1 for r in enriched if r.get("error")),
        "accuracy": round(sum(r["score"] for r in enriched) / n * 100.0, 2) if n else 0.0,
        "avg_total_frames": round(sum(r["total_frames"] for r in enriched) / n, 2) if n else 0.0,
        "avg_overview_frames": round(sum(r["overview_frames"] for r in enriched) / n, 2) if n else 0.0,
        "avg_global_scan_frames": round(sum(r["global_scan_frames"] for r in enriched) / n, 2) if n else 0.0,
        "avg_actor_frames": round(sum(r["actor_frames"] for r in enriched) / n, 2) if n else 0.0,
        "avg_verify_frames": round(sum(r["verify_frames"] for r in enriched) / n, 2) if n else 0.0,
        "avg_fallback_frames": round(sum(r["fallback_frames"] for r in enriched) / n, 2) if n else 0.0,
        "avg_elapsed_sec": round(sum(r["elapsed_sec"] for r in enriched) / n, 2) if n else 0.0,
        "direct_answer_rate": round(route_counts.get("DIRECT_ANSWER", 0) / n * 100.0, 2) if n else 0.0,
        "global_scan_rate": round(route_counts.get("GLOBAL_SCAN", 0) / n * 100.0, 2) if n else 0.0,
        "single_hypothesis_rate": round(route_counts.get("SINGLE_HYPOTHESIS", 0) / n * 100.0, 2) if n else 0.0,
        "multi_hypothesis_rate": round(route_counts.get("MULTI_HYPOTHESIS", 0) / n * 100.0, 2) if n else 0.0,
        "stitched_verify_rate": round(sum(1 for r in enriched if r["has_stitched_verified"]) / n * 100.0, 2) if n else 0.0,
        "fallback_rate": round(sum(1 for r in enriched if r["replan_count"] > 0) / n * 100.0, 2) if n else 0.0,
    }

    by_dur_raw: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    by_task_raw: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    by_sub_raw: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    by_route_raw: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in enriched:
        by_dur_raw[r["duration_group"]].append(r)
        by_task_raw[r["task_type"]].append(r)
        by_sub_raw[r["sub_group"]].append(r)
        by_route_raw[r["route"]].append(r)

    by_duration = {k: _aggregate_group(by_dur_raw[k]) for k in sorted(by_dur_raw.keys())}
    by_task_type = {k: _aggregate_group(by_task_raw[k]) for k in sorted(by_task_raw.keys())}
    by_sub_group = {k: _aggregate_group(by_sub_raw[k]) for k in sorted(by_sub_raw.keys())}
    route_keys = [rt for rt in ROUTE_ORDER if rt in by_route_raw] + sorted(rt for rt in by_route_raw if rt not in ROUTE_ORDER)
    by_route = {k: _aggregate_group(by_route_raw[k]) for k in route_keys}

    report = {
        "overall": overall,
        "by_duration": by_duration,
        "by_task_type": by_task_type,
        "by_sub_group": by_sub_group,
        "by_route": by_route,
    }

    if save_files:
        (run_dir / f"{benchmark}_detailed_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        (run_dir / f"{benchmark}_detailed_report.md").write_text(
            format_generic_report_markdown(report),
            encoding="utf-8",
        )
    return report


def format_generic_report_markdown(report: Dict[str, Any]) -> str:
    ov = report["overall"]
    bench = ov.get("benchmark", "benchmark").upper()
    sub_label = "Level" if ov.get("benchmark") == "longvideobench" else "Video Category"
    lines = [
        f"# {bench} Benchmark Report",
        "",
        f"- **Run Dir**: `{ov['run_dir']}`",
        f"- **Items**: {ov['total_items']} (errors: {ov['error_items']})",
        f"- **Accuracy**: **{ov['accuracy']:.2f}%**",
        (
            f"- **Avg Frames**: {ov['avg_total_frames']:.2f} "
            f"(overview={ov['avg_overview_frames']:.2f}, global_scan={ov['avg_global_scan_frames']:.2f}, "
            f"actor={ov['avg_actor_frames']:.2f}, verify={ov['avg_verify_frames']:.2f}, fallback={ov['avg_fallback_frames']:.2f})"
        ),
        (
            f"- **Route Rates**: DIRECT_ANSWER={ov['direct_answer_rate']:.1f}%, "
            f"GLOBAL_SCAN={ov['global_scan_rate']:.1f}%, "
            f"SINGLE_HYPOTHESIS={ov['single_hypothesis_rate']:.1f}%, "
            f"MULTI_HYPOTHESIS={ov['multi_hypothesis_rate']:.1f}%"
        ),
        f"- **Stitched Verify / Fallback**: {ov['stitched_verify_rate']:.1f}% / {ov['fallback_rate']:.1f}%",
        f"- **Avg Elapsed**: {ov['avg_elapsed_sec']:.2f}s",
        "",
        "## By Task Type",
        "",
        "| Task Type | Count | Accuracy (%) | Avg Frames | Routes |",
        "| :--- | ---: | ---: | ---: | :--- |",
    ]
    for k, stats in report["by_task_type"].items():
        rt_str = ", ".join(f"{rk}:{rv}" for rk, rv in sorted(stats["routes"].items()))
        lines.append(f"| {k} | {stats['count']} | {stats['accuracy']:.2f} | {stats['avg_total_frames']:.2f} | {rt_str} |")

    lines.extend(
        [
            "",
            f"## By {sub_label}",
            "",
            f"| {sub_label} | Count | Accuracy (%) | Avg Frames | Routes |",
            "| :--- | ---: | ---: | ---: | :--- |",
        ]
    )
    for k, stats in report["by_sub_group"].items():
        rt_str = ", ".join(f"{rk}:{rv}" for rk, rv in sorted(stats["routes"].items()))
        lines.append(f"| {k} | {stats['count']} | {stats['accuracy']:.2f} | {stats['avg_total_frames']:.2f} | {rt_str} |")

    lines.extend(
        [
            "",
            "## By Route",
            "",
            "| Route | Count | Accuracy (%) | Avg Frames | Avg Elapsed (s) |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for k, stats in report["by_route"].items():
        lines.append(
            f"| {k} | {stats['count']} | {stats['accuracy']:.2f} | {stats['avg_total_frames']:.2f} | {stats['avg_elapsed_sec']:.2f} |"
        )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI commands
# ---------------------------------------------------------------------------


def _cmd_prepare(args: argparse.Namespace) -> Path:
    data_dir = Path(args.data_dir)
    video_dir = Path(args.video_dir)
    subtitle_dir = Path(args.subtitle_dir)
    jsonl_path = Path(args.jsonl_path)
    bench = args.benchmark

    if bench == "longvideobench":
        rows = load_longvideobench_val_rows(
            data_dir=data_dir,
            repo_id=args.lvb_repo,
            json_path=Path(args.meta_path) if args.meta_path else None,
            duration_group=args.lvb_duration_group,
        )
        subset = select_longvideobench_subset(
            rows,
            max_samples=args.max_samples,
            full=bool(args.full),
            seed=args.seed,
            prefer_shared_videos=bool(args.prefer_shared_videos),
        )
        unique_vps = list(dict.fromkeys(str(r.get("video_path") or "") for r in subset if r.get("video_path")))
        print(
            f"[Prepare: LongVideoBench] Selected {len(subset)} question(s) spanning {len(unique_vps)} unique video(s) "
            f"(duration_group={args.lvb_duration_group}).",
            flush=True,
        )
        if not args.skip_download:
            download_longvideobench_videos(
                unique_vps,
                video_dir=video_dir,
                repo_id=args.lvb_repo,
                workers=args.download_workers,
            )
            if args.with_subtitles or getattr(args, "use_subtitle", False):
                download_longvideobench_subtitles(
                    subset,
                    subtitle_dir=subtitle_dir,
                    data_dir=data_dir,
                    repo_id=args.lvb_repo,
                )
        export_longvideobench_jsonl(
            subset,
            jsonl_path=jsonl_path,
            video_dir=video_dir,
            subtitle_dir=subtitle_dir if (args.with_subtitles or getattr(args, "use_subtitle", False)) else None,
            include_missing_videos=bool(args.include_missing_videos),
        )
        return jsonl_path

    if bench == "lvbench":
        rows = load_lvbench_meta_rows(
            data_dir=data_dir,
            meta_repo=args.lvbench_meta_repo,
            meta_path=Path(args.meta_path) if args.meta_path else None,
        )
        subset = select_lvbench_subset(
            rows,
            max_samples=args.max_samples,
            full=bool(args.full),
            seed=args.seed,
            prefer_shared_videos=bool(args.prefer_shared_videos),
        )
        unique_vids = list(dict.fromkeys(str(r.get("video_id") or "") for r in subset if r.get("video_id")))
        print(
            f"[Prepare: LVBench] Selected {len(subset)} question(s) spanning {len(unique_vids)} unique video(s).",
            flush=True,
        )
        if not args.skip_download:
            download_lvbench_videos(
                unique_vids,
                video_dir=video_dir,
                data_dir=data_dir,
                video_repo=args.lvbench_video_repo,
                download_workers=args.download_workers,
            )
        export_lvbench_jsonl(
            subset,
            jsonl_path=jsonl_path,
            video_dir=video_dir,
            include_missing_videos=bool(args.include_missing_videos),
        )
        return jsonl_path

    raise ValueError(f"Unsupported benchmark: {bench}")


def _run_longvideo_mode(args: argparse.Namespace, which: str) -> Path:
    batch_videos = int(getattr(args, "batch_videos", 0) or 0)
    if batch_videos <= 0 or which not in {"pixel_agent", "uniform", "videoseek", "multi_agent"}:
        return run_single_mode(args, which)

    video_dir = Path(args.video_dir)
    data_dir = Path(getattr(args, "batch_data_dir", "") or video_dir.parent)
    dl_workers = int(getattr(args, "batch_download_workers", 3) or 3)
    delete_after = bool(getattr(args, "batch_delete_videos", True))
    batches = partition_jsonl_by_video_batches(
        Path(args.jsonl_path),
        int(args.data_start),
        int(args.data_end),
        batch_videos,
    )
    if not batches:
        return run_single_mode(args, which)

    run_dir: Optional[Path] = (
        Path(args.resume_log_path).resolve()
        if (getattr(args, "resume", False) and getattr(args, "resume_log_path", ""))
        else None
    )
    print(
        f"[Batched Run: {args.benchmark}/{which}] {len(batches)} batch(es) "
        f"(max {batch_videos} unique videos/batch, delete_after={delete_after})",
        flush=True,
    )
    for bi, (b_start, b_end, batch_vids, batch_rels) in enumerate(batches, start=1):
        print(
            f"[Batch {bi}/{len(batches)}] QA [{b_start}:{b_end}) | {len(batch_vids)} unique videos -> downloading...",
            flush=True,
        )
        if args.benchmark == "lvbench":
            download_lvbench_videos(
                batch_vids,
                video_dir=video_dir,
                data_dir=data_dir,
                video_repo=getattr(args, "lvbench_video_repo", LVBENCH_VIDEO_REPO),
                download_workers=dl_workers,
            )
        else:
            download_longvideobench_videos(
                batch_rels,
                video_dir=video_dir,
                repo_id=getattr(args, "lvb_repo", LVB_DEFAULT_REPO),
                workers=dl_workers,
            )
        batch_args = copy.copy(args)
        batch_args.data_start = b_start
        batch_args.data_end = b_end
        batch_args.batch_videos = 0
        if run_dir is not None:
            batch_args.resume = True
            batch_args.resume_log_path = str(run_dir)
        run_dir = run_single_mode(batch_args, which)

        if delete_after:
            removed = 0
            for rel in batch_rels:
                mp4 = video_dir / rel
                part = mp4.with_suffix(mp4.suffix + ".part")
                for target in (mp4, part):
                    if target.exists():
                        target.unlink(missing_ok=True)
                        removed += 1
            print(f"[Batch {bi}/{len(batches)}] Deleted {removed} temp video file(s) from {video_dir}", flush=True)
    assert run_dir is not None
    return run_dir


def _cmd_run(args: argparse.Namespace) -> Tuple[Optional[Path], Optional[Path]]:
    ma_dir: Optional[Path] = None
    bl_dir: Optional[Path] = None
    extra_dirs: List[Path] = []
    if args.mode in {"uniform", "all"}:
        extra_dirs.append(_run_longvideo_mode(args, "uniform"))
    if args.mode in {"videoseek", "all"}:
        extra_dirs.append(_run_longvideo_mode(args, "videoseek"))
    if args.mode in {"pixel_agent", "all"}:
        extra_dirs.append(_run_longvideo_mode(args, "pixel_agent"))
    if args.mode in {"multi_agent", "both", "all"}:
        ma_dir = _run_longvideo_mode(args, "multi_agent")
    if args.mode in {"baseline", "both", "all"}:
        bl_dir = _run_longvideo_mode(args, "baseline")
    if ma_dir is None and bl_dir is None and extra_dirs:
        return extra_dirs[0], None
    return ma_dir, bl_dir


def _cmd_report(args: argparse.Namespace) -> None:
    jsonl_path = Path(args.jsonl_path) if args.jsonl_path else None
    bench = args.benchmark
    if args.compare_dirs and len(args.compare_dirs) == 2:
        dir_a, dir_b = Path(args.compare_dirs[0]), Path(args.compare_dirs[1])
        rep_a = generate_generic_report(dir_a, benchmark=bench, jsonl_path=jsonl_path)
        rep_b = generate_generic_report(dir_b, benchmark=bench, jsonl_path=jsonl_path)
        comp_md = compare_runs(
            rep_a,
            rep_b,
            label_a=args.compare_labels[0] if args.compare_labels else dir_a.name,
            label_b=args.compare_labels[1] if args.compare_labels else dir_b.name,
            save_path=dir_a / f"{bench}_comparison.md",
        )
        print(comp_md, flush=True)
        return

    if args.run_dir:
        run_dir = Path(args.run_dir)
    else:
        runs_parent = Path(args.output_dir) / "run_multi_agent"
        candidates = sorted(
            [p for p in runs_parent.iterdir() if p.is_dir()],
            key=lambda p: p.stat().st_mtime,
        ) if runs_parent.exists() else []
        if not candidates:
            raise FileNotFoundError(f"No run directories found under {runs_parent}. Specify --run_dir.")
        run_dir = candidates[-1]

    rep = generate_generic_report(run_dir, benchmark=bench, jsonl_path=jsonl_path)
    print(format_generic_report_markdown(rep), flush=True)


def _add_prepare_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--benchmark", required=True, choices=["longvideobench", "lvbench"])
    p.add_argument("--data_dir", default="data/longvideo")
    p.add_argument("--video_dir", default="data/longvideo/videos")
    p.add_argument("--subtitle_dir", default="data/longvideo/subtitles")
    p.add_argument("--jsonl_path", default="data/longvideo/dataset_lenswalk.jsonl")
    p.add_argument("--meta_path", default="", help="Optional local lvb_val.json or video_info.meta.jsonl path.")
    p.add_argument("--lvb_repo", default=LVB_DEFAULT_REPO)
    p.add_argument("--lvb_duration_group", type=int, default=LVB_DEFAULT_DURATION_GROUP)
    p.add_argument("--lvbench_meta_repo", default=LVBENCH_META_REPO)
    p.add_argument("--lvbench_video_repo", default=LVBENCH_VIDEO_REPO)
    p.add_argument("--max_samples", type=int, default=50, help="Questions to select (0 or --full for all).")
    p.add_argument("--full", action="store_true", help="Select the entire split without subsampling.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--prefer_shared_videos", type=_str2bool, default=True)
    p.add_argument("--download_workers", type=int, default=3)
    p.add_argument("--skip_download", action="store_true")
    p.add_argument("--with_subtitles", type=_str2bool, default=False)
    p.add_argument("--include_missing_videos", type=_str2bool, default=False)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Automated LongVideoBench (long-val) & LVBench pipeline.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_prep = subparsers.add_parser("prepare", help="Download metadata/videos/subtitles and export JSONL.")
    _add_prepare_args(p_prep)

    p_run = subparsers.add_parser("run", help="Run Multi-Agent and/or Baseline inference.")
    p_run.add_argument("--benchmark", required=True, choices=["longvideobench", "lvbench"])
    p_run.add_argument("--video_dir", default="data/longvideo/videos")
    p_run.add_argument("--subtitle_dir", default="data/longvideo/subtitles")
    p_run.add_argument("--jsonl_path", default="data/longvideo/dataset_lenswalk.jsonl")
    _add_run_args(p_run)

    p_rep = subparsers.add_parser("report", help="Generate detailed breakdown & comparison reports.")
    p_rep.add_argument("--benchmark", required=True, choices=["longvideobench", "lvbench"])
    p_rep.add_argument("--run_dir", default="")
    p_rep.add_argument("--jsonl_path", default="")
    p_rep.add_argument("--output_dir", default="results")
    p_rep.add_argument("--compare_dirs", nargs=2, default=None)
    p_rep.add_argument("--compare_labels", nargs=2, default=None)

    p_all = subparsers.add_parser("all", help="Run prepare -> run -> report end-to-end.")
    _add_prepare_args(p_all)
    _add_run_args(p_all)
    return parser


def _finalize_run_reports(
    bench: str,
    ma_dir: Optional[Path],
    bl_dir: Optional[Path],
    jsonl_path: Path,
) -> None:
    if ma_dir and bl_dir:
        rep_ma = generate_generic_report(ma_dir, benchmark=bench, jsonl_path=jsonl_path)
        rep_bl = generate_generic_report(bl_dir, benchmark=bench, jsonl_path=jsonl_path)
        print(
            compare_runs(
                rep_ma,
                rep_bl,
                label_a="Multi-Agent",
                label_b="Baseline",
                save_path=ma_dir / f"{bench}_comparison.md",
            ),
            flush=True,
        )
        return
    target = ma_dir or bl_dir
    if target:
        print(
            format_generic_report_markdown(
                generate_generic_report(target, benchmark=bench, jsonl_path=jsonl_path)
            ),
            flush=True,
        )


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    bench = args.benchmark

    if args.command == "prepare":
        _cmd_prepare(args)
        return 0
    if args.command == "run":
        ma_dir, bl_dir = _cmd_run(args)
        _finalize_run_reports(bench, ma_dir, bl_dir, Path(args.jsonl_path))
        return 0
    if args.command == "report":
        _cmd_report(args)
        return 0
    if args.command == "all":
        jsonl_path = _cmd_prepare(args)
        ma_dir, bl_dir = _cmd_run(args)
        _finalize_run_reports(bench, ma_dir, bl_dir, jsonl_path)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
