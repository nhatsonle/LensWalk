"""End-to-end automated benchmark preparation, execution, and reporting for Video-MME."""
from __future__ import annotations

import argparse
import copy
import io
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

VIDEOMME_HF_REPO = "lmms-lab/Video-MME"
VIDEOMME_PARQUET_FILENAME = "videomme/test-00000-of-00001.parquet"
VIDEOMME_SUBTITLE_ZIP = "subtitle.zip"
VIDEOMME_CHUNK_COUNT = 20

ALL_DURATIONS = ("short", "medium", "long")
ALL_TASK_TYPES = (
    "Temporal Perception",
    "Spatial Perception",
    "Attribute Perception",
    "Action Recognition",
    "Object Recognition",
    "OCR Problems",
    "Counting Problem",
    "Information Synopsis",
    "Temporal Reasoning",
    "Spatial Reasoning",
    "Action Reasoning",
    "Object Reasoning",
)
ROUTE_ORDER = (
    "DIRECT_ANSWER",
    "GLOBAL_SCAN",
    "SINGLE_HYPOTHESIS",
    "MULTI_HYPOTHESIS",
    "PIXEL_EARLY_EXIT",
    "PIXEL_ZOOM",
    "PIXEL_COMPARE",
    "PIXEL_CROP",
    "PIXEL_MULTI_STEP",
    "VIDEOSEEK",
    "BASELINE",
    "UNKNOWN",
)


def _str2bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in {"1", "true", "yes", "y", "t"}:
        return True
    if s in {"0", "false", "no", "n", "f"}:
        return False
    raise argparse.ArgumentTypeError(f"Boolean value expected, got: {v}")


def _parse_csv_arg(value: str) -> List[str]:
    return [tok.strip() for tok in (value or "").split(",") if tok.strip()]


def _hf_resolve_url(filename: str) -> str:
    return f"https://huggingface.co/datasets/{VIDEOMME_HF_REPO}/resolve/main/{filename}"


def _hf_auth_headers() -> Dict[str, str]:
    headers = {"User-Agent": "LensWalk-VideoMME/1.0"}
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


class RemoteRangeFile(io.RawIOBase):
    """Seekable read-only file-like object backed by HTTP Range requests."""

    def __init__(self, url: str, timeout: int = 30, max_retries: int = 4) -> None:
        super().__init__()
        self.url = url
        self.timeout = timeout
        self.max_retries = max_retries
        self.headers = _hf_auth_headers()
        self.pos = 0

        req = urllib.request.Request(url, method="HEAD", headers=self.headers)
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            self.final_url = resp.geturl()
            content_len = resp.headers.get("Content-Length")
            if not content_len:
                raise RuntimeError(f"Missing Content-Length for remote file: {url}")
            self.size = int(content_len)
            accept_ranges = (resp.headers.get("Accept-Ranges") or "").lower()
            if accept_ranges and accept_ranges == "none":
                raise RuntimeError(f"Remote server does not support Range requests: {url}")

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            target = offset
        elif whence == io.SEEK_CUR:
            target = self.pos + offset
        elif whence == io.SEEK_END:
            target = self.size + offset
        else:
            raise ValueError(f"Unsupported whence={whence}")
        self.pos = max(0, min(self.size, int(target)))
        return self.pos

    def read(self, size: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        if size is None or size < 0:
            end = self.size - 1
        elif size == 0:
            return b""
        else:
            end = min(self.size - 1, self.pos + size - 1)

        delay = 1.0
        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries):
            req_headers = dict(self.headers)
            req_headers["Range"] = f"bytes={self.pos}-{end}"
            req = urllib.request.Request(self.final_url, headers=req_headers)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = resp.read()
                self.pos += len(data)
                return data
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_exc = exc
                if attempt == self.max_retries - 1:
                    break
                time.sleep(delay)
                delay *= 2.0
        raise RuntimeError(f"Range read failed at [{self.pos}-{end}] for {self.url}: {last_exc}") from last_exc

    def readinto(self, b) -> int:
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n


def load_videomme_rows(
    *,
    data_dir: Path,
    parquet_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Load Video-MME test metadata rows from a local parquet or HuggingFace."""
    if parquet_path is not None:
        local_parquet = Path(parquet_path)
        if not local_parquet.exists():
            raise FileNotFoundError(f"Parquet file not found: {local_parquet}")
    else:
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise RuntimeError(
                "huggingface_hub is required to download Video-MME metadata. Install via `pip install huggingface_hub`."
            ) from exc

        hf_cache = data_dir / "hf_cache"
        hf_cache.mkdir(parents=True, exist_ok=True)
        local_parquet = Path(
            hf_hub_download(
                repo_id=VIDEOMME_HF_REPO,
                filename=VIDEOMME_PARQUET_FILENAME,
                repo_type="dataset",
                local_dir=str(hf_cache),
            )
        )

    rows: Optional[List[Dict[str, Any]]] = None
    parquet_errors: List[str] = []

    try:
        import pandas as pd

        df = pd.read_parquet(local_parquet)
        rows = df.to_dict(orient="records")
    except Exception as exc:
        parquet_errors.append(f"pandas.read_parquet: {exc}")

    if rows is None:
        try:
            import pyarrow.parquet as pq

            rows = pq.read_table(local_parquet).to_pylist()
        except Exception as exc:
            parquet_errors.append(f"pyarrow.parquet: {exc}")

    if rows is None:
        try:
            from datasets import load_dataset

            ds = load_dataset(VIDEOMME_HF_REPO, "videomme", split="test")
            rows = [dict(r) for r in ds]
        except Exception as exc:
            parquet_errors.append(f"datasets.load_dataset: {exc}")

    if rows is None:
        joined = " | ".join(parquet_errors)
        raise RuntimeError(
            f"Unable to read Video-MME parquet ({local_parquet}). Install `pyarrow` (`pip install pyarrow`). Details: {joined}"
        )

    normalized: List[Dict[str, Any]] = []
    for r in rows:
        opts = r.get("options")
        if hasattr(opts, "tolist"):
            opts = opts.tolist()
        elif isinstance(opts, tuple):
            opts = list(opts)
        elif opts is None:
            opts = []
        else:
            opts = list(opts)

        item = dict(r)
        item["options"] = [str(o) for o in opts]
        item["duration"] = str(item.get("duration") or "").strip().lower()
        item["task_type"] = str(item.get("task_type") or "").strip()
        item["videoID"] = str(item.get("videoID") or "").strip()
        item["video_id"] = str(item.get("video_id") or "").strip()
        item["question_id"] = str(item.get("question_id") or "").strip()
        item["answer"] = str(item.get("answer") or "").strip()
        normalized.append(item)
    return normalized


def select_stratified_subset(
    rows: Sequence[Dict[str, Any]],
    *,
    durations: Sequence[str] = ("medium", "long"),
    task_types: Optional[Sequence[str]] = None,
    per_task: int = 10,
    max_samples: Optional[int] = None,
    seed: int = 42,
    prefer_shared_videos: bool = True,
) -> List[Dict[str, Any]]:
    """Select a deterministic subset balanced across ``task_type`` and ``duration``.

    When ``per_task <= 0``, returns all rows matching ``durations`` and ``task_types``
    (optionally capped by ``max_samples``). When ``prefer_shared_videos=True``,
    prioritizes candidate questions whose ``videoID`` has already been picked by
    another task so fewer unique video files need to be downloaded.
    """
    dur_filter = [d.strip().lower() for d in durations if d.strip()] or list(ALL_DURATIONS)
    dur_set = set(dur_filter)

    filtered = [r for r in rows if str(r.get("duration", "")).lower() in dur_set]
    if task_types:
        tt_set = {t.strip() for t in task_types if t.strip()}
        filtered = [r for r in filtered if str(r.get("task_type", "")) in tt_set]
        ordered_tasks = [t for t in task_types if t in {r.get("task_type") for r in filtered}]
    else:
        present = {str(r.get("task_type", "")) for r in filtered}
        ordered_tasks = [t for t in ALL_TASK_TYPES if t in present]
        for t in sorted(present):
            if t not in ordered_tasks:
                ordered_tasks.append(t)

    rng = random.Random(seed)
    if per_task <= 0:
        selected = list(filtered)
        if max_samples is not None and max_samples > 0 and len(selected) > max_samples:
            rng.shuffle(selected)
            selected = selected[:max_samples]
        selected.sort(key=lambda r: (str(r.get("video_id", "")), str(r.get("question_id", ""))))
        return selected

    by_task_dur: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in filtered:
        key = (str(r.get("task_type", "")), str(r.get("duration", "")).lower())
        by_task_dur[key].append(r)

    for bucket in by_task_dur.values():
        bucket.sort(key=lambda r: (str(r.get("videoID", "")), str(r.get("question_id", ""))))
        rng.shuffle(bucket)

    selected: List[Dict[str, Any]] = []
    selected_qids: set[str] = set()
    chosen_videos: Counter[str] = Counter()

    def _pick_from_bucket(bucket: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        candidates = [r for r in bucket if str(r.get("question_id")) not in selected_qids]
        if not candidates:
            return None
        if prefer_shared_videos and chosen_videos:
            # Prefer a video already selected so total video downloads stay compact.
            candidates.sort(key=lambda r: chosen_videos.get(str(r.get("videoID")), 0), reverse=True)
        picked = candidates[0]
        selected_qids.add(str(picked.get("question_id")))
        chosen_videos[str(picked.get("videoID"))] += 1
        return picked

    # Process rarer task buckets first when sharing videos; keep round-robin per duration.
    for task in ordered_tasks:
        task_picked: List[Dict[str, Any]] = []
        base_q, rem_q = divmod(per_task, len(dur_filter))
        rot = ordered_tasks.index(task) % len(dur_filter)
        dur_targets: Dict[str, int] = {}
        for idx, dur in enumerate(dur_filter):
            dur_targets[dur] = base_q + (1 if (idx - rot) % len(dur_filter) < rem_q else 0)

        for dur in dur_filter:
            bucket = by_task_dur.get((task, dur), [])
            for _ in range(dur_targets[dur]):
                row = _pick_from_bucket(bucket)
                if row is None:
                    break
                task_picked.append(row)

        # Fill any shortfall from remaining durations in the same task.
        while len(task_picked) < per_task:
            added = False
            for dur in dur_filter:
                if len(task_picked) >= per_task:
                    break
                row = _pick_from_bucket(by_task_dur.get((task, dur), []))
                if row is not None:
                    task_picked.append(row)
                    added = True
            if not added:
                break

        selected.extend(task_picked)

    if max_samples is not None and max_samples > 0 and len(selected) > max_samples:
        # Downsample evenly across tasks to honor max_samples.
        by_t: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in selected:
            by_t[str(r.get("task_type"))].append(r)
        trimmed: List[Dict[str, Any]] = []
        idx = 0
        while len(trimmed) < max_samples:
            progressed = False
            for task in ordered_tasks:
                lst = by_t.get(task, [])
                if idx < len(lst):
                    trimmed.append(lst[idx])
                    progressed = True
                    if len(trimmed) >= max_samples:
                        break
            if not progressed:
                break
            idx += 1
        selected = trimmed

    selected.sort(key=lambda r: (str(r.get("video_id", "")), str(r.get("question_id", ""))))
    return selected


def build_hf_chunk_index(
    cache_path: Path,
    chunks: Iterable[int] = range(1, VIDEOMME_CHUNK_COUNT + 1),
    *,
    force_refresh: bool = False,
) -> Dict[str, Dict[str, str]]:
    """Map ``videoID -> {chunk, member}`` by reading remote Zip central directories."""
    if cache_path.exists() and not force_refresh:
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data:
                return data
        except Exception:
            pass

    chunk_names = [f"videos_chunked_{i:02d}.zip" for i in chunks]
    index: Dict[str, Dict[str, str]] = {}

    def _scan_chunk(chunk_name: str) -> List[Tuple[str, str, str]]:
        rf = RemoteRangeFile(_hf_resolve_url(chunk_name))
        out: List[Tuple[str, str, str]] = []
        with zipfile.ZipFile(rf) as zf:
            for member in zf.namelist():
                if not member.lower().endswith(".mp4"):
                    continue
                vid = Path(member).stem
                out.append((vid, chunk_name, member))
        return out

    print(f"[Index] Inspecting remote zip central directories for {len(chunk_names)} chunks...", flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = {pool.submit(_scan_chunk, cn): cn for cn in chunk_names}
        for fut in as_completed(futs):
            cn = futs[fut]
            entries = fut.result()
            for vid, chunk_name, member in entries:
                index[vid] = {"chunk": chunk_name, "member": member}
            print(f"[Index] {cn}: {len(entries)} videos", flush=True)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(index, indent=2, sort_keys=True), encoding="utf-8")
    return index


def _extract_member_atomic(zf: zipfile.ZipFile, member: str, dest_path: Path) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    with zf.open(member, "r") as src, tmp_path.open("wb") as dst:
        shutil.copyfileobj(src, dst, length=1024 * 1024)
    tmp_path.replace(dest_path)


def download_videos(
    video_ids: Sequence[str],
    *,
    rows_by_vid: Dict[str, Dict[str, Any]],
    video_dir: Path,
    data_dir: Path,
    mode: str = "hf_stream",
    download_workers: int = 3,
    delete_zip_after_extract: bool = False,
) -> Dict[str, List[str]]:
    """Ensure ``<video_dir>/<videoID>.mp4`` exists for requested videos."""
    video_dir.mkdir(parents=True, exist_ok=True)
    unique_vids = list(dict.fromkeys(video_ids))
    already = [v for v in unique_vids if (video_dir / f"{v}.mp4").exists() and (video_dir / f"{v}.mp4").stat().st_size > 0]
    pending = [v for v in unique_vids if v not in set(already)]

    print(
        f"[Videos] Total unique={len(unique_vids)} | already present={len(already)} | to download={len(pending)} (mode={mode})",
        flush=True,
    )
    downloaded: List[str] = []
    failed: List[str] = []

    if not pending or mode == "none":
        return {"present": already, "downloaded": downloaded, "failed": pending if mode == "none" else failed}

    if mode in {"hf_stream", "hf_chunks"}:
        index = build_hf_chunk_index(data_dir / "hf_chunk_index.json")
        by_chunk: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        for vid in pending:
            entry = index.get(vid)
            if not entry:
                print(f"[Videos] WARNING: {vid} not found in HF chunk index.", flush=True)
                failed.append(vid)
                continue
            by_chunk[entry["chunk"]].append((vid, entry["member"]))

        if mode == "hf_stream":
            def _stream_chunk(chunk_name: str, items: List[Tuple[str, str]]) -> Tuple[List[str], List[str]]:
                ok_vids: List[str] = []
                bad_vids: List[str] = []
                try:
                    rf = io.BufferedReader(RemoteRangeFile(_hf_resolve_url(chunk_name)), buffer_size=4 * 1024 * 1024)
                    with zipfile.ZipFile(rf) as zf:
                        for vid, member in items:
                            dest = video_dir / f"{vid}.mp4"
                            try:
                                print(f"[Stream] {chunk_name} -> {vid}.mp4", flush=True)
                                _extract_member_atomic(zf, member, dest)
                                ok_vids.append(vid)
                            except Exception as exc:
                                print(f"[Stream ERROR] {vid}.mp4 from {chunk_name}: {type(exc).__name__}: {exc}", flush=True)
                                bad_vids.append(vid)
                except Exception as exc:
                    print(f"[Stream ERROR] Failed opening {chunk_name}: {type(exc).__name__}: {exc}", flush=True)
                    bad_vids.extend(vid for vid, _ in items if vid not in ok_vids)
                return ok_vids, bad_vids

            with ThreadPoolExecutor(max_workers=max(1, download_workers)) as pool:
                futs = [pool.submit(_stream_chunk, ch, items) for ch, items in sorted(by_chunk.items())]
                for fut in as_completed(futs):
                    ok_vids, bad_vids = fut.result()
                    downloaded.extend(ok_vids)
                    failed.extend(bad_vids)
        else:
            from huggingface_hub import hf_hub_download

            hf_cache = data_dir / "hf_cache"
            hf_cache.mkdir(parents=True, exist_ok=True)
            for chunk_name, items in sorted(by_chunk.items()):
                print(f"[Chunk Download] Fetching {chunk_name} for {len(items)} video(s)...", flush=True)
                zip_path = Path(
                    hf_hub_download(
                        repo_id=VIDEOMME_HF_REPO,
                        filename=chunk_name,
                        repo_type="dataset",
                        local_dir=str(hf_cache),
                    )
                )
                with zipfile.ZipFile(zip_path, "r") as zf:
                    for vid, member in items:
                        dest = video_dir / f"{vid}.mp4"
                        try:
                            _extract_member_atomic(zf, member, dest)
                            downloaded.append(vid)
                        except Exception as exc:
                            print(f"[Chunk ERROR] {vid}.mp4: {exc}", flush=True)
                            failed.append(vid)
                if delete_zip_after_extract and zip_path.exists():
                    zip_path.unlink()

    elif mode == "ytdlp":
        for vid in pending:
            row = rows_by_vid.get(vid, {})
            url = row.get("url") or f"https://www.youtube.com/watch?v={vid}"
            dest = video_dir / f"{vid}.mp4"
            cmd = [
                "yt-dlp",
                "-f",
                "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720][ext=mp4]/best[ext=mp4]",
                "--merge-output-format",
                "mp4",
                "-o",
                str(dest),
                url,
            ]
            print(f"[yt-dlp] {vid} <- {url}", flush=True)
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode == 0 and dest.exists() and dest.stat().st_size > 0:
                downloaded.append(vid)
            else:
                print(f"[yt-dlp ERROR] {vid}: {proc.stderr[-300:]}", flush=True)
                failed.append(vid)
    else:
        raise ValueError(f"Unsupported download_mode: {mode}")

    return {"present": already + downloaded, "downloaded": downloaded, "failed": failed}


def download_subtitles(
    video_ids: Sequence[str],
    *,
    subtitle_dir: Path,
    data_dir: Path,
) -> Dict[str, int]:
    """Download ``subtitle.zip`` from HuggingFace and extract matching ``.srt`` files."""
    subtitle_dir.mkdir(parents=True, exist_ok=True)
    unique_vids = set(video_ids)
    missing = {v for v in unique_vids if not (subtitle_dir / f"{v}.srt").exists()}
    if not missing:
        return {"extracted": 0, "present": len(unique_vids)}

    from huggingface_hub import hf_hub_download

    hf_cache = data_dir / "hf_cache"
    hf_cache.mkdir(parents=True, exist_ok=True)
    zip_path = Path(
        hf_hub_download(
            repo_id=VIDEOMME_HF_REPO,
            filename=VIDEOMME_SUBTITLE_ZIP,
            repo_type="dataset",
            local_dir=str(hf_cache),
        )
    )
    extracted = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        by_stem = {Path(name).stem: name for name in zf.namelist() if name.lower().endswith(".srt")}
        for vid in sorted(missing):
            member = by_stem.get(vid)
            if not member:
                continue
            _extract_member_atomic(zf, member, subtitle_dir / f"{vid}.srt")
            extracted += 1
    present = sum(1 for v in unique_vids if (subtitle_dir / f"{v}.srt").exists())
    print(f"[Subtitles] Extracted {extracted} new .srt file(s); present={present}/{len(unique_vids)}", flush=True)
    return {"extracted": extracted, "present": present}


def _probe_duration_safe(video_path: Path) -> Optional[float]:
    if not video_path.exists():
        return None
    try:
        from vcs.utils import probe_video_metadata

        _, _, dur = probe_video_metadata(str(video_path))
        return round(float(dur), 2) if dur > 0 else None
    except Exception:
        return None


def export_lenswalk_jsonl(
    rows: Sequence[Dict[str, Any]],
    *,
    jsonl_path: Path,
    video_dir: Path,
    subtitle_dir: Optional[Path] = None,
    include_missing_videos: bool = False,
) -> Dict[str, Any]:
    """Export Video-MME rows into LensWalk's JSONL schema."""
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    duration_cache: Dict[str, Optional[float]] = {}
    written = 0
    skipped_missing = 0

    with jsonl_path.open("w", encoding="utf-8") as f:
        for row in rows:
            vid_yt = str(row.get("videoID") or "").strip()
            if not vid_yt:
                continue
            mp4_path = video_dir / f"{vid_yt}.mp4"
            has_video = mp4_path.exists() and mp4_path.stat().st_size > 0
            if not has_video and not include_missing_videos:
                skipped_missing += 1
                continue

            if vid_yt not in duration_cache:
                duration_cache[vid_yt] = _probe_duration_safe(mp4_path) if has_video else None

            record: Dict[str, Any] = {
                "id": str(row.get("question_id") or f"{vid_yt}_{written}"),
                "video_id": str(row.get("video_id") or ""),
                "videoID": vid_yt,
                "video_path": f"{vid_yt}.mp4",
                # Keep Video-MME's string bucket ("short"/"medium"/"long") out of "duration"
                # because LensWalk inference runners parse "duration" as float seconds.
                "duration_group": str(row.get("duration") or "").lower(),
                "domain": str(row.get("domain") or ""),
                "sub_category": str(row.get("sub_category") or ""),
                "task_type": str(row.get("task_type") or ""),
                "url": str(row.get("url") or ""),
                "question": str(row.get("question") or ""),
                "options": list(row.get("options") or []),
                "answer": str(row.get("answer") or "").strip(),
                "question_type": "multiple-choice",
            }
            if duration_cache[vid_yt] is not None:
                record["duration"] = duration_cache[vid_yt]
            if subtitle_dir is not None and (subtitle_dir / f"{vid_yt}.srt").exists():
                record["subtitle_path"] = f"{vid_yt}.srt"

            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1

    print(
        f"[Export] Wrote {written} question(s) to {jsonl_path}"
        + (f" (skipped {skipped_missing} with missing video)" if skipped_missing else ""),
        flush=True,
    )
    return {"jsonl_path": str(jsonl_path), "written": written, "skipped_missing": skipped_missing}


def _build_subprocess_env() -> Dict[str, str]:
    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    repo_str = str(REPO_ROOT)
    if repo_str not in existing_pp.split(os.pathsep):
        env["PYTHONPATH"] = f"{repo_str}{os.pathsep}{existing_pp}".rstrip(os.pathsep)

    # Mirror OPENAI_API_BASE <-> OPENAI_BASE_URL for both LiteLLM and OpenAI SDK runners.
    if env.get("OPENAI_API_BASE") and not env.get("OPENAI_BASE_URL"):
        env["OPENAI_BASE_URL"] = env["OPENAI_API_BASE"]
    elif env.get("OPENAI_BASE_URL") and not env.get("OPENAI_API_BASE"):
        env["OPENAI_API_BASE"] = env["OPENAI_BASE_URL"]

    if env.get("OPENAI_API_KEY") and not env.get("TOOL_OPENAI_API_KEY"):
        env["TOOL_OPENAI_API_KEY"] = env["OPENAI_API_KEY"]
    if env.get("OPENAI_BASE_URL") and not env.get("TOOL_OPENAI_BASE_URL"):
        env["TOOL_OPENAI_BASE_URL"] = env["OPENAI_BASE_URL"]
    if env.get("OPENAI_API_BASE") and not env.get("TOOL_OPENAI_API_BASE"):
        env["TOOL_OPENAI_API_BASE"] = env["OPENAI_API_BASE"]
    return env


def _snapshot_subdirs(parent: Path) -> set[Path]:
    if not parent.exists():
        return set()
    return {p.resolve() for p in parent.iterdir() if p.is_dir()}


def _detect_new_run_dir(parent: Path, before: set[Path]) -> Path:
    if not parent.exists():
        raise FileNotFoundError(f"Expected output directory was not created: {parent}")
    after = {p.resolve() for p in parent.iterdir() if p.is_dir()}
    diff = sorted(after - before, key=lambda p: p.stat().st_mtime)
    if diff:
        candidate = diff[-1]
    else:
        all_dirs = sorted(after, key=lambda p: p.stat().st_mtime)
        if not all_dirs:
            raise FileNotFoundError(f"No run directories found under: {parent}")
        candidate = all_dirs[-1]
    if not (candidate / "all_conversations.jsonl").exists():
        nested = sorted(
            candidate.rglob("all_conversations.jsonl"),
            key=lambda p: p.stat().st_mtime,
        )
        if nested:
            return nested[-1].parent
    return candidate


def build_mode_command(args: argparse.Namespace, which: str) -> List[str]:
    """Build the subprocess command for ``multi_agent`` or ``baseline`` inference."""
    jsonl_path = Path(args.jsonl_path).resolve()
    video_dir = Path(args.video_dir).resolve()
    subtitle_dir = Path(args.subtitle_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    custom_name = args.custom_name or "videomme"

    if which == "multi_agent":
        cmd: List[str] = [
            sys.executable,
            "-u",
            str(REPO_ROOT / "eval" / "infer_bench_multi_agent.py"),
            "--tool_config",
            str(args.tool_config),
            "--bench_name",
            str(jsonl_path),
            "--video_root",
            str(video_dir),
            "--subtitle_root",
            str(subtitle_dir),
            "--use_subtitle",
            str(bool(args.use_subtitle)),
            "--model_name_or_path",
            str(args.model_name_or_path),
            "--llm_backend",
            str(args.llm_backend),
            "--total_frame_budget",
            str(args.total_frame_budget),
            "--overview_frames",
            str(args.overview_frames),
            "--verify_reserve_frames",
            str(args.verify_reserve_frames),
            "--min_actor_frames",
            str(args.min_actor_frames),
            "--max_actor_turns",
            str(args.max_actor_turns),
            "--max_replans",
            str(args.max_replans),
            "--conditional_overview",
            str(bool(args.conditional_overview)),
            "--subject_registry",
            str(bool(args.subject_registry)),
            "--tool_call_strict_schema",
            str(bool(args.tool_call_strict_schema)),
            "--workers",
            str(args.workers),
            "--max_actor_workers",
            str(args.max_actor_workers),
            "--data_start",
            str(args.data_start),
            "--data_end",
            str(args.data_end),
            "--output_dir",
            str(output_dir),
            "--custom_name",
            f"{custom_name}_ma" if args.mode == "both" else custom_name,
        ]
        if getattr(args, "actor_model", ""):
            cmd.extend(["--actor_model", str(args.actor_model)])
        if getattr(args, "mllm_backend", ""):
            cmd.extend(["--mllm_backend", str(args.mllm_backend)])
        if getattr(args, "resume", False) and getattr(args, "resume_log_path", ""):
            cmd.extend(["--resume", "True", "--resume_log_path", str(args.resume_log_path)])
        for flag in (
            "enable_routing",
            "enable_parallel_actors",
            "enable_dynamic_focus",
            "enable_stitched_verify",
            "enable_auto_stitched_verify",
            "enable_overview_cache",
        ):
            if hasattr(args, flag):
                cmd.extend([f"--{flag}", str(bool(getattr(args, flag)))])
        if getattr(args, "verbose", False):
            cmd.append("--verbose")
        return cmd

    if which == "uniform":
        cmd = [
            sys.executable,
            "-u",
            str(REPO_ROOT / "eval" / "infer_uniform_baseline.py"),
            "--bench_name",
            str(jsonl_path),
            "--video_root",
            str(video_dir),
            "--subtitle_root",
            str(subtitle_dir),
            "--use_subtitle",
            str(bool(args.use_subtitle)),
            "--model_name_or_path",
            str(args.model_name_or_path),
            "--llm_backend",
            str(args.llm_backend),
            "--num_frames",
            str(getattr(args, "uniform_frames", 64)),
            "--max_edge_length",
            str(getattr(args, "uniform_max_edge", 320)),
            "--data_start",
            str(args.data_start),
            "--data_end",
            str(args.data_end),
            "--workers",
            str(args.workers),
            "--output_dir",
            str(output_dir),
            "--custom_name",
            f"{custom_name}_uniform" if args.mode in {"both", "all"} else custom_name,
        ]
        if getattr(args, "resume", False) and getattr(args, "resume_log_path", ""):
            cmd.extend(["--resume", "True", "--resume_log_path", str(args.resume_log_path)])
        if getattr(args, "verbose", False):
            cmd.append("--verbose")
        return cmd

    if which == "videoseek":
        cmd = [
            sys.executable,
            "-u",
            str(REPO_ROOT / "eval" / "infer_videoseek_baseline.py"),
            "--tool_config",
            str(getattr(args, "videoseek_tool_config", "tool_configs/videoseek.yaml")),
            "--bench_name",
            str(jsonl_path),
            "--video_root",
            str(video_dir),
            "--subtitle_root",
            str(subtitle_dir),
            "--use_subtitle",
            str(bool(args.use_subtitle)),
            "--model_name_or_path",
            str(args.model_name_or_path),
            "--llm_backend",
            str(args.llm_backend),
            "--alpha",
            str(getattr(args, "videoseek_alpha", 2)),
            "--max_turns",
            str(getattr(args, "videoseek_max_turns", 10)),
            "--tool_call_strict_schema",
            str(bool(args.tool_call_strict_schema)),
            "--data_start",
            str(args.data_start),
            "--data_end",
            str(args.data_end),
            "--workers",
            str(args.workers),
            "--output_dir",
            str(output_dir),
            "--custom_name",
            f"{custom_name}_videoseek" if args.mode in {"both", "all"} else custom_name,
        ]
        if getattr(args, "mllm_backend", ""):
            cmd.extend(["--mllm_backend", str(args.mllm_backend)])
        if getattr(args, "resume", False) and getattr(args, "resume_log_path", ""):
            cmd.extend(["--resume", "True", "--resume_log_path", str(args.resume_log_path)])
        if getattr(args, "verbose", False):
            cmd.append("--verbose")
        return cmd

    if which == "pixel_agent":
        cmd = [
            sys.executable,
            "-u",
            str(REPO_ROOT / "eval" / "infer_pixel_agent.py"),
            "--bench_name",
            str(jsonl_path),
            "--video_root",
            str(video_dir),
            "--subtitle_root",
            str(subtitle_dir),
            "--use_subtitle",
            str(bool(args.use_subtitle)),
            "--model_name_or_path",
            str(args.model_name_or_path),
            "--llm_backend",
            str(args.llm_backend),
            "--total_frame_budget",
            str(getattr(args, "pixel_total_budget", 96)),
            "--coarse_frames",
            str(getattr(args, "pixel_coarse_frames", 48)),
            "--max_agent_turns",
            str(getattr(args, "pixel_max_turns", 3)),
            "--margin_threshold",
            str(getattr(args, "pixel_margin_threshold", 0.75)),
            "--context_anchors",
            str(getattr(args, "pixel_context_anchors", 4)),
            "--data_start",
            str(args.data_start),
            "--data_end",
            str(args.data_end),
            "--workers",
            str(args.workers),
            "--output_dir",
            str(output_dir),
            "--custom_name",
            f"{custom_name}_pixel" if args.mode in {"both", "all"} else custom_name,
        ]
        for flag in (
            "enable_logprob_gate",
            "enable_contrastive_prompt",
            "enable_high_res",
            "enable_spatial_crop",
            "enable_confidence_fusion",
            "enable_cross_question_memory",
            "enable_hybrid_context",
        ):
            if hasattr(args, flag):
                cmd.extend([f"--{flag}", str(bool(getattr(args, flag)))])
        if getattr(args, "resume", False) and getattr(args, "resume_log_path", ""):
            cmd.extend(["--resume", "True", "--resume_log_path", str(args.resume_log_path)])
        if getattr(args, "verbose", False):
            cmd.append("--verbose")
        return cmd

    if which == "baseline":
        return [
            sys.executable,
            "-u",
            str(REPO_ROOT / "eval" / "infer_bench_summ_vcs.py"),
            "--tool_config",
            str(args.baseline_tool_config),
            "--bench_name",
            str(jsonl_path),
            "--video_root",
            str(video_dir),
            "--subtitle_root",
            str(subtitle_dir),
            "--use_subtitle",
            str(bool(args.use_subtitle)),
            "--model_name_or_path",
            str(args.model_name_or_path),
            "--max_turns",
            str(args.baseline_max_turns),
            "--limit_scan_calls",
            str(bool(args.baseline_limit_scan_calls)),
            "--max_scan_calls",
            "1",
            "--subject_registry",
            str(bool(args.subject_registry)),
            "--tool_call_strict_schema",
            str(bool(args.tool_call_strict_schema)),
            "--batch_size",
            str(max(1, int(args.workers))),
            "--workers",
            str(args.workers),
            "--data_start",
            str(args.data_start),
            "--data_end",
            str(args.data_end),
            "--custom_name",
            f"{custom_name}_baseline" if args.mode == "both" else custom_name,
        ]

    raise ValueError(f"Unsupported run mode: {which}")


def partition_jsonl_by_video_batches(
    jsonl_path: Path,
    data_start: int,
    data_end: int,
    max_videos_per_batch: int,
) -> List[Tuple[int, int, List[str], List[str]]]:
    """Split JSONL row indices ``[data_start, data_end)`` into video-grouped batches.

    Never splits consecutive questions belonging to the same video across batches.
    Returns list of ``(b_start, b_end, batch_video_ids, batch_rel_paths)``.
    """
    rows: List[Dict[str, Any]] = []
    with Path(jsonl_path).open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    if not rows:
        return []

    start = max(0, int(data_start))
    end = len(rows) if int(data_end) <= 0 else min(len(rows), int(data_end))
    if start >= end:
        return []

    cap = max(1, int(max_videos_per_batch))
    # Group contiguous runs sharing the same video so same-video QA stay together.
    groups: List[Tuple[int, int, str, str]] = []
    idx = start
    while idx < end:
        row = rows[idx]
        rel = str(row.get("video_path") or "").strip()
        vid = str(row.get("videoID") or (Path(rel).stem if rel else row.get("video_id") or "")).strip()
        if not rel:
            rel = f"{vid}.mp4"
        g_end = idx + 1
        while g_end < end:
            r2 = rows[g_end]
            rel2 = str(r2.get("video_path") or "").strip()
            vid2 = str(r2.get("videoID") or (Path(rel2).stem if rel2 else r2.get("video_id") or "")).strip()
            if vid2 != vid:
                break
            g_end += 1
        groups.append((idx, g_end, vid, rel))
        idx = g_end

    batches: List[Tuple[int, int, List[str], List[str]]] = []
    cur_start: Optional[int] = None
    cur_end: int = start
    cur_vids: List[str] = []
    cur_rels: List[str] = []
    cur_vid_set: set[str] = set()
    for g_start, g_end, vid, rel in groups:
        if cur_start is not None and vid not in cur_vid_set and len(cur_vid_set) >= cap:
            batches.append((cur_start, cur_end, cur_vids, cur_rels))
            cur_start = None
            cur_vids = []
            cur_rels = []
            cur_vid_set = set()
        if cur_start is None:
            cur_start = g_start
        cur_end = g_end
        if vid not in cur_vid_set:
            cur_vid_set.add(vid)
            cur_vids.append(vid)
            cur_rels.append(rel)
    if cur_start is not None:
        batches.append((cur_start, cur_end, cur_vids, cur_rels))
    return batches


def _run_single_mode_once(args: argparse.Namespace, which: str, env: Dict[str, str]) -> Path:
    output_dir = Path(args.output_dir).resolve()
    cmd = build_mode_command(args, which)

    if which == "multi_agent":
        runs_parent = output_dir / "run_multi_agent"
        before = _snapshot_subdirs(runs_parent)
        print(f"[Run: multi_agent] {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=True)
        if args.resume and args.resume_log_path:
            return Path(args.resume_log_path).resolve()
        return _detect_new_run_dir(runs_parent, before)

    if which == "baseline":
        runs_parent = REPO_ROOT / "results" / "run_lods"
        before = _snapshot_subdirs(runs_parent)
        print(f"[Run: baseline] {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=True)
        return _detect_new_run_dir(runs_parent, before)

    if which in {"uniform", "videoseek", "pixel_agent"}:
        runs_parent = output_dir / f"run_{which}"
        before = _snapshot_subdirs(runs_parent)
        print(f"[Run: {which}] {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=True)
        if args.resume and args.resume_log_path:
            return Path(args.resume_log_path).resolve()
        return _detect_new_run_dir(runs_parent, before)

    raise ValueError(f"Unsupported run mode: {which}")


def run_single_mode(args: argparse.Namespace, which: str) -> Path:
    """Invoke a runner mode, optionally streaming/inferring/deleting videos in disk-safe batches."""
    env = _build_subprocess_env()
    if getattr(args, "mllm_backend", ""):
        env["MLLM_BACKEND"] = args.mllm_backend
    elif not env.get("MLLM_BACKEND"):
        env["MLLM_BACKEND"] = args.model_name_or_path
    if getattr(args, "llm_backend", "auto") != "auto":
        env["LENSWALK_LLM_BACKEND"] = str(args.llm_backend)

    batch_videos = int(getattr(args, "batch_videos", 0) or 0)
    if (
        batch_videos > 0
        and which in {"pixel_agent", "uniform", "videoseek", "multi_agent"}
        and not getattr(args, "benchmark", "")
    ):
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
            return _run_single_mode_once(args, which, env)

        run_dir: Optional[Path] = (
            Path(args.resume_log_path).resolve()
            if (getattr(args, "resume", False) and getattr(args, "resume_log_path", ""))
            else None
        )
        print(
            f"[Batched Run: {which}] {len(batches)} batch(es) (max {batch_videos} unique videos/batch, delete_after={delete_after})",
            flush=True,
        )
        for bi, (b_start, b_end, batch_vids, batch_rels) in enumerate(batches, start=1):
            print(
                f"[Batch {bi}/{len(batches)}] QA [{b_start}:{b_end}) | {len(batch_vids)} unique videos -> streaming download...",
                flush=True,
            )
            download_videos(
                batch_vids,
                rows_by_vid={},
                video_dir=video_dir,
                data_dir=data_dir,
                mode="hf_stream",
                download_workers=dl_workers,
            )
            batch_args = copy.copy(args)
            batch_args.data_start = b_start
            batch_args.data_end = b_end
            batch_args.batch_videos = 0
            if run_dir is not None:
                batch_args.resume = True
                batch_args.resume_log_path = str(run_dir)
            run_dir = _run_single_mode_once(batch_args, which, env)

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

    return _run_single_mode_once(args, which, env)


def _load_meta_lookup(
    jsonl_path: Optional[Path],
) -> Tuple[Dict[str, Dict[str, Any]], Dict[int, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    by_id: Dict[str, Dict[str, Any]] = {}
    by_idx: Dict[int, Dict[str, Any]] = {}
    by_q: Dict[str, Dict[str, Any]] = {}
    if not jsonl_path or not jsonl_path.exists():
        return by_id, by_idx, by_q
    with jsonl_path.open("r", encoding="utf-8") as f:
        idx = 0
        for line in f:
            s = line.strip()
            if not s:
                continue
            row = json.loads(s)
            by_idx[idx] = row
            if row.get("id") is not None:
                by_id[str(row["id"])] = row
            q_txt = str(row.get("question") or "").strip()
            if q_txt:
                by_q[q_txt] = row
            idx += 1
    return by_id, by_idx, by_q


def _load_baseline_tool_frames(run_dir: Path) -> Dict[str, int]:
    """Best-effort extraction of sampled frames per session from ``all_tool_calls.jsonl``."""
    tc_path = run_dir / "all_tool_calls.jsonl"
    if not tc_path.exists():
        return {}
    frames_by_sid: Dict[str, int] = defaultdict(int)
    with tc_path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                row = json.loads(s)
            except Exception:
                continue
            sid = row.get("session_id", row.get("index"))
            if sid is None:
                continue
            frames = row.get("frames_used")
            if frames is None:
                res = row.get("result")
                if isinstance(res, dict):
                    frames = (res.get("used_budget") or {}).get("sampled_frames_count")
            if frames is not None:
                try:
                    frames_by_sid[str(sid)] += int(frames)
                except Exception:
                    pass
    return dict(frames_by_sid)


def _aggregate_group(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(records)
    if n == 0:
        return {
            "count": 0,
            "accuracy": 0.0,
            "avg_total_frames": 0.0,
            "avg_elapsed_sec": 0.0,
            "routes": {},
        }
    route_counts = Counter(r["route"] for r in records)
    return {
        "count": n,
        "accuracy": round(sum(r["score"] for r in records) / n * 100.0, 2),
        "avg_total_frames": round(sum(r["total_frames"] for r in records) / n, 2),
        "avg_elapsed_sec": round(sum(r["elapsed_sec"] for r in records) / n, 2),
        "routes": dict(route_counts),
    }


def generate_report(
    run_dir: Path,
    *,
    jsonl_path: Optional[Path] = None,
    save_files: bool = True,
) -> Dict[str, Any]:
    """Compute overall, per-duration, per-task, and per-route Video-MME metrics."""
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

        dur_group = str(meta.get("duration_group") or rec.get("duration_group") or "unknown").lower()
        task_type = str(meta.get("task_type") or rec.get("task_type") or "unknown")
        domain = str(meta.get("domain") or rec.get("domain") or "unknown")

        enriched.append(
            {
                "index": idx,
                "id": str(qid if qid is not None else meta.get("id", idx)),
                "duration_group": dur_group,
                "task_type": task_type,
                "domain": domain,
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
    by_route_raw: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in enriched:
        by_dur_raw[r["duration_group"]].append(r)
        by_task_raw[r["task_type"]].append(r)
        by_route_raw[r["route"]].append(r)

    dur_keys = [d for d in ALL_DURATIONS if d in by_dur_raw] + sorted(d for d in by_dur_raw if d not in ALL_DURATIONS)
    by_duration = {k: _aggregate_group(by_dur_raw[k]) for k in dur_keys}

    task_keys = [t for t in ALL_TASK_TYPES if t in by_task_raw] + sorted(t for t in by_task_raw if t not in ALL_TASK_TYPES)
    by_task_type = {k: _aggregate_group(by_task_raw[k]) for k in task_keys}

    route_keys = [rt for rt in ROUTE_ORDER if rt in by_route_raw] + sorted(rt for rt in by_route_raw if rt not in ROUTE_ORDER)
    by_route = {k: _aggregate_group(by_route_raw[k]) for k in route_keys}

    report = {
        "overall": overall,
        "by_duration": by_duration,
        "by_task_type": by_task_type,
        "by_route": by_route,
    }

    if save_files:
        (run_dir / "videomme_detailed_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        (run_dir / "videomme_detailed_report.md").write_text(
            format_report_markdown(report),
            encoding="utf-8",
        )
    return report


def format_report_markdown(report: Dict[str, Any]) -> str:
    """Format a Video-MME report dictionary into Markdown tables."""
    ov = report["overall"]
    lines = [
        "# Video-MME Benchmark Report",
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
        "## By Duration Group",
        "",
        "| Duration | Count | Accuracy (%) | Avg Frames | Routes |",
        "| :--- | ---: | ---: | ---: | :--- |",
    ]
    for k, stats in report["by_duration"].items():
        rt_str = ", ".join(f"{rk}:{rv}" for rk, rv in sorted(stats["routes"].items()))
        lines.append(
            f"| {k} | {stats['count']} | {stats['accuracy']:.2f} | {stats['avg_total_frames']:.2f} | {rt_str} |"
        )

    lines.extend(
        [
            "",
            "## By Task Type",
            "",
            "| Task Type | Count | Accuracy (%) | Avg Frames | Routes |",
            "| :--- | ---: | ---: | ---: | :--- |",
        ]
    )
    for k, stats in report["by_task_type"].items():
        rt_str = ", ".join(f"{rk}:{rv}" for rk, rv in sorted(stats["routes"].items()))
        lines.append(
            f"| {k} | {stats['count']} | {stats['accuracy']:.2f} | {stats['avg_total_frames']:.2f} | {rt_str} |"
        )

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
            f"| {k} | {stats['count']} | {stats['accuracy']:.2f} | "
            f"{stats['avg_total_frames']:.2f} | {stats['avg_elapsed_sec']:.2f} |"
        )
    lines.append("")
    return "\n".join(lines)


def compare_runs(
    report_a: Dict[str, Any],
    report_b: Dict[str, Any],
    *,
    label_a: str = "Multi-Agent",
    label_b: str = "Baseline",
    save_path: Optional[Path] = None,
) -> str:
    """Create a side-by-side Markdown comparison between two Video-MME reports."""
    ov_a = report_a["overall"]
    ov_b = report_b["overall"]
    acc_diff = round(ov_a["accuracy"] - ov_b["accuracy"], 2)
    frm_diff = round(ov_a["avg_total_frames"] - ov_b["avg_total_frames"], 2)

    lines = [
        f"# Video-MME Comparison: {label_a} vs {label_b}",
        "",
        "| Metric | " + f"{label_a} | {label_b} | Delta ({label_a} - {label_b}) |",
        "| :--- | ---: | ---: | ---: |",
        f"| Items | {ov_a['total_items']} | {ov_b['total_items']} | {ov_a['total_items'] - ov_b['total_items']:+d} |",
        f"| Accuracy (%) | {ov_a['accuracy']:.2f} | {ov_b['accuracy']:.2f} | {acc_diff:+.2f} |",
        f"| Avg Frames | {ov_a['avg_total_frames']:.2f} | {ov_b['avg_total_frames']:.2f} | {frm_diff:+.2f} |",
        f"| Avg Elapsed (s) | {ov_a['avg_elapsed_sec']:.2f} | {ov_b['avg_elapsed_sec']:.2f} | {ov_a['avg_elapsed_sec'] - ov_b['avg_elapsed_sec']:+.2f} |",
        "",
        "## Accuracy by Duration Group (%)",
        "",
        f"| Duration | {label_a} (%) | {label_b} (%) | Delta |",
        "| :--- | ---: | ---: | ---: |",
    ]
    all_durs = list(dict.fromkeys(list(report_a["by_duration"].keys()) + list(report_b["by_duration"].keys())))
    for dur in all_durs:
        sa = report_a["by_duration"].get(dur, {"accuracy": 0.0})
        sb = report_b["by_duration"].get(dur, {"accuracy": 0.0})
        lines.append(
            f"| {dur} | {sa['accuracy']:.2f} | {sb['accuracy']:.2f} | {sa['accuracy'] - sb['accuracy']:+.2f} |"
        )

    lines.extend(
        [
            "",
            "## Accuracy by Task Type (%)",
            "",
            f"| Task Type | {label_a} (%) | {label_b} (%) | Delta |",
            "| :--- | ---: | ---: | ---: |",
        ]
    )
    all_tasks = list(dict.fromkeys(list(report_a["by_task_type"].keys()) + list(report_b["by_task_type"].keys())))
    for t in all_tasks:
        sa = report_a["by_task_type"].get(t, {"accuracy": 0.0})
        sb = report_b["by_task_type"].get(t, {"accuracy": 0.0})
        lines.append(
            f"| {t} | {sa['accuracy']:.2f} | {sb['accuracy']:.2f} | {sa['accuracy'] - sb['accuracy']:+.2f} |"
        )
    lines.append("")
    md = "\n".join(lines)
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(md, encoding="utf-8")
    return md


def _cmd_prepare(args: argparse.Namespace) -> Path:
    data_dir = Path(args.data_dir)
    video_dir = Path(args.video_dir)
    subtitle_dir = Path(args.subtitle_dir)
    jsonl_path = Path(args.jsonl_path)

    rows = load_videomme_rows(
        data_dir=data_dir,
        parquet_path=Path(args.parquet_path) if args.parquet_path else None,
    )
    if args.only_existing_videos:
        existing_vids = {p.stem for p in video_dir.glob("*.mp4") if p.stat().st_size > 0}
        rows = [r for r in rows if r["videoID"] in existing_vids]

    durations = _parse_csv_arg(args.durations) or list(ALL_DURATIONS)
    task_types = _parse_csv_arg(args.task_types) or None
    per_task = 0 if args.full else int(args.per_task)

    subset = select_stratified_subset(
        rows,
        durations=durations,
        task_types=task_types,
        per_task=per_task,
        max_samples=args.max_samples if args.max_samples and args.max_samples > 0 else None,
        seed=args.seed,
        prefer_shared_videos=bool(args.prefer_shared_videos),
    )

    unique_vids = list(dict.fromkeys(r["videoID"] for r in subset if r.get("videoID")))
    print(
        f"[Prepare] Selected {len(subset)} question(s) spanning {len(unique_vids)} unique video(s) "
        f"(durations={durations}, per_task={per_task or 'ALL'}).",
        flush=True,
    )

    rows_by_vid = {r["videoID"]: r for r in subset}
    download_videos(
        unique_vids,
        rows_by_vid=rows_by_vid,
        video_dir=video_dir,
        data_dir=data_dir,
        mode=args.download_mode,
        download_workers=args.download_workers,
        delete_zip_after_extract=bool(args.delete_zip_after_extract),
    )
    if args.with_subtitles or getattr(args, "use_subtitle", False):
        download_subtitles(unique_vids, subtitle_dir=subtitle_dir, data_dir=data_dir)

    export_lenswalk_jsonl(
        subset,
        jsonl_path=jsonl_path,
        video_dir=video_dir,
        subtitle_dir=subtitle_dir if (args.with_subtitles or getattr(args, "use_subtitle", False)) else None,
        include_missing_videos=bool(args.include_missing_videos),
    )
    return jsonl_path


def _cmd_run(args: argparse.Namespace) -> Tuple[Optional[Path], Optional[Path]]:
    ma_dir: Optional[Path] = None
    bl_dir: Optional[Path] = None
    extra_dirs: List[Path] = []
    if args.mode in {"uniform", "all"}:
        extra_dirs.append(run_single_mode(args, "uniform"))
    if args.mode in {"videoseek", "all"}:
        extra_dirs.append(run_single_mode(args, "videoseek"))
    if args.mode in {"pixel_agent", "all"}:
        extra_dirs.append(run_single_mode(args, "pixel_agent"))
    if args.mode in {"multi_agent", "both", "all"}:
        ma_dir = run_single_mode(args, "multi_agent")
    if args.mode in {"baseline", "both", "all"}:
        bl_dir = run_single_mode(args, "baseline")
    if ma_dir is None and bl_dir is None and extra_dirs:
        return extra_dirs[0], None
    return ma_dir, bl_dir


def _cmd_report(args: argparse.Namespace) -> None:
    jsonl_path = Path(args.jsonl_path) if args.jsonl_path else None
    if args.compare_dirs and len(args.compare_dirs) == 2:
        dir_a, dir_b = Path(args.compare_dirs[0]), Path(args.compare_dirs[1])
        rep_a = generate_report(dir_a, jsonl_path=jsonl_path)
        rep_b = generate_report(dir_b, jsonl_path=jsonl_path)
        comp_md = compare_runs(
            rep_a,
            rep_b,
            label_a=args.compare_labels[0] if args.compare_labels else dir_a.name,
            label_b=args.compare_labels[1] if args.compare_labels else dir_b.name,
            save_path=dir_a / "videomme_comparison.md",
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

    rep = generate_report(run_dir, jsonl_path=jsonl_path)
    print(format_report_markdown(rep), flush=True)


def _add_prepare_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--data_dir", default="data/videomme", help="Base directory for Video-MME cache and JSONL.")
    p.add_argument("--video_dir", default="data/videomme/videos", help="Directory storing <videoID>.mp4 files.")
    p.add_argument("--subtitle_dir", default="data/videomme/subtitles", help="Directory storing <videoID>.srt files.")
    p.add_argument("--jsonl_path", default="data/videomme/videomme_lenswalk.jsonl", help="Output LensWalk JSONL path.")
    p.add_argument("--parquet_path", default="", help="Optional local Video-MME parquet file.")
    p.add_argument("--durations", default="medium,long", help="Comma-separated durations from short,medium,long.")
    p.add_argument("--task_types", default="", help="Optional comma-separated Video-MME task_type filter.")
    p.add_argument("--per_task", type=int, default=10, help="Questions per task_type (0 or --full for all).")
    p.add_argument("--full", action="store_true", help="Include all matching rows without sampling.")
    p.add_argument("--max_samples", type=int, default=0, help="Optional global cap on selected questions.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--prefer_shared_videos", type=_str2bool, default=True)
    p.add_argument("--only_existing_videos", action="store_true")
    p.add_argument(
        "--download_mode",
        default="hf_stream",
        choices=["hf_stream", "hf_chunks", "ytdlp", "none"],
        help="hf_stream extracts only needed videos via HTTP Range without downloading full zip chunks.",
    )
    p.add_argument("--download_workers", type=int, default=3)
    p.add_argument("--delete_zip_after_extract", type=_str2bool, default=False)
    p.add_argument("--with_subtitles", type=_str2bool, default=False)
    p.add_argument("--include_missing_videos", type=_str2bool, default=False)


def _add_run_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--mode", default="multi_agent", choices=["multi_agent", "baseline", "uniform", "videoseek", "pixel_agent", "both", "all"])
    p.add_argument("--tool_config", default="tool_configs/vcs_multi_agent.yaml")
    p.add_argument("--baseline_tool_config", default="tool_configs/vcs_standard.yaml")
    p.add_argument("--videoseek_tool_config", default="tool_configs/videoseek.yaml")
    p.add_argument("--model_name_or_path", default="gpt-5")
    p.add_argument("--actor_model", default="")
    p.add_argument("--mllm_backend", default="")
    p.add_argument("--llm_backend", default="auto", choices=["auto", "litellm", "openai"])
    p.add_argument("--total_frame_budget", type=int, default=192)
    p.add_argument("--overview_frames", type=int, default=64)
    p.add_argument("--verify_reserve_frames", type=int, default=32)
    p.add_argument("--min_actor_frames", type=int, default=16)
    p.add_argument("--max_actor_turns", type=int, default=3)
    p.add_argument("--max_replans", type=int, default=1)
    p.add_argument("--conditional_overview", type=_str2bool, default=True)
    p.add_argument("--subject_registry", type=_str2bool, default=False)
    p.add_argument("--use_subtitle", type=_str2bool, default=False)
    p.add_argument("--tool_call_strict_schema", type=_str2bool, default=True)
    p.add_argument("--enable_routing", type=_str2bool, default=True)
    p.add_argument("--enable_parallel_actors", type=_str2bool, default=True)
    p.add_argument("--enable_dynamic_focus", type=_str2bool, default=True)
    p.add_argument("--enable_stitched_verify", type=_str2bool, default=True)
    p.add_argument("--enable_auto_stitched_verify", type=_str2bool, default=True)
    p.add_argument("--enable_overview_cache", type=_str2bool, default=True)
    p.add_argument("--uniform_frames", type=int, default=64)
    p.add_argument("--uniform_max_edge", type=int, default=320)
    p.add_argument("--videoseek_alpha", type=int, default=2)
    p.add_argument("--videoseek_max_turns", type=int, default=10)
    p.add_argument("--pixel_total_budget", type=int, default=96)
    p.add_argument("--pixel_coarse_frames", type=int, default=48)
    p.add_argument("--pixel_max_turns", type=int, default=3)
    p.add_argument("--pixel_margin_threshold", type=float, default=0.75)
    p.add_argument("--pixel_context_anchors", type=int, default=4)
    p.add_argument("--enable_logprob_gate", type=_str2bool, default=True)
    p.add_argument("--enable_contrastive_prompt", type=_str2bool, default=True)
    p.add_argument("--enable_high_res", type=_str2bool, default=True)
    p.add_argument("--enable_spatial_crop", type=_str2bool, default=True)
    p.add_argument("--enable_confidence_fusion", type=_str2bool, default=True)
    p.add_argument("--enable_cross_question_memory", type=_str2bool, default=True)
    p.add_argument("--enable_hybrid_context", type=_str2bool, default=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--max_actor_workers", type=int, default=3)
    p.add_argument("--data_start", type=int, default=0)
    p.add_argument("--data_end", type=int, default=-1)
    p.add_argument(
        "--batch_videos",
        type=int,
        default=0,
        help="If > 0, download, infer, and delete videos in batches of N unique videos to keep /tmp disk usage bounded.",
    )
    p.add_argument(
        "--batch_data_dir",
        default="",
        help="Cache dir for chunk index during batched downloads (defaults to parent of --video_dir).",
    )
    p.add_argument("--batch_download_workers", type=int, default=3)
    p.add_argument("--batch_delete_videos", type=_str2bool, default=True)
    p.add_argument("--output_dir", default="results")
    p.add_argument("--custom_name", default="videomme")
    p.add_argument("--resume", type=_str2bool, default=False)
    p.add_argument("--resume_log_path", default="")
    p.add_argument("--baseline_max_turns", type=int, default=5)
    p.add_argument("--baseline_limit_scan_calls", type=_str2bool, default=True)
    p.add_argument("--verbose", action="store_true")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Automated Video-MME benchmark pipeline for LensWalk.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_prep = subparsers.add_parser("prepare", help="Sample Video-MME, download needed videos, and export JSONL.")
    _add_prepare_args(p_prep)

    p_run = subparsers.add_parser("run", help="Run Multi-Agent and/or Baseline inference on prepared Video-MME JSONL.")
    p_run.add_argument("--video_dir", default="data/videomme/videos")
    p_run.add_argument("--subtitle_dir", default="data/videomme/subtitles")
    p_run.add_argument("--jsonl_path", default="data/videomme/videomme_lenswalk.jsonl")
    _add_run_args(p_run)

    p_rep = subparsers.add_parser("report", help="Generate detailed Video-MME breakdown & comparison reports.")
    p_rep.add_argument("--run_dir", default="", help="Run output directory containing all_conversations.jsonl.")
    p_rep.add_argument("--jsonl_path", default="", help="Prepared Video-MME JSONL (auto-detected if omitted).")
    p_rep.add_argument("--output_dir", default="results")
    p_rep.add_argument("--compare_dirs", nargs=2, default=None, help="Compare two run directories (A vs B).")
    p_rep.add_argument("--compare_labels", nargs=2, default=None, help="Optional display labels for --compare_dirs.")

    p_all = subparsers.add_parser("all", help="Run prepare -> run -> report end-to-end.")
    _add_prepare_args(p_all)
    _add_run_args(p_all)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.command == "prepare":
        _cmd_prepare(args)
        return 0
    if args.command == "run":
        ma_dir, bl_dir = _cmd_run(args)
        jsonl_path = Path(args.jsonl_path)
        if ma_dir and bl_dir:
            rep_ma = generate_report(ma_dir, jsonl_path=jsonl_path)
            rep_bl = generate_report(bl_dir, jsonl_path=jsonl_path)
            print(compare_runs(rep_ma, rep_bl, save_path=ma_dir / "videomme_comparison.md"), flush=True)
        else:
            target = ma_dir or bl_dir
            if target:
                print(format_report_markdown(generate_report(target, jsonl_path=jsonl_path)), flush=True)
        return 0
    if args.command == "report":
        _cmd_report(args)
        return 0
    if args.command == "all":
        jsonl_path = _cmd_prepare(args)
        ma_dir, bl_dir = _cmd_run(args)
        if ma_dir and bl_dir:
            rep_ma = generate_report(ma_dir, jsonl_path=jsonl_path)
            rep_bl = generate_report(bl_dir, jsonl_path=jsonl_path)
            print(compare_runs(rep_ma, rep_bl, save_path=ma_dir / "videomme_comparison.md"), flush=True)
        else:
            target = ma_dir or bl_dir
            if target:
                print(format_report_markdown(generate_report(target, jsonl_path=jsonl_path)), flush=True)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
