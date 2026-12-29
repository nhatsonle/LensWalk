"""Discrete anchor-to-interval mapping, adaptive FPS solver, and RGB pixel executor."""
from __future__ import annotations

import base64
import math
import os
from collections import OrderedDict
from dataclasses import dataclass
from io import BytesIO
from threading import Lock
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from ..multi_agent.orchestrator import _sub_time_to_sec
from ..utils import probe_video_metadata, sample_uniform_frames_rgb
from .memory import InEpisodeLedger

CROP_REGIONS: Dict[str, Tuple[float, float, float, float]] = {
    "top_left": (0.0, 0.0, 0.55, 0.55),
    "top_right": (0.45, 0.0, 1.0, 0.55),
    "bottom_left": (0.0, 0.45, 0.55, 1.0),
    "bottom_right": (0.45, 0.45, 1.0, 1.0),
    "center": (0.225, 0.225, 0.775, 0.775),
}


@dataclass
class AnchorSet:
    """Active frames visible to the agent with 1-indexed anchor IDs (F01..FN)."""

    data_urls: List[str]
    timestamps: List[float]
    duration_sec: float
    video_fps: float
    delta0: float
    resolution: int


@dataclass
class ResolvedPixelPlan:
    """Concrete, hardware-bounded pixel extraction plan produced by runtime solver."""

    action: str
    intervals_with_fps: List[Tuple[float, float, float]]
    max_edge: int
    max_total_frames: int
    crop_region: Optional[str] = None
    anti_revisit_applied: bool = False
    timestamp_recovered: bool = False
    global_jump_applied: bool = False


def _encode_rgb_frame(
    frame_rgb: np.ndarray,
    max_edge_length: int,
    crop_region: Optional[str] = None,
) -> str:
    img = Image.fromarray(frame_rgb)
    w, h = img.size
    if crop_region and crop_region in CROP_REGIONS:
        x0r, y0r, x1r, y1r = CROP_REGIONS[crop_region]
        x0 = max(0, min(w - 1, int(round(w * x0r))))
        y0 = max(0, min(h - 1, int(round(h * y0r))))
        x1 = max(x0 + 1, min(w, int(round(w * x1r))))
        y1 = max(y0 + 1, min(h, int(round(h * y1r))))
        img = img.crop((x0, y0, x1, y1))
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


def _decode_rgb_indices(video_path: str, indices: Sequence[int]) -> List[np.ndarray]:
    """Decode RGB frames at exact indices via Decord or cv2 (BGR->RGB converted)."""
    if not indices:
        return []
    try:
        from decord import VideoReader, cpu as decord_cpu  # type: ignore

        vr = VideoReader(video_path, ctx=decord_cpu(0))
        total = len(vr)
        if total <= 0:
            return []
        clamped = [min(max(0, int(i)), total - 1) for i in indices]
        batch = vr.get_batch(clamped).asnumpy()
        return [batch[i] for i in range(len(batch))]
    except Exception:
        import cv2  # type: ignore

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video file: {video_path}")
        frames: List[np.ndarray] = []
        last_pos = -1
        for raw_idx in indices:
            idx = max(0, int(raw_idx))
            if idx != last_pos + 1:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame_bgr = cap.read()
            if ok and frame_bgr is not None:
                frames.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
                last_pos = idx
        cap.release()
        return frames


class CoarseAnchorCache:
    """Small thread-safe LRU cache for CPU-decoded Turn-0 RGB anchors."""

    def __init__(self, max_entries: int = 2) -> None:
        self.max_entries = max(1, int(max_entries))
        self._store: OrderedDict[Tuple[str, int, int], AnchorSet] = OrderedDict()
        self._lock = Lock()

    def get_or_decode(
        self,
        video_path: str,
        num_frames: int,
        max_edge: int,
        duration_hint: Optional[float] = None,
    ) -> AnchorSet:
        key = (os.path.abspath(video_path), int(num_frames), int(max_edge))
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
                return self._store[key]

        video_fps, total_frames, probed_dur = probe_video_metadata(video_path)
        dur = float(duration_hint if duration_hint and duration_hint > 0 else probed_dur)
        if total_frames <= 0:
            raise ValueError(f"Video has no frames: {video_path}")
        target_n = max(1, min(int(num_frames), total_frames))
        try:
            indices = np.linspace(0, total_frames - 1, target_n).astype(int).tolist()
            rgb_frames = _decode_rgb_indices(video_path, indices)
            timestamps = [round(idx / max(1e-6, video_fps), 1) for idx in indices[: len(rgb_frames)]]
        except Exception:
            rgb_frames, _, timestamps, dur_fb = sample_uniform_frames_rgb(
                video_path=video_path,
                num_frames=target_n,
                short_side=max_edge,
            )
            dur = float(duration_hint if duration_hint and duration_hint > 0 else dur_fb)

        urls = [_encode_rgb_frame(fr, max_edge) for fr in rgb_frames]
        delta0 = dur / max(1, len(urls) - 1) if len(urls) > 1 else dur
        anchor_set = AnchorSet(
            data_urls=urls,
            timestamps=timestamps,
            duration_sec=dur,
            video_fps=max(0.5, float(video_fps)),
            delta0=max(1.0, float(delta0)),
            resolution=int(max_edge),
        )
        with self._lock:
            self._store[key] = anchor_set
            self._store.move_to_end(key)
            while len(self._store) > self.max_entries:
                self._store.popitem(last=False)
        return anchor_set


def _merge_tuples(spans: List[Tuple[float, float]], gap_tol: float = 1.0) -> List[Tuple[float, float]]:
    valid = [(float(s), float(e)) for s, e in spans if e > s]
    if not valid:
        return []
    valid.sort(key=lambda p: (p[0], p[1]))
    merged: List[Tuple[float, float]] = [valid[0]]
    for s, e in valid[1:]:
        ps, pe = merged[-1]
        if s <= pe + gap_tol:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def _clip_val(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _resolve_anchor_specs(
    raw_action: Dict[str, Any],
    current_anchors: AnchorSet,
    coarse_anchors: Optional[AnchorSet] = None,
) -> List[Tuple[float, float, str]]:
    """Resolve raw anchor refs (local ``F``/int, global ``G``, or timestamp sec) to ``(ts, delta, kind)``."""
    dur = max(0.5, float(current_anchors.duration_sec))
    max_id = max(1, len(current_anchors.timestamps))
    min_local = min(current_anchors.timestamps) if current_anchors.timestamps else 0.0
    max_local = max(current_anchors.timestamps) if current_anchors.timestamps else dur

    raw_tokens: List[Any] = []
    if isinstance(raw_action.get("frames"), list):
        raw_tokens.extend(raw_action["frames"])
    elif raw_action.get("frame") is not None:
        raw_tokens.append(raw_action["frame"])

    specs: List[Tuple[float, float, str]] = []
    seen = set()

    def _emit(ts: float, delta: float, kind: str) -> None:
        clamped_ts = max(0.0, min(dur, float(ts)))
        key = (round(clamped_ts, 1), kind)
        if key not in seen:
            seen.add(key)
            specs.append((clamped_ts, max(1.0, float(delta)), kind))

    for item in raw_tokens:
        s = str(item).strip()
        if not s:
            continue
        upper = s.upper()
        if upper.startswith("G") and coarse_anchors is not None and coarse_anchors.timestamps:
            try:
                idx = int(round(float(upper[1:].strip())))
                idx = max(1, min(len(coarse_anchors.timestamps), idx))
                _emit(coarse_anchors.timestamps[idx - 1], coarse_anchors.delta0, "global")
                continue
            except Exception:
                pass
        if s.lower().endswith("s"):
            try:
                t_sec = float(s[:-1].strip())
                delta = (
                    current_anchors.delta0
                    if (min_local - 15.0 <= t_sec <= max_local + 15.0)
                    else (coarse_anchors.delta0 if coarse_anchors is not None else current_anchors.delta0)
                )
                _emit(t_sec, delta, "timestamp")
                continue
            except Exception:
                pass
        try:
            val = float(upper.lstrip("F").strip())
        except Exception:
            continue
        if not math.isfinite(val):
            continue
        if val <= 0:
            _emit(current_anchors.timestamps[0], current_anchors.delta0, "local")
        elif 1.0 <= val <= max_id and abs(val - round(val)) < 1e-6:
            _emit(current_anchors.timestamps[int(round(val)) - 1], current_anchors.delta0, "local")
        elif val > max_id:
            if (
                coarse_anchors is not None
                and coarse_anchors.timestamps
                and max_id < val <= len(coarse_anchors.timestamps)
                and abs(val - round(val)) < 1e-6
                and not (min_local - 20.0 <= val <= max_local + 20.0)
            ):
                _emit(coarse_anchors.timestamps[int(round(val)) - 1], coarse_anchors.delta0, "global")
            elif 0.0 <= val <= dur + 10.0:
                t_sec = min(dur, max(0.0, val))
                delta = (
                    current_anchors.delta0
                    if (min_local - 15.0 <= t_sec <= max_local + 15.0)
                    else (coarse_anchors.delta0 if coarse_anchors is not None else current_anchors.delta0)
                )
                _emit(t_sec, delta, "timestamp")
            else:
                _emit(current_anchors.timestamps[-1], current_anchors.delta0, "local")
        else:
            idx = max(1, min(max_id, int(round(val))))
            _emit(current_anchors.timestamps[idx - 1], current_anchors.delta0, "local")

    if not specs and current_anchors.timestamps:
        mid_i = len(current_anchors.timestamps) // 2
        _emit(current_anchors.timestamps[mid_i], current_anchors.delta0, "local")
    return specs


class AdaptiveFPSSolver:
    """Closed-form runtime solver converting discrete anchors to optimal intervals/FPS/resolution."""

    @staticmethod
    def resolve_action(
        action_dict: Dict[str, Any],
        current_anchors: AnchorSet,
        remaining_budget: int,
        turns_remaining: int,
        ledger: InEpisodeLedger,
        *,
        coarse_anchors: Optional[AnchorSet] = None,
        hw_max_images: int = 64,
        context_anchors: int = 4,
        mid_res_edge: int = 512,
        high_res_edge: int = 720,
        enable_high_res: bool = True,
        enable_spatial_crop: bool = True,
    ) -> ResolvedPixelPlan:
        dur = max(0.5, float(current_anchors.duration_sec))
        vfps = max(0.5, float(current_anchors.video_fps))
        rem = max(1, int(remaining_budget))
        min_local = min(current_anchors.timestamps) if current_anchors.timestamps else 0.0
        max_local = max(current_anchors.timestamps) if current_anchors.timestamps else dur

        act = str(action_dict.get("action") or "zoom").strip().lower()
        if act not in {"zoom", "compare", "crop"}:
            act = "zoom"

        specs = _resolve_anchor_specs(action_dict, current_anchors, coarse_anchors=coarse_anchors)
        timestamp_recovered = any(src == "timestamp" for _, _, src in specs)
        global_jump_applied = any(src == "global" for _, _, src in specs)

        crop_region: Optional[str] = None
        if act == "crop":
            if enable_spatial_crop:
                raw_reg = str(action_dict.get("region") or "center").strip().lower().replace("-", "_").replace(" ", "_")
                crop_region = raw_reg if raw_reg in CROP_REGIONS else "center"
                t_k = specs[0][0]
                s = max(0.0, t_k - 2.0)
                e = min(dur, t_k + 2.0)
                if e - s < 0.5:
                    s, e = 0.0, min(dur, 4.0)
                target_edge = int(high_res_edge if enable_high_res else 320)
                max_f = max(1, min(5, rem, max(1, hw_max_images - context_anchors)))
                fps = _clip_val(max_f / max(e - s, 1.0), 0.2, min(2.0, vfps))
                return ResolvedPixelPlan(
                    action="crop",
                    intervals_with_fps=[(round(s, 2), round(e, 2), round(fps, 4))],
                    max_edge=target_edge,
                    max_total_frames=max_f,
                    crop_region=crop_region,
                    timestamp_recovered=timestamp_recovered,
                    global_jump_applied=global_jump_applied,
                )
            act = "zoom"

        if act == "compare" and len(specs) >= 2:
            raw_spans: List[Tuple[float, float]] = []
            for t_j, d_j, _ in specs[:2]:
                r_j = _clip_val(0.35 * d_j, 4.0, 12.0)
                raw_spans.append((max(0.0, t_j - r_j), min(dur, t_j + r_j)))
            spans = _merge_tuples(raw_spans, gap_tol=1.0)
        else:
            act = "zoom"
            if len(specs) == 1:
                t_k, d_k, src_k = specs[0]
                r = _clip_val(0.75 * d_k, 6.0, 45.0)
                if src_k == "timestamp" and (min_local - 15.0 <= t_k <= max_local + 15.0):
                    r = min(r, 12.0)
                s, e = max(0.0, t_k - r), min(dur, t_k + r)
            else:
                t_lo = min(ts for ts, _, _ in specs)
                t_hi = max(ts for ts, _, _ in specs)
                d_ref = min(d for _, d, _ in specs)
                s = max(0.0, t_lo - 0.5 * d_ref)
                e = min(dur, t_hi + 0.5 * d_ref)
                if e - s > 90.0:
                    mid = (s + e) / 2.0
                    s, e = max(0.0, mid - 45.0), min(dur, mid + 45.0)
            spans = [(s, max(s + 0.5, e))]

        # Adaptive resolution selection
        max_len = max((e - s) for s, e in spans)
        if not enable_high_res:
            max_edge = 320
            n_res = 24
        elif max_len <= 20.0:
            max_edge = int(high_res_edge)
            n_res = 16
        else:
            max_edge = int(mid_res_edge)
            n_res = 24

        # Anti-revisit guard: narrow & escalate resolution when repeating an already-inspected span
        anti_revisit = False
        if act == "zoom" and len(spans) == 1:
            s0, e0 = spans[0]
            if ledger.is_redundant_interval(s0, e0, max_edge):
                anti_revisit = True
                mid = (s0 + e0) / 2.0
                half = max(3.0, (e0 - s0) * 0.25)
                spans = [(max(0.0, mid - half), min(dur, mid + half))]
                if enable_high_res:
                    max_edge = int(high_res_edge)
                    n_res = 16

        # Budget allocation for this turn
        rho = 0.6 if turns_remaining > 1 else 1.0
        hw_avail = max(1, hw_max_images - context_anchors)
        b_turn = min(rem, hw_avail, n_res, max(4, int(math.floor(rho * rem))))
        b_turn = max(1, b_turn)

        # Solve optimal FPS per disjoint span
        intervals_with_fps: List[Tuple[float, float, float]] = []
        if len(spans) == 1:
            s, e = spans[0]
            L = max(1.0, e - s)
            fps = _clip_val(b_turn / L, 0.2, min(2.0, vfps))
            intervals_with_fps.append((round(s, 2), round(e, 2), round(fps, 4)))
        else:
            m = len(spans)
            total_l = sum(max(1.0, e - s) for s, e in spans)
            b_min = min(4, max(1, b_turn // m))
            leftover = max(0, b_turn - m * b_min)
            for s, e in spans:
                L = max(1.0, e - s)
                b_j = b_min + int(math.floor(leftover * (L / max(1e-6, total_l))))
                fps_j = _clip_val(max(1, b_j) / L, 0.2, min(2.0, vfps))
                intervals_with_fps.append((round(s, 2), round(e, 2), round(fps_j, 4)))

        return ResolvedPixelPlan(
            action=act,
            intervals_with_fps=intervals_with_fps,
            max_edge=max_edge,
            max_total_frames=b_turn,
            crop_region=None,
            anti_revisit_applied=anti_revisit,
            timestamp_recovered=timestamp_recovered,
            global_jump_applied=global_jump_applied,
        )


def extract_hd_pixel_frames(
    video_path: str,
    intervals_with_fps: Sequence[Tuple[float, float, float]],
    max_edge: int,
    max_total_frames: int,
    crop_region: Optional[str] = None,
) -> Tuple[List[str], List[float]]:
    """Sample RGB frames over ``intervals_with_fps``, optionally crop region, and encode JPEG data URLs."""
    video_fps, total_frames, _ = probe_video_metadata(video_path)
    if total_frames <= 0 or not intervals_with_fps:
        return [], []

    all_indices: List[int] = []
    for s, e, fps in intervals_with_fps:
        if e <= s or fps <= 0:
            continue
        step = max(1, int(round(video_fps / fps)))
        start_f = max(0, min(total_frames - 1, int(math.floor(s * video_fps))))
        end_f = max(start_f, min(total_frames - 1, int(math.floor(e * video_fps))))
        idxs = np.arange(start_f, end_f + 1, step, dtype=int).tolist()
        if not idxs:
            idxs = [(start_f + end_f) // 2]
        all_indices.extend(idxs)

    unique_indices = sorted(set(all_indices))
    if not unique_indices:
        return [], []

    cap = max(1, int(max_total_frames))
    if len(unique_indices) > cap:
        if cap == 1:
            unique_indices = [unique_indices[len(unique_indices) // 2]]
        else:
            sel = np.linspace(0, len(unique_indices) - 1, cap, dtype=int)
            unique_indices = [unique_indices[i] for i in sel]

    rgb_frames = _decode_rgb_indices(video_path, unique_indices)
    urls = [_encode_rgb_frame(fr, max_edge, crop_region=crop_region) for fr in rgb_frames]
    timestamps = [round(idx / max(1e-6, video_fps), 1) for idx in unique_indices[: len(urls)]]
    return urls, timestamps


def retrieve_interval_subtitles(
    subtitles: Any,
    intervals: Sequence[Tuple[float, float]],
    max_chars: int = 2000,
) -> str:
    """Extract subtitle lines overlapping any ``(start, end)`` interval."""
    if not subtitles or not intervals:
        return ""
    lines: List[str] = []
    seen = set()
    for row in subtitles:
        if not isinstance(row, dict):
            continue
        s = _sub_time_to_sec(row.get("start", row.get("start_time")))
        e = _sub_time_to_sec(row.get("end", row.get("end_time")))
        txt = str(row.get("line", row.get("subtitle", row.get("text", ""))) or "").strip()
        if s is None or e is None or not txt:
            continue
        for iv_s, iv_e in intervals:
            if e <= iv_s or s >= iv_e:
                continue
            key = (round(s, 1), round(e, 1), txt)
            if key not in seen:
                seen.add(key)
                lines.append(f"[{s:.1f}-{e:.1f}] {txt}")
            break
    out = "\n".join(lines)
    if len(out) > max_chars:
        out = out[:max_chars] + "..."
    return out
