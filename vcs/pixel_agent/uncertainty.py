"""Unified predictive uncertainty estimation and confidence-gated answer fusion."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from utils.tool_patch import _extract_answer


@dataclass
class UncertaintyResult:
    """Normalized answer + logprob-margin uncertainty summary for MCQ or open-ended QA."""

    answer: str
    raw_text: str
    margin: float = 0.0
    entropy: float = 0.0
    has_logprobs: bool = False
    probs: Dict[str, float] = field(default_factory=dict)
    top2: Tuple[str, str] = ("", "")
    invalid_format: bool = False


def _get_content_logprobs(resp: Any) -> List[Any]:
    choices = getattr(resp, "choices", None) or []
    if not choices:
        return []
    lp_obj = getattr(choices[0], "logprobs", None)
    if lp_obj is None and isinstance(choices[0], dict):
        lp_obj = choices[0].get("logprobs")
    if lp_obj is None:
        return []
    content = getattr(lp_obj, "content", None)
    if content is None and isinstance(lp_obj, dict):
        content = lp_obj.get("content")
    return list(content) if content else []


def _extract_token_str_and_lp(entry: Any) -> Tuple[str, Optional[float]]:
    if isinstance(entry, dict):
        tok = str(entry.get("token", ""))
        lp = entry.get("logprob")
    else:
        tok = str(getattr(entry, "token", ""))
        lp = getattr(entry, "logprob", None)
    if lp is None:
        return tok, None
    try:
        val = float(lp)
        return (tok, val) if math.isfinite(val) else (tok, None)
    except (TypeError, ValueError):
        return tok, None


def _get_top_logprobs(item: Any) -> List[Any]:
    if isinstance(item, dict):
        tops = item.get("top_logprobs")
    else:
        tops = getattr(item, "top_logprobs", None)
    return list(tops) if tops else []


def _clean_option_token(tok: str) -> str:
    cleaned = tok.strip().strip("()[]{}.,:;\"'`*").upper()
    return cleaned


def _parse_mcq_letter(raw_text: str, allowed_options: Sequence[str]) -> Tuple[str, bool]:
    allowed = {o.upper() for o in allowed_options}
    cleaned = (raw_text or "").strip()
    if not cleaned:
        return "", True
    m = re.fullmatch(r"\(?([A-E])\)?\.?", cleaned, flags=re.IGNORECASE)
    if m and m.group(1).upper() in allowed:
        return m.group(1).upper(), False
    extracted = _extract_answer(cleaned)
    if extracted and extracted.upper() in allowed:
        return extracted.upper(), False
    return cleaned, True


def evaluate_mcq_response(
    resp: Any,
    question: str,
    allowed_options: Sequence[str],
) -> UncertaintyResult:
    """Compute option probabilities and margin ``p_(1) - p_(2)`` from MCQ logprobs."""
    opts = [o.upper() for o in (allowed_options or ["A", "B", "C", "D"])]
    choices = getattr(resp, "choices", None) or []
    raw_text = ""
    if choices:
        msg = getattr(choices[0], "message", None)
        raw_text = (getattr(msg, "content", "") or "").strip()

    pred, invalid_fmt = _parse_mcq_letter(raw_text, opts)
    content_lps = _get_content_logprobs(resp)
    opt_set = set(opts)

    if content_lps:
        for item in content_lps:
            tops = _get_top_logprobs(item)
            raw_probs: Dict[str, float] = {}
            for t_entry in tops:
                t_str, t_lp = _extract_token_str_and_lp(t_entry)
                if t_lp is None:
                    continue
                norm = _clean_option_token(t_str)
                if norm in opt_set:
                    p = math.exp(min(0.0, t_lp))
                    if p > raw_probs.get(norm, 0.0):
                        raw_probs[norm] = p
            # Also include the chosen token itself if missing from top_logprobs.
            if not raw_probs:
                c_str, c_lp = _extract_token_str_and_lp(item)
                if c_lp is not None and _clean_option_token(c_str) in opt_set:
                    raw_probs[_clean_option_token(c_str)] = math.exp(min(0.0, c_lp))

            if raw_probs:
                smoothed = {o: raw_probs.get(o, 1e-9) for o in opts}
                total = sum(smoothed.values()) or 1.0
                probs = {o: smoothed[o] / total for o in opts}
                ranked = sorted(opts, key=lambda o: probs[o], reverse=True)
                p1 = probs[ranked[0]]
                p2 = probs[ranked[1]] if len(ranked) > 1 else 0.0
                margin = max(0.0, min(1.0, p1 - p2))
                entropy = -sum(p * math.log(max(p, 1e-12)) for p in probs.values())
                final_ans = pred if not invalid_fmt else ranked[0]
                return UncertaintyResult(
                    answer=final_ans,
                    raw_text=raw_text,
                    margin=round(margin, 6),
                    entropy=round(entropy, 6),
                    has_logprobs=True,
                    probs={k: round(v, 6) for k, v in probs.items()},
                    top2=(ranked[0], ranked[1] if len(ranked) > 1 else ""),
                    invalid_format=False if final_ans in opt_set else invalid_fmt,
                )

    fallback_probs = {o: (1.0 if o == pred else 0.0) for o in opts} if not invalid_fmt else {}
    return UncertaintyResult(
        answer=pred,
        raw_text=raw_text,
        margin=0.0,
        entropy=0.0,
        has_logprobs=False,
        probs=fallback_probs,
        top2=(pred if not invalid_fmt else "", ""),
        invalid_format=invalid_fmt,
    )


def evaluate_open_ended_response(resp: Any) -> UncertaintyResult:
    """Compute sequence-averaged token margin ``mean(p_{t,(1)} - p_{t,(2)})`` for open-ended QA."""
    choices = getattr(resp, "choices", None) or []
    raw_text = ""
    if choices:
        msg = getattr(choices[0], "message", None)
        raw_text = (getattr(msg, "content", "") or "").strip()

    content_lps = _get_content_logprobs(resp)
    margins: List[float] = []
    entropies: List[float] = []
    for item in content_lps:
        tok_str, tok_lp = _extract_token_str_and_lp(item)
        if not re.search(r"[A-Za-z0-9]", tok_str):
            continue
        tops = _get_top_logprobs(item)
        ps: List[float] = []
        for t_entry in tops:
            _, lp = _extract_token_str_and_lp(t_entry)
            if lp is not None:
                ps.append(math.exp(min(0.0, lp)))
        if not ps and tok_lp is not None:
            ps = [math.exp(min(0.0, tok_lp))]
        if not ps:
            continue
        ps.sort(reverse=True)
        p1 = min(1.0, ps[0])
        p2 = min(1.0, ps[1]) if len(ps) > 1 else max(0.0, 1.0 - p1)
        margins.append(max(0.0, min(1.0, p1 - p2)))
        psum = sum(ps) or 1.0
        norm_ps = [p / psum for p in ps if p > 0]
        entropies.append(-sum(p * math.log(max(p, 1e-12)) for p in norm_ps))

    has_lp = bool(margins)
    mean_margin = (sum(margins) / len(margins)) if has_lp else 0.0
    mean_ent = (sum(entropies) / len(entropies)) if entropies else 0.0
    return UncertaintyResult(
        answer=raw_text,
        raw_text=raw_text,
        margin=round(mean_margin, 6),
        entropy=round(mean_ent, 6),
        has_logprobs=has_lp,
        probs={},
        top2=("", ""),
        invalid_format=(not bool(raw_text)),
    )


def fuse_mcq_predictions(
    turn0: UncertaintyResult,
    best_hd: Optional[UncertaintyResult],
    *,
    enable_fusion: bool = True,
) -> Tuple[str, float, Dict[str, float], bool]:
    """Confidence-gated fusion of Turn-0 and best HD MCQ distributions.

    Returns ``(final_answer, final_margin, final_probs, rolled_back)``.
    """
    if best_hd is None or best_hd.invalid_format or not best_hd.answer:
        return turn0.answer, turn0.margin, dict(turn0.probs), True
    if not enable_fusion:
        return best_hd.answer, best_hd.margin, dict(best_hd.probs), False

    if turn0.probs and best_hd.probs:
        opts = sorted(set(turn0.probs.keys()) | set(best_hd.probs.keys()))
        m0 = max(0.0, float(turn0.margin))
        mh = max(0.0, float(best_hd.margin))
        if m0 + mh <= 1e-6:
            alpha = 0.5
        else:
            alpha = mh / (m0 + mh + 1e-6)
            alpha = max(0.15, min(0.90, alpha))
            if mh > m0:
                alpha = max(alpha, 0.70)
        fused = {
            o: (1.0 - alpha) * float(turn0.probs.get(o, 0.0)) + alpha * float(best_hd.probs.get(o, 0.0))
            for o in opts
        }
        total = sum(fused.values()) or 1.0
        fused = {o: v / total for o, v in fused.items()}
        ranked = sorted(opts, key=lambda o: fused[o], reverse=True)
        final_ans = ranked[0]
        p1 = fused[ranked[0]]
        p2 = fused[ranked[1]] if len(ranked) > 1 else 0.0
        rolled_back = (final_ans == turn0.answer and final_ans != best_hd.answer)
        return final_ans, round(max(0.0, p1 - p2), 6), {k: round(v, 6) for k, v in fused.items()}, rolled_back

    if turn0.has_logprobs and best_hd.has_logprobs and best_hd.margin < turn0.margin * 0.75:
        return turn0.answer, turn0.margin, dict(turn0.probs), True
    return best_hd.answer, best_hd.margin, dict(best_hd.probs), False


def fuse_open_ended_predictions(
    turn0: UncertaintyResult,
    best_hd: Optional[UncertaintyResult],
    *,
    enable_fusion: bool = True,
) -> Tuple[str, float, bool]:
    """Confidence-gated acceptance or rollback for open-ended QA."""
    if best_hd is None or not best_hd.answer.strip():
        return turn0.answer, turn0.margin, True
    if enable_fusion and turn0.has_logprobs and best_hd.has_logprobs and best_hd.margin < turn0.margin * 0.75:
        return turn0.answer, turn0.margin, True
    return best_hd.answer, best_hd.margin, False
