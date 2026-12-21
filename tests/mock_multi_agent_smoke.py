"""Offline smoke tests verifying Orchestrator - Parallel Actors - Stitched Verify."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vcs.llm_client import _CompatMessage, _CompatToolCall  # noqa: E402
from vcs.multi_agent import MultiAgentCoordinator  # noqa: E402
from vcs.vcs_dispatcher import VCSDispatcher  # noqa: E402


FIXTURE_DIR = ROOT / "tests" / "fixtures"
VIDEO_DIR = FIXTURE_DIR / "videos"
VIDEO_PATH = VIDEO_DIR / "mock_multi_agent.mp4"


def _ensure_synthetic_video(path: Path) -> None:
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
        return
    except Exception:
        pass

    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=blue:s=96x64:d=30:r=2",
        "-pix_fmt",
        "yuv420p",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not path.exists():
        raise RuntimeError(f"Could not generate synthetic test video: {proc.stderr}")


class ScenarioFakeCompletions:
    """Deterministic fake LLM/VLM client supporting Scenario 1, 2, and 3."""

    def __init__(self, scenario: str) -> None:
        self.scenario = scenario
        self.actor_turn_counts: dict[str, int] = {}
        self.synth_calls = 0
        self.overview_calls = 0
        self.plan_calls = 0

    def create(self, **kwargs):
        messages = kwargs.get("messages") or []
        tools = kwargs.get("tools")
        joined = "\n".join(str(m.get("content", "")) for m in messages)

        # 1. Visual tool observer calls (no tools argument passed)
        if not tools:
            if "Choose ONLY ONE letter from" in joined:
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=_CompatMessage(content="B"))]
                )

            if "2x4 grid images" in joined:
                self.overview_calls += 1
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=_CompatMessage(
                                content=json.dumps(
                                    {
                                        "frames": [
                                            {"timestamp": "0.0s", "description": "Scene A at start."},
                                            {"timestamp": "25.0s", "description": "Scene B near end."},
                                        ]
                                    }
                                )
                            )
                        )
                    ]
                )

            if "Synthesis & Cross-Verification phase" in joined:
                self.synth_calls += 1
                if self.scenario == "stitched_verify" and self.synth_calls == 1:
                    payload = {
                        "action": "STITCHED_VERIFY",
                        "reasoning": "Need to compare H1 (0-8s) and H2 (20-28s) side by side.",
                        "final_answer": None,
                        "verify_segments": [
                            {"interval": {"start_sec": 0.0, "end_sec": 6.0}, "fps": 1.0},
                            {"interval": {"start_sec": 20.0, "end_sec": 26.0}, "fps": 1.0},
                        ],
                        "verify_query": "Compare colors across both segments.",
                    }
                elif self.scenario == "fallback_replan" and self.synth_calls == 1:
                    payload = {
                        "action": "FALLBACK_REPLAN",
                        "reasoning": "Both H1 and H2 returned NOT_FOUND; search uncovered middle gap.",
                        "final_answer": None,
                        "fallback_intervals": [{"start_sec": 10.0, "end_sec": 20.0}],
                        "fallback_query": "Inspect middle segment for the answer.",
                    }
                elif self.scenario == "mcq_coercion":
                    payload = {
                        "action": "FINISH",
                        "final_answer": "None of the above",
                        "reasoning": "The evidence is ambiguous so none of the options are directly confirmed.",
                    }
                elif self.scenario in {"auto_stitched_guardrail", "auto_stitched_guardrail_not_found"}:
                    payload = {
                        "action": "FINISH",
                        "final_answer": "A",
                        "reasoning": "Model attempted premature FINISH.",
                    }
                else:
                    payload = {
                        "action": "FINISH",
                        "reasoning": "Actor reports contain sufficient direct evidence.",
                        "final_answer": "A",
                    }
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=_CompatMessage(content=json.dumps(payload)))]
                )

            if "finalizing the answer after direct visual cross-verification" in joined:
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=_CompatMessage(
                                content=json.dumps({"reasoning": "Verified across stitched segments.", "final_answer": "B"})
                            )
                        )
                    ]
                )

            if "chronological whole-video scan" in joined:
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=_CompatMessage(
                                content=json.dumps({"reasoning": "Synthesized from global scan.", "final_answer": "C"})
                            )
                        )
                    ]
                )

            if "Your previous reply was not a valid JSON plan." in joined:
                self.plan_calls += 1
                repaired = {
                    "route": "SINGLE_HYPOTHESIS",
                    "query_type": "local_event",
                    "reasoning": "Repaired valid plan JSON.",
                    "hypotheses": [
                        {
                            "hypothesis_id": "H1",
                            "interval": {"start_sec": 0.0, "end_sec": 10.0},
                            "sub_query": "Check blue region.",
                            "rationale": "Repaired interval.",
                            "allocated_frames": 24,
                        }
                    ],
                }
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=_CompatMessage(content=json.dumps(repaired)))],
                    usage=SimpleNamespace(prompt_tokens=120, completion_tokens=40, total_tokens=160),
                )

            if "Orchestrator Agent of a multi-agent video understanding system" in joined:
                self.plan_calls += 1
                if self.scenario == "planner_json_retry":
                    return SimpleNamespace(
                        choices=[SimpleNamespace(message=_CompatMessage(content="Sure! Here is my thought process without JSON."))],
                        usage=SimpleNamespace(prompt_tokens=200, completion_tokens=30, total_tokens=230),
                    )
                if self.scenario in {"direct_answer", "direct_answer_guardrail"}:
                    plan = {
                        "route": "DIRECT_ANSWER",
                        "query_type": "summarization",
                        "reasoning": "High-level summarization question answered directly from overview.",
                        "direct_answer": "A",
                        "hypotheses": [],
                    }
                elif self.scenario == "direct_answer_local_event":
                    plan = {
                        "route": "DIRECT_ANSWER",
                        "query_type": "local_event",
                        "reasoning": "Model tried to shortcut a local event from overview.",
                        "direct_answer": "A",
                        "hypotheses": [],
                    }
                elif self.scenario == "global_scan":
                    plan = {
                        "route": "GLOBAL_SCAN",
                        "query_type": "detailed_summarization",
                        "reasoning": "Detailed chronological summary requires whole-video scan.",
                        "global_scan_query": "Summarize each slice chronologically.",
                        "global_scan_slices": 3,
                        "hypotheses": [],
                    }
                elif self.scenario == "coarse_to_fine":
                    plan = {
                        "route": "SINGLE_HYPOTHESIS",
                        "query_type": "local_event",
                        "reasoning": "Wide window [0, 30s] requires scan then dynamic_focus.",
                        "hypotheses": [
                            {
                                "hypothesis_id": "H1",
                                "interval": {"start_sec": 0.0, "end_sec": 30.0},
                                "sub_query": "Scan whole window then inspect green region closely.",
                                "rationale": "Wide candidate region.",
                                "allocated_frames": 48,
                            }
                        ],
                    }
                elif self.scenario in {"explicit_ts", "auto_stitched_guardrail", "auto_stitched_guardrail_not_found"}:
                    plan = {
                        "reasoning": "Single region hypothesis for testing.",
                        "hypotheses": [
                            {
                                "hypothesis_id": "H1",
                                "interval": {"start_sec": 0.0, "end_sec": 10.0},
                                "sub_query": "Check background color at 0-10s.",
                                "rationale": "Question mentions 0:05.",
                                "allocated_frames": 32,
                            }
                        ],
                    }
                else:
                    # Deliberately return two overlapping-free hypotheses leaving [10, 20] uncovered for scenario 3
                    plan = {
                        "reasoning": "Two plausible regions near start and end.",
                        "hypotheses": [
                            {
                                "hypothesis_id": "H1",
                                "interval": {"start_sec": 0.0, "end_sec": 8.0},
                                "sub_query": "Check early region.",
                                "rationale": "Start candidate.",
                                "allocated_frames": 32,
                            },
                            {
                                "hypothesis_id": "H2",
                                "interval": {"start_sec": 22.0, "end_sec": 30.0},
                                "sub_query": "Check late region.",
                                "rationale": "End candidate.",
                                "allocated_frames": 32,
                            },
                        ],
                    }
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=_CompatMessage(content=json.dumps(plan)))]
                )

            # Generic visual MLLM observer response (dynamic_focus / stitched_observer)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=_CompatMessage(content="Observed solid blue frames cleanly."))]
            )

        # 2. Actor tool-calling turns
        hid = "unknown"
        for line in joined.splitlines():
            if line.startswith("Hypothesis ID:"):
                hid = line.split(":", 1)[1].strip()
                break
        turn = self.actor_turn_counts.get(hid, 0) + 1
        self.actor_turn_counts[hid] = turn

        if self.scenario == "coarse_to_fine":
            if turn == 1:
                tool_names = [
                    (t.get("function", {}) or {}).get("name")
                    for t in (tools or [])
                    if isinstance(t, dict)
                ]
                assert "scan_observer" in tool_names, tool_names
                tc = _CompatToolCall(
                    f"call_scan_{hid}_{turn}",
                    "scan_observer",
                    json.dumps(
                        {
                            "global_interval": {"start_sec": 0.0, "end_sec": 30.0},
                            "num_slices": 3,
                            "query": "Locate promising region.",
                            "fps": 2.0,
                            "max_total_frames": 48,
                        }
                    ),
                )
                return SimpleNamespace(choices=[SimpleNamespace(message=_CompatMessage(tool_calls=[tc]))])
            if turn == 2:
                tool_names = [
                    (t.get("function", {}) or {}).get("name")
                    for t in (tools or [])
                    if isinstance(t, dict)
                ]
                assert "scan_observer" not in tool_names, f"scan_observer should be disabled on Turn 2: {tool_names}"
                tc = _CompatToolCall(
                    f"call_df_{hid}_{turn}",
                    "dynamic_focus",
                    json.dumps(
                        {
                            "interval": {"start_sec": 16.0, "end_sec": 22.0},
                            "query": "Zoom in at high detail.",
                            "fps": 1.0,
                            "detail_level": "high",
                            "max_total_frames": 6,
                        }
                    ),
                )
                return SimpleNamespace(choices=[SimpleNamespace(message=_CompatMessage(tool_calls=[tc]))])

        if self.scenario in {"auto_stitched_guardrail", "auto_stitched_guardrail_not_found"} and turn == 1:
            tc = _CompatToolCall(
                f"call_df_{hid}_{turn}",
                "dynamic_focus",
                json.dumps(
                    {
                        "interval": {"start_sec": 0.0, "end_sec": 6.0},
                        "query": "Check start region.",
                        "fps": 1.0,
                        "detail_level": "high",
                        "max_total_frames": 4,
                    }
                ),
            )
            return SimpleNamespace(choices=[SimpleNamespace(message=_CompatMessage(tool_calls=[tc]))])

        if self.scenario != "coarse_to_fine" and turn == 1:
            start_s, end_s = (10.0, 16.0) if hid.startswith("F") else ((22.0, 28.0) if hid == "H2" else (0.0, 6.0))
            tc = _CompatToolCall(
                f"call_df_{hid}_{turn}",
                "dynamic_focus",
                json.dumps(
                    {
                        "interval": {"start_sec": start_s, "end_sec": end_s},
                        "query": "Inspect visual details.",
                        "fps": 1.0,
                        "detail_level": "high",
                        "max_total_frames": 4,
                    }
                ),
            )
            return SimpleNamespace(choices=[SimpleNamespace(message=_CompatMessage(tool_calls=[tc]))])

        # Turn 2+: submit_report
        if (self.scenario == "fallback_replan" and not hid.startswith("F")) or self.scenario == "auto_stitched_guardrail_not_found":
            report_args = {
                "status": "NOT_FOUND",
                "candidate_answer": None,
                "confidence": "low",
                "evidences": [
                    {
                        "interval": {"start_sec": 0.0, "end_sec": 6.0},
                        "visual_fact": "Checked early region without finding target.",
                        "relevance": "partial",
                    }
                ],
                "uncertainties": "No target object seen in this interval.",
            }
        elif self.scenario == "auto_stitched_guardrail":
            report_args = {
                "status": "PARTIAL",
                "candidate_answer": "A",
                "confidence": "low",
                "evidences": [
                    {
                        "interval": {"start_sec": 0.0, "end_sec": 6.0},
                        "visual_fact": "Partial ambiguous evidence seen in early region.",
                        "relevance": "partial",
                    }
                ],
                "uncertainties": "Low confidence requires stitched verification.",
            }
        elif self.scenario == "stitched_verify":
            report_args = {
                "status": "PARTIAL",
                "candidate_answer": "Needs comparison with other segment",
                "confidence": "medium",
                "evidences": [
                    {
                        "interval": {"start_sec": 0.0 if hid == "H1" else 22.0, "end_sec": 6.0 if hid == "H1" else 28.0},
                        "visual_fact": f"Observed key visual cue in {hid}.",
                        "relevance": "partial",
                    }
                ],
                "uncertainties": "Requires cross-segment comparison.",
            }
        else:
            report_args = {
                "status": "FOUND",
                "candidate_answer": "A",
                "confidence": "high",
                "evidences": [
                    {
                        "interval": {"start_sec": 10.0 if hid.startswith("F") else 0.0, "end_sec": 16.0 if hid.startswith("F") else 6.0},
                        "visual_fact": "Blue background verified at high resolution.",
                        "relevance": "direct",
                    }
                ],
                "uncertainties": "",
            }

        tc = _CompatToolCall(f"call_rep_{hid}_{turn}", "submit_report", json.dumps(report_args))
        return SimpleNamespace(choices=[SimpleNamespace(message=_CompatMessage(tool_calls=[tc]))])


class ScenarioFakeClient:
    def __init__(self, scenario: str) -> None:
        self.chat = SimpleNamespace(completions=ScenarioFakeCompletions(scenario))


def _run_scenario(
    scenario: str,
    question: str,
    force_overview: bool | None = None,
    scan_min_span_sec: float = 60.0,
    **coord_kwargs,
) -> dict:
    fake_client = ScenarioFakeClient(scenario)
    import vcs.function.base_observer as base_observer

    class _ToolFakeOpenAI:
        def __init__(self, *args, **kwargs):
            self.chat = fake_client.chat

    base_observer.OpenAI = _ToolFakeOpenAI
    os.environ["OPENAI_API_KEY"] = "mock-key"
    os.environ["OPENAI_API_BASE"] = "http://mock.local/v1"

    dispatcher = VCSDispatcher(agent_tool_call="return", strict_call=True, subject_registry=False)
    dispatcher.load_config(str(ROOT / "tool_configs" / "vcs_multi_agent.yaml"))

    coord = MultiAgentCoordinator(
        dispatcher=dispatcher,
        llm_client=fake_client,
        orchestrator_model="mock-orchestrator",
        actor_model="mock-actor",
        total_frame_budget=160,
        overview_frames=16,
        verify_reserve_frames=24,
        max_actor_turns=3,
        max_replans=1,
        conditional_overview=True,
        **coord_kwargs,
    )
    coord.actor_runner.scan_min_span_sec = float(scan_min_span_sec)
    return coord.run(
        question=question,
        video_path=str(VIDEO_PATH),
        duration_sec=30.0,
        session_id=scenario,
        force_overview=force_overview,
    )


def main() -> None:
    os.chdir(ROOT)
    _ensure_synthetic_video(VIDEO_PATH)
    shutil.rmtree(ROOT / "results" / "run_multi_agent", ignore_errors=True)

    # Case 1: Explicit timestamp skips overview and finishes directly
    out1 = _run_scenario("explicit_ts", "At 0:05, what color is shown?\n(A) Blue\n(B) Red")
    assert out1["overview_skipped_reason"] == "explicit_timestamp", out1
    assert out1["route"] == "SINGLE_HYPOTHESIS", out1
    assert out1["budget"]["overview_frames"] == 0, out1["budget"]
    assert out1["final_answer"] == "A", out1
    print("[PASS] Case 1 (Explicit timestamp -> conditional overview skip -> FINISH)")

    # Case 2: Multi-hypothesis -> Stitched Verify -> final answer B
    out2 = _run_scenario("stitched_verify", "Compare the color at the beginning and end.\n(A) Same\n(B) Different")
    assert out2["route"] == "MULTI_HYPOTHESIS", out2
    assert out2["budget"]["overview_frames"] > 0, out2["budget"]
    assert out2["has_stitched_verified"] is True, out2
    assert out2["budget"]["verify_frames"] > 0, out2["budget"]
    assert out2["final_answer"] == "B", out2
    print("[PASS] Case 2 (Overview -> 2 Actors -> STITCHED_VERIFY -> FINISH)")

    # Case 3: Falsification-first NOT_FOUND -> Fallback Replan on uncovered intervals
    out3 = _run_scenario("fallback_replan", "Where does the clue appear?\n(A) Middle\n(B) Nowhere")
    assert out3["replan_count"] == 1, out3
    assert out3["budget"]["fallback_frames"] > 0, out3["budget"]
    assert any(r["status"] == "NOT_FOUND" and r["candidate_answer"] is None for r in out3["actor_reports"]), out3
    assert out3["final_answer"] == "A", out3
    print("[PASS] Case 3 (NOT_FOUND anti-bias -> FALLBACK_REPLAN on uncovered gap -> FINISH)")

    # Case 4: High-level summarization -> DIRECT_ANSWER early exit from Overview
    out4 = _run_scenario("direct_answer", "What is the main topic of this video?\n(A) Color transition\n(B) Cooking")
    assert out4["route"] == "DIRECT_ANSWER", out4
    assert out4["budget"]["overview_frames"] > 0, out4["budget"]
    assert out4["budget"]["actor_frames"] == 0, out4["budget"]
    assert out4["budget"]["global_scan_frames"] == 0, out4["budget"]
    assert out4["actor_reports"] == [], out4["actor_reports"]
    assert out4["final_answer"] == "A", out4
    print("[PASS] Case 4 (Summarization -> Overview -> DIRECT_ANSWER early exit)")

    # Case 5: Detailed chronological summary -> GLOBAL_SCAN (no hypothesis splitting)
    out5 = _run_scenario(
        "global_scan",
        "Summarize the chronological progression in detail.\n(A) Static\n(B) Fades out\n(C) Blue then green",
    )
    assert out5["route"] == "GLOBAL_SCAN", out5
    assert out5["budget"]["overview_frames"] > 0, out5["budget"]
    assert out5["budget"]["global_scan_frames"] > 0, out5["budget"]
    assert out5["budget"]["actor_frames"] == 0, out5["budget"]
    assert out5["actor_reports"] == [], out5["actor_reports"]
    assert bool(out5["global_scan_observation"]) is True, out5
    assert out5["final_answer"] == "C", out5
    print("[PASS] Case 5 (Detailed summary -> GLOBAL_SCAN -> Chronological synthesis)")

    # Case 6: Guardrail rejects DIRECT_ANSWER when overview was disabled and no subtitles exist
    out6 = _run_scenario(
        "direct_answer_guardrail",
        "What is the main topic of this video?\n(A) Color transition\n(B) Cooking",
        force_overview=False,
    )
    assert out6["overview_skipped_reason"] == "disabled", out6
    assert out6["route"] != "DIRECT_ANSWER", out6
    assert out6["budget"]["global_scan_frames"] + out6["budget"]["actor_frames"] > 0, out6["budget"]
    print("[PASS] Case 6 (Guardrail rejects ungrounded DIRECT_ANSWER -> fallback to visual scan)")

    # Case 7: Overview caching across multiple questions on the same video
    fake_client_cache = ScenarioFakeClient("direct_answer")
    import vcs.function.base_observer as base_observer

    class _CacheFakeOpenAI:
        def __init__(self, *args, **kwargs):
            self.chat = fake_client_cache.chat

    base_observer.OpenAI = _CacheFakeOpenAI
    dispatcher_cache = VCSDispatcher(agent_tool_call="return", strict_call=True, subject_registry=False)
    dispatcher_cache.load_config(str(ROOT / "tool_configs" / "vcs_multi_agent.yaml"))
    coord_cache = MultiAgentCoordinator(
        dispatcher=dispatcher_cache,
        llm_client=fake_client_cache,
        orchestrator_model="mock-orchestrator",
        actor_model="mock-actor",
        total_frame_budget=160,
        overview_frames=16,
        verify_reserve_frames=24,
        max_actor_turns=3,
        max_replans=1,
        conditional_overview=True,
    )
    _ = coord_cache.run(question="Q1?\n(A) Blue\n(B) Red", video_path=str(VIDEO_PATH), duration_sec=30.0, session_id="c1")
    out_c2 = coord_cache.run(question="Q2?\n(A) Blue\n(B) Red", video_path=str(VIDEO_PATH), duration_sec=30.0, session_id="c2")
    assert fake_client_cache.chat.completions.overview_calls == 1, fake_client_cache.chat.completions.overview_calls
    assert out_c2["tool_call_logs"][0].get("cached") is True, out_c2["tool_call_logs"]
    print("[PASS] Case 7 (Overview caching reuses summary across same-video questions)")

    # Case 8: Strict DIRECT_ANSWER guardrail rejects local_event shortcut
    out8 = _run_scenario(
        "direct_answer_local_event",
        "What happens right after the beep?\n(A) Door opens\n(B) Lights off",
    )
    assert out8["route"] != "DIRECT_ANSWER", out8
    assert out8["budget"]["global_scan_frames"] + out8["budget"]["actor_frames"] > 0, out8["budget"]
    print("[PASS] Case 8 (Strict guardrail rejects DIRECT_ANSWER for query_type='local_event')")

    # Case 9: MCQ coercion converts refusal ('None of the above') into a valid option letter
    out9 = _run_scenario(
        "mcq_coercion",
        "Which option is correct?\nOptions: A. First, B. Second, C. Third, D. Fourth",
    )
    assert out9["final_answer"] == "B", out9
    print("[PASS] Case 9 (MCQ coercion converts non-letter refusal into single option letter)")

    # Case 10: Coarse-to-fine scan_observer cap preserves budget for Turn-2 dynamic_focus
    out10 = _run_scenario(
        "coarse_to_fine",
        "Find the exact color transition in this video.\n(A) Blue to green\n(B) Red to yellow",
        scan_min_span_sec=10.0,
    )
    actor_logs10 = [l for l in out10["tool_call_logs"] if l.get("phase") == "actor"]
    scan_logs10 = [l for l in actor_logs10 if l.get("tool_name") == "scan_observer"]
    df_logs10 = [l for l in actor_logs10 if l.get("tool_name") == "dynamic_focus"]
    assert len(scan_logs10) == 1, actor_logs10
    assert 0 < scan_logs10[0]["frames_used"] <= round(48 * 0.55), scan_logs10[0]
    assert len(df_logs10) == 1 and df_logs10[0]["frames_used"] > 0, df_logs10
    print("[PASS] Case 10 (Actor scan_observer cap reserves budget for Turn-2 dynamic_focus)")

    # Case 11: Zero-length interval auto-padding in VCSDispatcher._clip_interval
    from vcs.vcs_dispatcher import CallContext
    disp_pad = VCSDispatcher(agent_tool_call="return", strict_call=False)
    ctx_pad = CallContext(video_path=str(VIDEO_PATH), subtitles=None, duration_sec=30.0, min_span_sec=1e-6)
    assert disp_pad._clip_interval({"start_sec": 15.0, "end_sec": 15.0}, ctx_pad) == {"start_sec": 13.0, "end_sec": 17.0}
    assert disp_pad._clip_interval({"start_sec": 0.0, "end_sec": 0.0}, ctx_pad) == {"start_sec": 0.0, "end_sec": 4.0}
    assert disp_pad._clip_interval({"start_sec": 30.0, "end_sec": 30.0}, ctx_pad) == {"start_sec": 26.0, "end_sec": 30.0}
    assert disp_pad._clip_interval({"start_sec": 50.0, "end_sec": 60.0}, ctx_pad) is None
    print("[PASS] Case 11 (Zero-length interval auto-padding & out-of-bounds rejection)")

    # Case 12: Narrowed guardrail triggers on PARTIAL/weak evidence, skips blind ALL_NOT_FOUND
    out12 = _run_scenario(
        "auto_stitched_guardrail",
        "At 0:05, what color appears?\n(A) Blue\n(B) Green",
    )
    assert out12["has_stitched_verified"] is True, out12
    assert out12["budget"]["verify_frames"] > 0, out12["budget"]
    assert any(d.get("action") == "STITCHED_VERIFY_GUARDRAIL" for d in out12["decision_trace"]), out12["decision_trace"]
    assert out12["final_answer"] == "B", out12

    out12b = _run_scenario(
        "auto_stitched_guardrail_not_found",
        "At 0:05, what color appears?\n(A) Blue\n(B) Green",
    )
    assert out12b["has_stitched_verified"] is False, out12b
    assert out12b["budget"]["verify_frames"] == 0, out12b["budget"]
    print("[PASS] Case 12 (Guardrail triggers on PARTIAL/weak & skips blind ALL_NOT_FOUND)")

    # Case 13: BM25 subtitle retrieval locates late-video keywords instead of [:8000] truncation
    from vcs.multi_agent.orchestrator import _format_subtitles_for_planner
    long_subs = []
    for i in range(400):
        t0 = i * 4.0
        txt = (
            "The presenter talks about ordinary weather patterns and daily routine."
            if i != 370
            else "Suddenly the archaeologist opens the emerald compass vault near the waterfall."
        )
        long_subs.append({"start_time": t0, "end_time": t0 + 3.8, "subtitle": txt})
    bm25_out = _format_subtitles_for_planner(
        long_subs,
        question="What did the archaeologist open near the waterfall?",
        max_chars=3000,
    )
    assert "emerald compass vault" in bm25_out, bm25_out[:500]
    assert "BM25 retrieved" in bm25_out, bm25_out[:200]
    assert len(bm25_out) <= 3005, len(bm25_out)
    print("[PASS] Case 13 (BM25 subtitle retrieval finds late-video evidence past 8K chars)")

    # Case 14: Phase 1 Planner JSON parse retry & token usage telemetry
    out14 = _run_scenario(
        "planner_json_retry",
        "At 0:05, what color appears?\n(A) Blue\n(B) Red",
    )
    assert out14["plan_parse_failed"] is False, out14
    assert out14["route"] == "SINGLE_HYPOTHESIS", out14
    assert out14["usage"]["llm_calls"] >= 2, out14["usage"]
    assert out14["usage"]["prompt_tokens"] >= 320, out14["usage"]
    assert "real_gpu_frames" in out14["budget"] and "budget_overflow" in out14["budget"]
    print("[PASS] Case 14 (Phase 1 Planner JSON repair retry & token telemetry)")

    # Case 15: Ablation switches (routing, parallel actors, stitched verify, overview cache)
    out15_route = _run_scenario(
        "direct_answer",
        "What is the main topic?\n(A) Color transition\n(B) Cooking",
        enable_routing=False,
    )
    assert out15_route["route"] != "DIRECT_ANSWER", out15_route["route"]

    out15_seq = _run_scenario(
        "stitched_verify",
        "Compare beginning and end.\n(A) Same\n(B) Different",
        enable_parallel_actors=False,
        enable_stitched_verify=False,
    )
    assert out15_seq["route"] == "SINGLE_HYPOTHESIS", out15_seq["route"]
    assert out15_seq["has_stitched_verified"] is False, out15_seq

    # Overview cache disabled must call overview_observer twice on same video
    fake_nc = ScenarioFakeClient("direct_answer")
    import vcs.function.base_observer as base_observer_nc
    class _NoCacheOpenAI:
        def __init__(self, *args, **kwargs):
            self.chat = fake_nc.chat
    base_observer_nc.OpenAI = _NoCacheOpenAI
    disp_nc = VCSDispatcher(agent_tool_call="return", strict_call=True, subject_registry=False)
    disp_nc.load_config(str(ROOT / "tool_configs" / "vcs_multi_agent.yaml"))
    coord_nc = MultiAgentCoordinator(
        dispatcher=disp_nc,
        llm_client=fake_nc,
        orchestrator_model="mock-orchestrator",
        actor_model="mock-actor",
        total_frame_budget=160,
        overview_frames=16,
        verify_reserve_frames=24,
        enable_overview_cache=False,
    )
    coord_nc.run(question="Q1?\n(A) Blue\n(B) Red", video_path=str(VIDEO_PATH), duration_sec=30.0, session_id="nc1")
    out_nc2 = coord_nc.run(question="Q2?\n(A) Blue\n(B) Red", video_path=str(VIDEO_PATH), duration_sec=30.0, session_id="nc2")
    assert fake_nc.chat.completions.overview_calls == 2, fake_nc.chat.completions.overview_calls
    assert out_nc2["budget"]["cached_overview_frames"] == 0, out_nc2["budget"]
    assert out_nc2["budget"]["real_gpu_frames"] == out_nc2["budget"]["total_frames_used"], out_nc2["budget"]
    print("[PASS] Case 15 (Ablation switches: routing, parallel actors, stitched verify, overview cache)")

    # Verify CLI runner end-to-end import + single-video invocation with monkeypatched build_llm_client
    import eval.infer_bench_multi_agent as runner_mod
    runner_mod.build_llm_client = lambda **kwargs: ScenarioFakeClient("explicit_ts")
    res = runner_mod.main(
        [
            "--video_path",
            str(VIDEO_PATH),
            "--question",
            "At 0:05, what color is shown? (A) Blue (B) Red",
            "--model_name_or_path",
            "mock-orch",
            "--custom_name",
            "smoke",
            "--verbose",
        ]
    )
    assert Path(res["save_dir"]).exists()
    print(f"[PASS] CLI Runner Smoke Test -> {res['save_dir']}")


if __name__ == "__main__":
    main()
