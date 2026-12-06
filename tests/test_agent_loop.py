import json

import pytest

import liveness_agent as la


def scripted(replies):
    """依序回傳 replies, 用完後重複最後一個。"""
    it = iter(replies)
    last = [None]

    def llm(messages):
        try:
            last[0] = next(it)
        except StopIteration:
            pass
        return last[0]
    return llm


def final(verdict="live", bpm=72, cite=(1, "median_bpm", 72)):
    return json.dumps({"action": "final", "why": "enough evidence",
                       "answer": {"verdict": verdict, "bpm": bpm, "confidence": 0.8,
                                  "explanation": "Forehead POS shows a steady pulse.",
                                  "evidence": [{"call_id": cite[0], "field": cite[1],
                                                "value": cite[2]}]}})


SCAN_FOREHEAD = '{"action":"scan","args":{"region":"combined","method":"CHROM"},"why":"start"}'  # 整段三區合併


def test_repair_then_accept(synthetic_evidence):
    llm = scripted([SCAN_FOREHEAD, final(cite=(1, "median_bpm", 90)), final()])
    log = la.run_agent("v", synthetic_evidence, llm)
    assert log["accepted"] and log["attempts"] == 2 and log["verdict"] == "live"
    assert log["steps"][0]["why"] == "start"
    assert log["steps"][1]["violations"][0]["code"] == "value_mismatch"
    assert log["mode"] == "free"


def test_tool_budget_exhausted_fails(synthetic_evidence):
    log = la.run_agent("v", synthetic_evidence, scripted(['{"action":"video_info","why":"x"}'] * 20))
    assert log["verdict"] == "agent_failed" and log["n_tool_calls"] == la.MAX_TOOL_CALLS == 10


def test_repair_limit_fails(synthetic_evidence):
    llm = scripted([SCAN_FOREHEAD] + [final(bpm=99)] * 5)
    log = la.run_agent("v", synthetic_evidence, llm)
    assert log["verdict"] == "agent_failed" and log["attempts"] == la.MAX_ATTEMPTS == 3


def test_bad_json_is_recorded_and_bounded(synthetic_evidence):
    log = la.run_agent("v", synthetic_evidence, scripted(["I think it is live."] * 50))
    assert log["verdict"] == "agent_failed"
    assert any(s.get("code") == "json_parse_error" for s in log["steps"])
    assert len(log["steps"]) <= la.MAX_REPLIES


def test_free_mode_accepts_not_live_with_flags(synthetic_evidence):
    synthetic_evidence["bits_per_pixel"] = 0.01
    llm = scripted(['{"action":"scan","why":"default"}',
                    final("not_live", None, (1, "stable_pulse_found", False))])
    assert la.run_agent("v", synthetic_evidence, llm)["verdict"] == "not_live"


def test_strict_mode_rejects_same_answer(synthetic_evidence):
    synthetic_evidence["bits_per_pixel"] = 0.01
    llm = scripted(['{"action":"scan","why":"default"}',
                    final("not_live", None, (1, "stable_pulse_found", False))])
    log = la.run_agent("v", synthetic_evidence, llm, strict=True)
    assert log["mode"] == "strict" and log["verdict"] == "agent_failed"
    assert log["steps"][1]["violations"][0]["code"] == "not_live_with_quality_flags"


def test_tool_sequence_records_choices(synthetic_evidence):
    llm = scripted(['{"action":"video_info","why":"a"}',
                    '{"action":"scan","args":{"region":"forehead","method":"CHROM","low_bpm":55},"why":"b"}',
                    final(cite=(2, "median_bpm", None))])
    log = la.run_agent("v", synthetic_evidence, llm)
    assert log["tool_sequence"][0].startswith("video_info")
    assert log["tool_sequence"][1].startswith("scan|forehead|CHROM|55-240|0")


def test_old_evidence_rejected(tmp_path):
    p = tmp_path / "evidence.json"
    p.write_text(json.dumps({"vid": {"pulse": [0.0] * 10}}))
    with pytest.raises(SystemExit):
        la.load_evidence(str(p))


def test_v2_evidence_loaded(tmp_path, synthetic_evidence):
    p = tmp_path / "evidence.json"
    p.write_text(json.dumps({"version": 2, "videos": {"vid": synthetic_evidence}}))
    assert la.load_evidence(str(p))["vid"]["signals"]["forehead/POS"]


def test_mock_llm_runs_end_to_end(synthetic_evidence):
    log = la.run_agent("v", synthetic_evidence, la.MockLLM())
    assert log["accepted"] and log["verdict"] == "live"
    assert log["n_tool_calls"] >= 3
