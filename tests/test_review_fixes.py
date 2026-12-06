"""最終審查找到的問題: 每一項先重現 (RED) 再修正。"""
import json

import liveness_agent as la
from tools import Tools
from validators import validate_facts, validate_strict


def ans(cid=1, field="median_bpm", value=72, verdict="live", bpm=72):
    return {"verdict": verdict, "bpm": bpm, "confidence": 0.8,
            "explanation": "Forehead POS shows a steady 72 BPM peak.",
            "evidence": [{"call_id": cid, "field": field, "value": value}]}


def scanned(ev, **args):
    t = Tools(ev)
    t.call("scan", args or {"region": "combined", "method": "CHROM"})
    return t


# 1. 不可雜湊的 call_id / field 讓整批中斷
def test_list_call_id_is_a_violation_not_a_crash(synthetic_evidence):
    v = validate_facts(ans(cid=[1]), scanned(synthetic_evidence))
    assert [x["code"] for x in v] == ["bad_evidence_item"]


def test_list_field_name_is_a_violation_not_a_crash(synthetic_evidence):
    v = validate_facts(ans(field=["median_bpm"]), scanned(synthetic_evidence))
    assert [x["code"] for x in v] == ["bad_evidence_item"]


def test_validator_exception_becomes_violation(synthetic_evidence, monkeypatch):
    def boom(answer, tools):
        raise RuntimeError("bug")
    monkeypatch.setattr(la, "validate_facts", boom)
    llm = iter(['{"action":"final","why":"x","answer":{}}'] * 5)
    log = la.run_agent("v", synthetic_evidence, lambda m: next(llm))
    assert log["verdict"] == "agent_failed"
    assert log["steps"][0]["violations"][0]["code"] == "validator_error"


# 2. 加了引號的 call_id
def test_quoted_call_id_accepted(synthetic_evidence):
    assert validate_facts(ans(cid="1"), scanned(synthetic_evidence)) == []


# 3. 嚴格模式要重現舊版: 頭部移動量不算品質警示
def test_strict_ignores_head_motion_flag(synthetic_evidence):
    synthetic_evidence["motion_pct"] = [3.0] * 30          # 只有 high_head_motion
    t = scanned(synthetic_evidence, region="combined")       # 雜訊, 沒有心跳
    a = ans(field="stable_pulse_found", value=False, verdict="not_live", bpm=None)
    assert validate_strict(a, t) == []


# 4. 超大數字
def test_overflow_argument_is_an_error(synthetic_evidence):
    r = Tools(synthetic_evidence).call("scan", {"low_bpm": float("inf")})
    assert "error" in r


def test_overflow_from_json_number(synthetic_evidence):
    args = json.loads('{"high_bpm": 1e400}')
    assert "error" in Tools(synthetic_evidence).call("scan", args)


# 5. qwen3 的模板把 <think> 放在提示裡, 回覆只有 </think>
def test_only_closing_think_tag():
    text = 'I might call {"action": "scan"} but first...</think>\n{"action": "video_info", "why": "x"}'
    assert la.parse_json(text)["action"] == "video_info"
    assert "scan" not in la.strip_think(text)


# 6. 大寫的 Final
def test_capitalised_final_is_a_final_answer(synthetic_evidence):
    final = json.dumps({"action": "Final", "why": "x",
                        "answer": ans(verdict="live", bpm=72)})
    llm = iter(['{"action":"scan","args":{"region":"combined","method":"CHROM"},"why":"a"}', final])
    log = la.run_agent("v", synthetic_evidence, lambda m: next(llm))
    assert log["accepted"] and log["n_tool_calls"] == 1
