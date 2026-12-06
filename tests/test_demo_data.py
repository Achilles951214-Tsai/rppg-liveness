import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "demo"))
import build_demo_data as bd  # noqa: E402


def _run(video, verdict="live"):
    return {"video": video, "verdict": verdict, "baseline": "live", "seconds": 3.0,
            "n_tool_calls": 2, "attempts": 1, "mode": "free",
            "final": {"verdict": verdict, "bpm": 72, "evidence": []},
            "steps": [{"tool": "scan", "args": {"region": "combined"}, "why": "w",
                       "result": {"call_id": 1, "median_bpm": 72}},
                      {"final_attempt": {"verdict": verdict}, "why": "x", "violations": []},
                      {"raw": "x" * 5000, "feedback": "f", "code": "json_parse_error"}]}


def test_build_structure(synthetic_evidence):
    ev = {"real_tsai_01": synthetic_evidence, "fake_photo_tsai_01": synthetic_evidence}
    labels = {"real_tsai_01": "live", "fake_photo_tsai_01": "not_live"}
    results = {("qwen3-14b", "free"): {"summary": {"correct": 1}, "baseline_correct": 1,
                                        "runs": [_run("real_tsai_01"), _run("fake_photo_tsai_01", "not_live")]}}
    d = bd.build(ev, labels, results)

    v = d["videos"]["real_tsai_01"]
    assert v["truth"] == "live" and v["category"] == "self_real"
    assert set(v["signals"]) == {"combined/POS", "combined/CHROM"}
    assert v["video_file"] == "videos/real_tsai_01.webm"
    assert d["videos"]["fake_photo_tsai_01"]["category"] == "photo_attack"

    assert d["combos"] == [{"key": "qwen3-14b|free", "model": "qwen3-14b", "mode": "free"}]
    run = d["runs"]["qwen3-14b|free"]["real_tsai_01"]
    assert [s["kind"] for s in run["steps"]] == ["tool", "final", "bad_reply"]
    assert len(run["steps"][2]["raw"]) <= 300                     # 格式錯誤的原始回覆截短
    assert d["summaries"]["qwen3-14b|free"]["correct"] == 1


def test_categories():
    c = bd.category
    assert c("real_tsai_03") == "self_real_dark"
    assert c("real_marta") == "web_real"
    assert c("fake_screen_tsai_01") == "replay_attack"
    assert c("fake_deepfake_kim") == "web_fake"
    assert c("test_live") == "synthetic"


def test_write_js(tmp_path):
    p = tmp_path / "data.js"
    bd.write_js({"a": 1}, str(p))
    text = p.read_text(encoding="utf-8")
    assert text.startswith("window.DEMO_DATA = ") and json.loads(text[len("window.DEMO_DATA = "):-2]) == {"a": 1}
