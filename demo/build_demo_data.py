"""
把證據檔與 agent 結果檔打包成 demo 網頁用的 data.js (只用標準函式庫, 可在課程伺服器執行)。

  python build_demo_data.py --agent-dir ~/rppg_agent --out data.js

網頁以 <script src="data.js"> 載入, 直接雙擊 index.html 就能用, 不需要架伺服器。
"""
import argparse
import json
import os
import statistics

MODELS = ("llama3.1_8b", "qwen2.5_7b", "qwen3-14b")
MODES = ("free", "strict")
RAW_LIMIT = 300            # 格式錯誤的原始回覆只留前 300 字


def category(name):
    if name.startswith("real_tsai_03"):
        return "self_real_dark"
    if name.startswith("real_tsai"):
        return "self_real"
    if name.startswith("real_"):
        return "web_real"
    if name.startswith("fake_photo"):
        return "photo_attack"
    if name.startswith("fake_screen"):
        return "replay_attack"
    if name.startswith("fake_"):
        return "web_fake"
    return "synthetic"


def _video(name, ev, truth):
    return {
        "truth": truth,
        "category": category(name),
        "video_file": f"videos/{name}.webm",
        "info": {k: ev.get(k) for k in ("duration_s", "fps", "width", "height",
                                         "bits_per_pixel", "face_detect_rate")},
        "lum_median": statistics.median(ev["lum_pct"]) if ev.get("lum_pct") else None,
        "motion_median": statistics.median(ev["motion_pct"]) if ev.get("motion_pct") else None,
        "pulse_hz": ev["pulse_hz"],
        "signals": {k: v for k, v in ev["signals"].items() if k in ("combined/POS", "combined/CHROM")},
    }


def _step(s):
    if "tool" in s:
        return {"kind": "tool", "tool": s["tool"], "args": s.get("args"), "why": s.get("why"),
                "result": s.get("result"), "code": s.get("code")}
    if "final_attempt" in s:
        return {"kind": "final", "answer": s.get("final_attempt"), "why": s.get("why"),
                "violations": s.get("violations") or []}
    return {"kind": "bad_reply", "raw": (s.get("raw") or "")[:RAW_LIMIT], "code": s.get("code")}


def _run(r):
    return {"verdict": r["verdict"], "baseline": r.get("baseline"), "seconds": r.get("seconds"),
            "n_tool_calls": r.get("n_tool_calls"), "attempts": r.get("attempts"),
            "final": r.get("final"), "error": r.get("error"),
            "steps": [_step(s) for s in r["steps"]]}


def build(evidence, labels, results):
    """evidence: {video: ev}; labels: {video: live|not_live}; results: {(model, mode): result file}."""
    out = {"videos": {n: _video(n, e, labels.get(n)) for n, e in evidence.items()},
           "combos": [], "runs": {}, "summaries": {}, "baseline_correct": None}
    for (model, mode), res in results.items():
        key = f"{model}|{mode}"
        out["combos"].append({"key": key, "model": model, "mode": mode})
        out["runs"][key] = {r["video"]: _run(r) for r in res["runs"]}
        out["summaries"][key] = res.get("summary", {})
        out["baseline_correct"] = res.get("baseline_correct", out["baseline_correct"])
    return out


def write_js(data, path):
    with open(path, "w", encoding="utf-8") as f:
        f.write("window.DEMO_DATA = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent-dir", default=".")
    ap.add_argument("--out", default="data.js")
    ap.add_argument("--models", nargs="+", default=list(MODELS),
                    help="結果檔名中的模型標籤, 例如 qwen3-14b; 本機開發可用 mock")
    a = ap.parse_args()
    d = os.path.expanduser(a.agent_dir)
    evidence = json.load(open(os.path.join(d, "evidence.json"), encoding="utf-8"))["videos"]
    labels = json.load(open(os.path.join(d, "labels.json"), encoding="utf-8"))
    results = {}
    for m in a.models:
        for md in MODES:
            p = os.path.join(d, "results", f"agent_{m}_{md}.json")
            if os.path.exists(p):
                results[(m, md)] = json.load(open(p, encoding="utf-8"))
    data = build(evidence, labels, results)
    write_js(data, a.out)
    print(f"{a.out}: {len(data['videos'])} videos, {len(results)} combos, "
          f"{os.path.getsize(a.out) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
