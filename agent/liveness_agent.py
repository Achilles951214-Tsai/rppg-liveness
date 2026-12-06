"""
rPPG 真人偵測 agent (只需要標準函式庫 + openai, 可在課程伺服器執行)

  LLM 不直接看影片, 而是像鑑識人員一樣自己決定怎麼調查: 選臉部區域、演算法、
  頻帶與時間片段, 比較各區域是否一致, 並自己決定何時證據已經足夠, 最後下結論:
      live / not_live / inconclusive
  結論要附上引用的工具數字 (evidence); validator 查證這些數字是否真的出自工具結果,
  不符就把違規訊息回饋給 LLM 修正 (Generate -> Validate -> Repair, 與 Lab 1 相同)。

  兩種模式:
    free   (預設) 結論由 LLM 決定, validator 只查證引用的數字
    strict        舊版做法, validator 另外規定什麼情況必須判什麼 (供比較)

  python liveness_agent.py                       # 全部影片, 真實 LLM, free 模式
  python liveness_agent.py --model llama3.1:8b --strict
  python liveness_agent.py --mock                # 不呼叫 LLM, 用固定腳本測流程

  需要同資料夾的 tools.py、validators.py、evidence.json (v2)、labels.json。
"""
import argparse
import json
import os
import re
import time

from tools import STABLE_RATIO, Tools
from validators import format_violations_for_llm, validate_facts, validate_strict

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_TOOL_CALLS, MAX_ATTEMPTS = 10, 3
MAX_REPLIES = MAX_TOOL_CALLS + MAX_ATTEMPTS + 3     # 另外容許 3 次格式錯誤的回覆


# ---------------------------------------------------------------- 提示詞
SYSTEM_BASE = """You are a video-forensics agent deciding whether the face in a video belongs to a live human, using remote photoplethysmography (rPPG): a live face shows a faint, steady colour pulse at the heart rate (42-240 BPM). Photos, masks and many synthetic faces have no such pulse.
You cannot see the video. You investigate by calling tools, one per reply, and YOU decide what to check next and when you have enough evidence.

The evidence has several pulse signals per video:
  regions: forehead, left_cheek, right_cheek, combined (all three regions averaged)
  methods: POS, CHROM (both cancel brightness changes), GREEN (green channel only, simplest, most sensitive to lighting)

Reply with ONE JSON object and nothing else. Every reply has a "why": one sentence on why you take this step.
  {"action": "video_info", "why": "..."}
  {"action": "scan", "args": {"region": "forehead", "method": "POS", "low_bpm": 42, "high_bpm": 240, "start_s": 0, "end_s": 40, "win_s": 10}, "why": "..."}   (all args optional; defaults: combined, POS, full band, whole video)
  {"action": "compare_regions", "args": {"method": "POS", "start_s": 0, "end_s": 40}, "why": "..."}   (scans every region with one method)
  {"action": "disturbance_timeline", "why": "..."}   (brightness change and head motion per second)
  {"action": "final", "answer": {"verdict": "live" | "not_live" | "inconclusive", "bpm": number or null, "confidence": 0..1, "explanation": "...", "evidence": [{"call_id": 3, "field": "median_bpm", "value": 72}]}, "why": "..."}

Every tool result has a call_id. In "evidence", cite single values (not lists) exactly as a tool returned them; every evidence item needs all three keys call_id, field and value. For "live", bpm must be one of the heart rates you cite.

Evidence standard for "live": you may investigate any region, method, band and segment, but a "live" verdict must cite a scan of region "combined" with method POS or CHROM over the whole video and the full 42-240 BPM band (omit start_s, end_s, low_bpm and high_bpm), and that scan must report stable_pulse_found=true. Short segments, single regions and narrowed bands can look like a pulse by chance, so they cannot support "live" on their own.

Hints:
- A peak at the edge of the band (peak_at_band_edge=true), typically 42-55 BPM, is usually head motion or speech, not a pulse; try a narrower band (e.g. 55-180) or a calm segment from disturbance_timeline.
- A real pulse should appear at about the same BPM in different regions and methods; noise usually does not.
- win_s must be at least 10 s. stable_pulse_found needs at least 5 windows (windows start 1 s apart), i.e. a segment at least win_s + 4 seconds long (14 s with win_s=10); with too_few_windows=true the stability numbers mean nothing.
- You have at most {max_tools} tool calls."""

FREE_RULES = """
You decide the verdict yourself, based on the evidence you gathered:
- live: you found a heart-rate pulse you trust.
- not_live: you believe there is no pulse, i.e. the face is not a live human.
- inconclusive: the evidence is too weak or too disturbed to decide.
The validator only checks that the numbers you cite really came from the tools; it does not tell you which verdict to choose."""

STRICT_RULES = """
Verdict rules (enforced by the validator):
- live requires a scan with stable_pulse_found=true, band at least 60 BPM wide and at least 5 windows; report its median_bpm.
- not_live means: video_info shows no quality_flags and there is still no stable pulse (to cite the flags, cite n_quality_flags; quality_flags itself is a list and cannot be cited).
- inconclusive means: no stable pulse, but quality_flags show the video is too degraded to tell."""


def system_prompt(strict):
    return SYSTEM_BASE.replace("{max_tools}", str(MAX_TOOL_CALLS)) + (STRICT_RULES if strict else FREE_RULES)


# ---------------------------------------------------------------- LLM
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


def strip_think(text):
    """移除 qwen3 這類模型的 <think>...</think> 思考內容。

    有些模板把 <think> 放在提示裡, 回覆只剩 </think>: 只保留最後一個 </think> 之後的內容。
    沒有收尾的 <think> 視為被截斷, 之後全部丟掉。
    """
    text = _THINK.sub("", text or "")
    close = text.rfind("</think>")
    if close >= 0:
        text = text[close + len("</think>"):]
    cut = text.find("<think>")
    return text if cut < 0 else text[:cut]


def max_tokens_for(model):
    """會先輸出思考內容的模型 (qwen3) 需要較長的回覆上限, 否則思考還沒結束就被截斷。"""
    return 4096 if model.lower().startswith("qwen3") else 500


def parse_json(text):
    """取出回覆中第一個含 "action" 的 JSON 物件。

    先移除思考內容 (裡面常有範例 JSON); 模型也常在 JSON 前後加說明文字、包在 ``` 裡,
    或一次輸出好幾個物件; 從每個 '{' 嘗試解析, 可以容忍這些情況, 但不會去修改 JSON 本身的內容。
    """
    text = strip_think(text)
    dec = json.JSONDecoder()
    first = None
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = dec.raw_decode(text[i:])
        except ValueError:
            continue
        if isinstance(obj, dict):
            if "action" in obj:
                return obj
            first = first or obj
    return first


class RealLLM:
    def __init__(self, model):
        from openai import OpenAI
        self.model = model
        self.client = OpenAI(base_url=os.getenv("LLM_BASE_URL", "http://127.0.0.1:8000/v1"),
                             api_key=os.getenv("LLM_API_KEY", "classroom-internal"),
                             timeout=120, max_retries=0)

    def __call__(self, messages):
        r = self.client.chat.completions.create(model=self.model, messages=messages,
                                                temperature=0.0, max_tokens=max_tokens_for(self.model),
                                                stream=False)
        return r.choices[0].message.content


class MockLLM:
    """固定腳本, 用來在沒有 LLM 的環境測試流程:
    video_info -> compare_regions -> 整段三區合併 POS -> (沒找到心跳再試 CHROM) -> 下結論。"""

    def __call__(self, messages):
        results = [json.loads(m["content"][len("TOOL RESULT: "):].split("\n")[0]) for m in messages
                   if m["role"] == "user" and m["content"].startswith("TOOL RESULT: ")]
        if len(results) == 0:
            return '{"action": "video_info", "why": "check video quality first"}'
        if len(results) == 1:
            return '{"action": "compare_regions", "why": "see which region carries a pulse"}'
        if len(results) == 2:
            return json.dumps({"action": "scan", "args": {"region": "combined", "method": "POS"},
                               "why": "full-video combined scan, as the evidence standard requires"})
        if len(results) == 3 and not results[2].get("stable_pulse_found"):
            return json.dumps({"action": "scan", "args": {"region": "combined", "method": "CHROM"},
                               "why": "POS found no stable pulse; try CHROM"})
        info, scan = results[0], results[-1]
        cid = scan["call_id"]
        if scan.get("stable_pulse_found"):
            ans = {"verdict": "live", "bpm": scan["median_bpm"],
                   "evidence": [{"call_id": cid, "field": "median_bpm", "value": scan["median_bpm"]}]}
        else:
            verdict = "inconclusive" if info.get("quality_flags") else "not_live"
            ans = {"verdict": verdict, "bpm": None,
                   "evidence": [{"call_id": cid, "field": "stable_pulse_found", "value": False}]}
        ans.update(confidence=0.7, explanation="Scripted mock answer based on the best-region scan.")
        return json.dumps({"action": "final", "answer": ans, "why": "scripted"})


# ---------------------------------------------------------------- agent loop
def _sequence_item(tool, result):
    """工具呼叫的摘要字串, 用來比較不同影片的調查步驟是否不同。"""
    if "error" in result:
        return f"{tool}|error"
    band, seg = result.get("band_bpm"), result.get("segment_s")
    return "|".join([tool, result.get("region", ""), result.get("method", ""),
                     f"{band[0]}-{band[1]}" if band else "",
                     f"{seg[0]:g}-{seg[1]:g}" if seg else ""])


def run_agent(name, ev, llm, strict=False):
    tools = Tools(ev)
    validate = validate_strict if strict else validate_facts
    messages = [{"role": "system", "content": system_prompt(strict)},
                {"role": "user", "content": f"Investigate video '{name}'."}]
    log = {"video": name, "mode": "strict" if strict else "free", "steps": [], "attempts": 0,
           "n_tool_calls": 0, "accepted": False, "final": None, "tool_sequence": []}
    for _ in range(MAX_REPLIES):
        try:
            raw = llm(messages)
        except Exception as e:
            log["error"] = f"{type(e).__name__}: {e}"
            break
        # 思考內容不放回對話: context 只有 16k, 每輪都帶著會很快塞滿 (原始回覆仍記在 log)
        messages.append({"role": "assistant", "content": strip_think(raw)})
        act = parse_json(raw)
        if not isinstance(act, dict) or "action" not in act:
            fb = 'ERROR: reply was not a JSON object with an "action" key.'
            log["steps"].append({"raw": raw, "feedback": fb, "code": "json_parse_error"})
        elif str(act["action"]).strip().lower() == "final":
            log["attempts"] += 1
            try:
                viol = validate(act.get("answer"), tools)
            except Exception as e:       # validator 的 bug 不能讓整批影片中斷
                viol = [{"code": "validator_error",
                         "message": f"the answer could not be checked ({type(e).__name__}); "
                                    "send it again in the documented format"}]
            log["steps"].append({"final_attempt": act.get("answer"), "why": act.get("why"),
                                 "violations": viol})
            if not viol:
                log["accepted"], log["final"] = True, act["answer"]
                break
            if log["attempts"] >= MAX_ATTEMPTS:
                break
            fb = format_violations_for_llm(viol)
        else:
            if log["n_tool_calls"] >= MAX_TOOL_CALLS:
                log["steps"].append({"tool": act["action"], "why": act.get("why"),
                                     "code": "tool_budget_exhausted"})
                log["error"] = "tool budget exhausted without a final answer"
                break
            result = tools.call(act["action"], act.get("args"))
            log["n_tool_calls"] += 1
            log["steps"].append({"tool": act["action"], "args": act.get("args"),
                                 "why": act.get("why"), "result": result})
            log["tool_sequence"].append(_sequence_item(act["action"], result))
            fb = "TOOL RESULT: " + json.dumps(result)
            if log["n_tool_calls"] == MAX_TOOL_CALLS:
                fb += "\nThat was your last tool call. Give your final answer now."
        messages.append({"role": "user", "content": fb})
    # 沒有通過 validator 的結論一律不採用
    log["verdict"] = log["final"]["verdict"] if log["accepted"] else "agent_failed"
    return log


def baseline(ev):
    """固定規則對照組: 三區合併 + POS 全頻帶掃一次 (與最初的 rppg_liveness.py 相同)。"""
    return "live" if Tools(ev).scan()["stable_window_ratio"] >= STABLE_RATIO else "not_live"


def load_evidence(path):
    """讀 v2 證據檔, 回傳 {影片名稱: 證據}。舊格式沒有多條訊號, 新工具無法使用。"""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or data.get("version") != 2:
        raise SystemExit("evidence.json 是舊格式, 請在本機重新執行 export_evidence.py 後再上傳")
    return data["videos"]


def violation_counts(logs):
    """統計所有影片中每種違規代碼出現的次數 (含 json_parse_error), 由多到少排序。"""
    counts = {}
    for log in logs:
        for step in log["steps"]:
            codes = [x["code"] for x in step.get("violations", [])]
            if "code" in step:
                codes.append(step["code"])
            for c in codes:
                counts[c] = counts.get(c, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


def summarize(logs, labels):
    """一個模型 x 一種模式的總結。

    false_reject = 真人被判非真人; false_accept = 假臉被判真人;
    rejections = 被 validator 退回的結論次數; distinct_sequences = 所有影片中出現幾種
    不同的調查步驟 (全部相同代表 LLM 其實沒有在做決定)。
    """
    n = len(logs)
    truth = [labels.get(l["video"]) for l in logs]
    verdicts = [l["verdict"] for l in logs]
    return {
        "n_videos": n,
        "correct": sum(v == t for v, t in zip(verdicts, truth)),
        "false_reject": sum(v == "not_live" and t == "live" for v, t in zip(verdicts, truth)),
        "false_accept": sum(v == "live" and t == "not_live" for v, t in zip(verdicts, truth)),
        "inconclusive": verdicts.count("inconclusive"),
        "failed": verdicts.count("agent_failed"),
        "mean_tool_calls": round(sum(l["n_tool_calls"] for l in logs) / n, 2) if n else 0,
        "rejections": sum(bool(s.get("violations")) for l in logs for s in l["steps"]),
        "mean_seconds": round(sum(l["seconds"] for l in logs) / n, 2) if n else 0,
        "distinct_sequences": len({"\n".join(l["tool_sequence"]) for l in logs}),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5:7b")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--strict", action="store_true", help="舊版規則把關 (供比較)")
    ap.add_argument("--only", help="只跑名稱包含此字串的影片")
    a = ap.parse_args()

    evidence = load_evidence(os.path.join(HERE, "evidence.json"))
    labels = json.load(open(os.path.join(HERE, "labels.json"), encoding="utf-8"))
    llm = MockLLM() if a.mock else RealLLM(a.model)
    mode = "strict" if a.strict else "free"
    tag = ("mock" if a.mock else a.model.replace(":", "_")) + "_" + mode
    logs = []
    print(f"{'video':22s} {'truth':9s} {'baseline':9s} {'agent':13s} tools tries  sec")
    for name, ev in evidence.items():
        if a.only and a.only not in name:
            continue
        t0 = time.time()
        log = run_agent(name, ev, llm, strict=a.strict)
        log.update(truth=labels.get(name), baseline=baseline(ev), seconds=round(time.time() - t0, 1))
        logs.append(log)
        print(f"{name:22s} {log['truth']:9s} {log['baseline']:9s} {log['verdict']:13s} "
              f"{log['n_tool_calls']:5d} {log['attempts']:5d} {log['seconds']:5.1f}", flush=True)

    summary = summarize(logs, labels)
    base_correct = sum(l["baseline"] == l["truth"] for l in logs)
    print(f"\nbaseline (fixed rule): {base_correct} correct of {len(logs)}")
    print("agent:", ", ".join(f"{k}={v}" for k, v in summary.items()))
    rejections = violation_counts(logs)
    print("rejections by code:", ", ".join(f"{k}={c}" for k, c in rejections.items()) or "none")
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    out = os.path.join(HERE, "results", f"agent_{tag}.json")
    json.dump({"model": tag, "mode": mode, "summary": summary, "baseline_correct": base_correct,
               "rejections_by_code": rejections, "runs": logs},
              open(out, "w"), indent=1)
    print("saved", out)


if __name__ == "__main__":
    main()
