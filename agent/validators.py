"""
結論驗證器 (只用標準函式庫)。

validate_facts : 查證模式 (預設)。只檢查結論引用的數字是否真的出自工具結果,
                 結論本身由 LLM 決定。
validate_strict: 嚴格模式 (舊版做法, 供比較)。查證之外, 再加上舊版三條結論規則。

兩者都回傳違規列表 [{"code", "message"}, ...] (格式與 Lab 1 validator 相同;
message 為英文, 直接回饋給 LLM); 空列表 = 通過。

代碼:
  結構   structure_error, invalid_verdict, explanation_too_short, invalid_confidence, no_evidence
  引用   bad_evidence_item, unknown_call_id, cited_error_result, unknown_field, list_field,
         missing_value, value_mismatch, live_without_bpm_citation, bpm_mismatch
  證據標準 live_without_full_scan
  嚴格模式 no_scan, live_without_support, not_live_with_quality_flags,
         not_live_contradicts_pulse, inconclusive_but_pulse_found, inconclusive_but_quality_good
"""
import json

VERDICTS =("live", "not_live", "inconclusive")
MIN_BAND_BPM, MIN_WINDOWS = 60, 5        # 嚴格模式: 防止靠縮小頻帶「湊」出心跳
# 證據標準: 「真人」必須引用一次整段影片 (>= 90%)、三區合併、POS 或 CHROM、完整頻帶 42-240 BPM
# 且找到穩定心跳的掃描。LLM 可以自由挑區域、片段與頻帶來調查, 但每支影片約有 140 種掃描組合,
# 只要挑得夠多, 假臉也總能「撿到」一次像心跳的掃描 (多重比較); 實測中連縮小頻帶都能讓假臉通過
# (把雜訊真正的最高峰排除在外)。整段、全頻帶的掃描才分得開真人與假臉。
FULL_SCAN_COVERAGE, FULL_SCAN_METHODS, FULL_BAND = 0.9, ("POS", "CHROM"), [42, 240]
CITATION_CODES = ("bad_evidence_item", "unknown_call_id", "cited_error_result",
                  "unknown_field", "list_field", "missing_value", "value_mismatch")
# 引用列表被退回時建議改引用的單一數值欄位 (llama3.1:8b 幾乎都引用 quality_flags, 舊訊息沒給替代方案,
# 它就一再引用同一個列表)
LIST_ALTERNATIVES = {"quality_flags": "n_quality_flags", "bpm_per_window": "median_bpm"}


def _viol(code, message):
    return {"code": code, "message": message}


def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _as_number(v):
    if _is_number(v):
        return float(v)
    if isinstance(v, str):
        try:
            return float(v.strip())
        except ValueError:
            return None
    return None


def _matches(truth, value):
    if isinstance(truth, bool):
        return isinstance(value, bool) and value == truth
    if _is_number(truth):
        v = _as_number(value)
        return v is not None and abs(v - truth) <= max(0.5, 0.01 * abs(truth))
    return value == truth


def _list_hint(field, cid, res):
    """列表欄位被退回時, 告訴 LLM 該改引用哪個單一數值 (附上實際數值)。"""
    alt = LIST_ALTERNATIVES.get(field)
    if alt in res:
        return (f"Cite {alt} instead: {{\"call_id\": {cid}, \"field\": \"{alt}\", "
                f"\"value\": {json.dumps(res[alt])}}}")
    singles = [k for k, x in res.items() if k != "call_id" and not isinstance(x, (list, dict))]
    return f"Single-value fields of call_id {cid}: {', '.join(singles)}"


def _cited_ids(evidence):
    """evidence 中合法的 call_id (整數或數字字串)。"""
    ids = []
    for item in evidence:
        n = _as_number(item.get("call_id")) if isinstance(item, dict) else None
        if n is not None and n.is_integer():
            ids.append(int(n))
    return ids


def _is_full_scan(res, tools):
    """這次 scan 結果是否符合「真人」的證據標準。"""
    if "band_bpm" not in res or "error" in res or not res.get("stable_pulse_found"):
        return False
    if res.get("region") != "combined" or res.get("method") not in FULL_SCAN_METHODS:
        return False
    if list(res["band_bpm"]) != FULL_BAND:
        return False
    sig = tools.ev["signals"].get(f"combined/{res['method']}") or []
    total = len(sig) / tools.ev["pulse_hz"]
    start, end = res["segment_s"]
    return total > 0 and (end - start) / total >= FULL_SCAN_COVERAGE


def validate_facts(answer, tools):
    if not isinstance(answer, dict):
        return [_viol("structure_error", "final answer must be a JSON object")]
    v = []
    if answer.get("verdict") not in VERDICTS:
        v.append(_viol("invalid_verdict", f"verdict must be one of: {', '.join(VERDICTS)}"))
    if not isinstance(answer.get("explanation"), str) or len(answer["explanation"]) < 20:
        v.append(_viol("explanation_too_short", "explanation must be a string of at least 20 characters"))
    conf = answer.get("confidence")
    if not _is_number(conf) or not 0 <= conf <= 1:
        v.append(_viol("invalid_confidence", "confidence must be a number between 0 and 1"))
    evidence = answer.get("evidence")
    if not isinstance(evidence, list) or not evidence:
        v.append(_viol("no_evidence", "evidence must be a non-empty list of "
                                      "{call_id, field, value} taken from tool results"))
        return v

    by_id = {h["call_id"]: h for h in tools.history}
    cited_bpms = []
    for i, item in enumerate(evidence):
        if not isinstance(item, dict):
            v.append(_viol("bad_evidence_item", f"evidence[{i}] must be an object with call_id, field, value"))
            continue
        cid, field, value = item.get("call_id"), item.get("field"), item.get("value")
        n = _as_number(cid)                  # 小模型常寫成 "1"; 列表等不可雜湊的型別不能拿來查表
        if n is None or not n.is_integer() or not isinstance(field, str):
            v.append(_viol("bad_evidence_item", f"evidence[{i}]: call_id must be an integer and "
                                                f"field a string, got {cid!r} and {field!r}"))
            continue
        cid = int(n)
        res = by_id.get(cid)
        if res is None:
            v.append(_viol("unknown_call_id", f"evidence[{i}]: there is no tool call with call_id {cid}"))
        elif "error" in res:
            v.append(_viol("cited_error_result",
                           f"evidence[{i}]: call_id {cid} returned an error, so it is not evidence"))
        elif field not in res or field == "call_id":
            v.append(_viol("unknown_field", f"evidence[{i}]: call_id {cid} has no field '{field}'"))
        elif isinstance(res[field], (list, dict)):
            v.append(_viol("list_field", f"evidence[{i}]: field '{field}' of call_id {cid} is a list; "
                                         "cite single values only. " + _list_hint(field, cid, res)))
        elif "value" not in item or (value is None and res[field] is not None):
            # llama3.1:8b 常只寫 call_id 與 field; 舊訊息 "is 64.5, not None" 讓它看不懂要補什麼
            v.append(_viol("missing_value",
                           f"evidence[{i}] has no \"value\": every evidence item needs call_id, field AND "
                           f"value, e.g. {{\"call_id\": {cid}, \"field\": \"{field}\", \"value\": "
                           f"{json.dumps(res[field])}}}"))
        elif not _matches(res[field], value):
            v.append(_viol("value_mismatch",
                           f"evidence[{i}]: call_id {cid} field '{field}' is {res[field]!r}, not {value!r}"))
        elif field.endswith("bpm") and field != "bpm_spread" and _is_number(res[field]):
            cited_bpms.append(res[field])

    citation_errors = any(x["code"] in CITATION_CODES for x in v)
    if answer.get("verdict") == "live" and not citation_errors:   # 引用先修好, 避免同一問題報兩次
        cited = [by_id[c] for c in _cited_ids(evidence) if c in by_id]
        if not any(_is_full_scan(r, tools) for r in cited):
            v.append(_viol("live_without_full_scan",
                           "a 'live' verdict must cite a scan of region 'combined' with method POS or CHROM "
                           f"that covers at least {FULL_SCAN_COVERAGE:.0%} of the video (start_s 0, end_s "
                           "omitted), uses the full 42-240 BPM band (low_bpm/high_bpm omitted) and found "
                           "stable_pulse_found=true; other scans are for investigation only"))
        bpm = _as_number(answer.get("bpm"))
        if not cited_bpms:
            v.append(_viol("live_without_bpm_citation",
                           "a 'live' verdict must cite at least one heart-rate value (a field ending in 'bpm')"))
        elif bpm is None or all(abs(bpm - b) > 1 for b in cited_bpms):
            v.append(_viol("bpm_mismatch", f"bpm must equal one of the heart rates you cited: {cited_bpms}"))
    return v


def validate_strict(answer, tools):
    v = validate_facts(answer, tools)
    if v:
        return v
    verdict = answer["verdict"]
    # 重現舊版規則: 頭部移動量是新加的指標, 不參與嚴格模式的判斷
    flags = [f for f in tools.video_info()["quality_flags"] if f != "high_head_motion"]
    scans = [h for h in tools.history if "band_bpm" in h and "error" not in h]
    if not scans:
        return [_viol("no_scan", "you must call scan at least once before the final answer")]
    support = [s for s in scans if s["stable_pulse_found"]
               and s["band_bpm"][1] - s["band_bpm"][0] >= MIN_BAND_BPM
               and s["n_windows"] >= MIN_WINDOWS]
    if verdict == "live":
        if not support:
            v.append(_viol("live_without_support",
                           "verdict 'live' needs a scan with stable_pulse_found=true, band width >= "
                           f"{MIN_BAND_BPM} BPM and >= {MIN_WINDOWS} windows; none of your scans qualifies"))
        elif all(abs(_as_number(answer.get("bpm")) - s["median_bpm"]) > 5 for s in support):
            v.append(_viol("bpm_mismatch", "for 'live', bpm must equal the median_bpm of a supporting scan: "
                                           + str([s["median_bpm"] for s in support])))
    elif verdict == "not_live":
        if flags:
            v.append(_viol("not_live_with_quality_flags",
                           f"verdict 'not_live' is not allowed when quality_flags={flags}: a missing pulse "
                           "in a degraded video does not prove the face is fake; use 'inconclusive' "
                           "unless a scan supports 'live'"))
        if support:
            v.append(_viol("not_live_contradicts_pulse",
                           "a scan found a stable pulse, so 'not_live' contradicts your own evidence"))
    else:
        if support:
            v.append(_viol("inconclusive_but_pulse_found",
                           "a qualifying scan found a stable pulse; the verdict should be 'live'"))
        elif not flags:
            v.append(_viol("inconclusive_but_quality_good",
                           "video quality is good (no quality_flags) and no stable pulse was found; "
                           "the verdict should be 'not_live', not 'inconclusive'"))
    return v


def format_violations_for_llm(viol):
    """把違規列表轉成給 LLM 修正用的回饋文字 (與 Lab 1 相同的 [code] message 格式)。"""
    lines = ["VALIDATOR REJECTED the final answer:"]
    lines += [f"- [{x['code']}] {x['message']}" for x in viol]
    lines.append("Fix it (you may call more tools) and answer again.")
    return "\n".join(lines)
