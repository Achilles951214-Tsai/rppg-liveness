import pytest

from tools import Tools
from validators import validate_facts, validate_strict


@pytest.fixture
def tools_after_scan(synthetic_evidence):
    t = Tools(synthetic_evidence)
    r = t.call("scan", {"region": "combined", "method": "CHROM"})   # 整段、三區合併: 符合證據標準
    assert r["median_bpm"] == 72
    return t


@pytest.fixture
def tools_with_flags(synthetic_evidence):
    synthetic_evidence["bits_per_pixel"] = 0.01          # -> heavy_compression
    t = Tools(synthetic_evidence)
    t.call("scan", {"region": "combined"})               # 雜訊訊號, 沒有心跳
    return t


def answer(verdict="live", bpm=72, cite=(1, "median_bpm", 72), **kw):
    a = {"verdict": verdict, "bpm": bpm, "confidence": 0.8,
         "explanation": "Forehead POS shows a steady 72 BPM peak.",
         "evidence": [{"call_id": cite[0], "field": cite[1], "value": cite[2]}]}
    a.update(kw)
    return a


def test_correct_citation_passes(tools_after_scan):
    assert validate_facts(answer(), tools_after_scan) == []


def codes(v):
    return [x["code"] for x in v]


def test_wrong_value_rejected(tools_after_scan):
    v = validate_facts(answer(cite=(1, "median_bpm", 90)), tools_after_scan)
    assert codes(v) == ["value_mismatch"] and "call_id 1" in v[0]["message"]


def test_missing_value_gets_its_own_code(tools_after_scan):
    a = answer()
    del a["evidence"][0]["value"]
    v = validate_facts(a, tools_after_scan)
    assert codes(v) == ["missing_value"]
    assert '"value": 72' in v[0]["message"]          # 告訴 LLM 該補什麼


def test_list_field_suggests_single_value(synthetic_evidence):
    t = Tools(synthetic_evidence)
    t.call("video_info", None)
    v = validate_facts(answer("not_live", None, cite=(1, "quality_flags", [])), t)
    assert codes(v) == ["list_field"]
    assert '"field": "n_quality_flags", "value": 0' in v[0]["message"]
    a = answer("not_live", None, cite=(1, "n_quality_flags", 0))
    assert validate_facts(a, t) == []


def test_list_field_without_alternative_lists_single_fields(tools_after_scan):
    v = validate_facts(answer(cite=(1, "segment_s", [0, 30])), tools_after_scan)
    assert codes(v) == ["list_field"] and "median_bpm" in v[0]["message"]


def test_unknown_call_id_rejected(tools_after_scan):
    assert validate_facts(answer(cite=(7, "median_bpm", 72)), tools_after_scan)


def test_unknown_field_rejected(tools_after_scan):
    assert validate_facts(answer(cite=(1, "heart_rate", 72)), tools_after_scan)


def test_list_field_not_citable(tools_after_scan):
    bpw = tools_after_scan.history[0]["bpm_per_window"]
    assert validate_facts(answer(cite=(1, "bpm_per_window", bpw)), tools_after_scan)


def test_citing_errored_call_rejected(synthetic_evidence):      # Review Focus 1
    t = Tools(synthetic_evidence)
    t.call("scan", {"region": "nose"})
    v = validate_facts(answer(verdict="not_live", bpm=None, cite=(1, "error", "x")), t)
    assert codes(v) == ["cited_error_result"]


def test_numeric_string_accepted(tools_after_scan):              # Review Focus 5
    assert validate_facts(answer(cite=(1, "median_bpm", "72")), tools_after_scan) == []


def test_non_numeric_string_rejected(tools_after_scan):
    assert validate_facts(answer(cite=(1, "median_bpm", "seventy")), tools_after_scan)


def test_bool_must_match_exactly(tools_after_scan):
    ok = answer(verdict="inconclusive", bpm=None, cite=(1, "stable_pulse_found", True))
    bad = answer(verdict="inconclusive", bpm=None, cite=(1, "stable_pulse_found", False))
    one = answer(verdict="inconclusive", bpm=None, cite=(1, "stable_pulse_found", 1))
    assert validate_facts(ok, tools_after_scan) == []
    assert validate_facts(bad, tools_after_scan)
    assert validate_facts(one, tools_after_scan)          # 1 不等於 True


def test_live_bpm_must_match_cited_bpm(tools_after_scan):
    assert codes(validate_facts(answer(bpm=80), tools_after_scan)) == ["bpm_mismatch"]


def test_live_needs_a_cited_bpm_field(tools_after_scan):
    v = validate_facts(answer(cite=(1, "stable_pulse_found", True)), tools_after_scan)
    assert codes(v) == ["live_without_bpm_citation"]


def test_format_for_llm_lists_codes(tools_after_scan):
    from validators import format_violations_for_llm
    text = format_violations_for_llm(validate_facts(answer(bpm=80), tools_after_scan))
    assert text.startswith("VALIDATOR REJECTED") and "[bpm_mismatch]" in text


def test_structure_checks(tools_after_scan):
    assert validate_facts("live", tools_after_scan)
    assert validate_facts(answer(verdict="maybe"), tools_after_scan)
    assert validate_facts(answer(explanation="short"), tools_after_scan)
    assert validate_facts(answer(confidence=1.5), tools_after_scan)
    assert validate_facts(answer(evidence=[]), tools_after_scan)


def test_facts_mode_allows_not_live_with_flags(tools_with_flags):
    a = answer(verdict="not_live", bpm=None, cite=(1, "stable_pulse_found", False))
    assert validate_facts(a, tools_with_flags) == []


def test_strict_mode_rejects_not_live_with_flags(tools_with_flags):
    a = answer(verdict="not_live", bpm=None, cite=(1, "stable_pulse_found", False))
    assert codes(validate_strict(a, tools_with_flags)) == ["not_live_with_quality_flags"]


def test_strict_mode_rejects_not_live_when_pulse_found(tools_after_scan):
    a = answer(verdict="not_live", bpm=None, cite=(1, "stable_pulse_found", True))
    assert codes(validate_strict(a, tools_after_scan)) == ["not_live_contradicts_pulse"]


# ---- 證據標準: 「真人」必須引用整段影片、三區合併、POS 或 CHROM、頻帶 >= 60 BPM 且找到穩定心跳的掃描
def _live_from(synthetic_evidence, args):
    t = Tools(synthetic_evidence)
    r = t.call("scan", args)
    return t, answer(cite=(1, "median_bpm", r["median_bpm"]), bpm=r["median_bpm"])


def test_live_citing_single_region_scan_rejected(synthetic_evidence):
    t, a = _live_from(synthetic_evidence, {"region": "forehead"})       # 額頭有心跳, 但不是三區合併
    assert t.history[0]["stable_pulse_found"]
    assert "live_without_full_scan" in codes(validate_facts(a, t))


def test_live_citing_partial_segment_rejected(synthetic_evidence):
    t, a = _live_from(synthetic_evidence, {"region": "combined", "method": "CHROM",
                                            "start_s": 0, "end_s": 15})     # 只涵蓋 50%
    assert t.history[0]["stable_pulse_found"]
    assert "live_without_full_scan" in codes(validate_facts(a, t))


@pytest.mark.parametrize("band", [(62, 82), (55, 180), (42, 200)])
def test_live_citing_non_full_band_rejected(synthetic_evidence, band):
    # 實測: LLM 挑頻帶 (即使寬 60 BPM 以上) 能把雜訊的最高峰排除, 讓 7 支假臉「撿到」心跳
    t, a = _live_from(synthetic_evidence, {"region": "combined", "method": "CHROM",
                                            "low_bpm": band[0], "high_bpm": band[1]})
    assert t.history[0]["stable_pulse_found"]
    assert "live_without_full_scan" in codes(validate_facts(a, t))


def test_live_citing_full_combined_scan_accepted(synthetic_evidence):
    t, a = _live_from(synthetic_evidence, {"region": "combined", "method": "chrom", "end_s": 28})
    assert validate_facts(a, t) == []                                      # 28/30 秒 >= 90%


def test_not_live_needs_no_full_scan(synthetic_evidence):
    t = Tools(synthetic_evidence)
    t.call("scan", {"region": "forehead", "start_s": 0, "end_s": 15})
    a = answer(verdict="not_live", bpm=None, cite=(1, "n_windows", 6))
    assert validate_facts(a, t) == []


def test_strict_mode_accepts_supported_live(tools_after_scan):
    assert validate_strict(answer(), tools_after_scan) == []
