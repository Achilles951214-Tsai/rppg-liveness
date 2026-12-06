import pytest

from tools import Tools


def test_default_scan_is_combined_pos(synthetic_evidence):
    r = Tools(synthetic_evidence).call("scan", None)
    assert (r["region"], r["method"], r["call_id"]) == ("combined", "POS", 1)


def test_forehead_pos_finds_pulse(synthetic_evidence):
    r = Tools(synthetic_evidence).call("scan", {"region": "Forehead", "method": "pos"})
    assert r["stable_pulse_found"]
    assert abs(r["median_bpm"] - 72) <= 2


def test_noise_signal_has_no_stable_pulse(synthetic_evidence):
    r = Tools(synthetic_evidence).call("scan", {"region": "right_cheek", "method": "CHROM"})
    assert not r["stable_pulse_found"]


def test_compare_regions_flat_fields(synthetic_evidence):
    r = Tools(synthetic_evidence).call("compare_regions", {})
    assert {"forehead_bpm", "forehead_snr_db", "forehead_stable",
            "bpm_spread", "regions_agree"} <= set(r)
    assert abs(r["forehead_bpm"] - 72) <= 2 and r["forehead_stable"]
    assert not any(isinstance(v, list) for k, v in r.items() if k != "segment_s")


def test_call_ids_increment_and_history(synthetic_evidence):
    t = Tools(synthetic_evidence)
    ids = [t.call("video_info", None)["call_id"], t.call("disturbance_timeline", None)["call_id"]]
    assert ids == [1, 2] and [h["call_id"] for h in t.history] == [1, 2]


def test_video_info_fields(synthetic_evidence):
    r = Tools(synthetic_evidence).call("video_info", None)
    assert r["median_head_motion_pct"] == 0.5
    assert len(r["available_signals"]) == 12 and "forehead/POS" in r["available_signals"]
    assert r["quality_flags"] == [] and r["n_quality_flags"] == 0


def test_high_head_motion_flag(synthetic_evidence):
    synthetic_evidence["motion_pct"] = [3.0] * 30
    assert "high_head_motion" in Tools(synthetic_evidence).call("video_info", None)["quality_flags"]


def test_disturbance_timeline(synthetic_evidence):
    r = Tools(synthetic_evidence).call("disturbance_timeline", None)
    assert r["head_motion_pct_per_second"] == [0.5] * 30
    assert r["brightness_fluctuation_pct_per_second"] == [0.3] * 30


@pytest.mark.parametrize("name,args", [
    ("scan", {"region": "nose"}), ("scan", {"method": "ICA"}),
    ("scan", {"start_s": 20, "end_s": 10}), ("scan", {"start_s": 0, "end_s": 3}),
    ("scan", {"low_bpm": 100, "high_bpm": 105}), ("scan", {"bogus": 1}),
    ("compare_regions", {"method": "ICA"}), ("teleport", None)])
def test_bad_calls_return_error_and_consume_id(synthetic_evidence, name, args):
    t = Tools(synthetic_evidence)
    r = t.call(name, args)
    assert "error" in r and r["call_id"] == 1 and len(t.history) == 1


def test_error_lists_valid_options(synthetic_evidence):
    r = Tools(synthetic_evidence).call("scan", {"region": "nose"})
    assert "forehead" in r["error"] and "combined" in r["error"]


def test_missing_signal_errors(synthetic_evidence):          # Review Focus 3
    del synthetic_evidence["signals"]["left_cheek/POS"]
    r = Tools(synthetic_evidence).call("scan", {"region": "left_cheek"})
    assert "error" in r


def test_compare_regions_skips_missing_region(synthetic_evidence):
    del synthetic_evidence["signals"]["left_cheek/POS"]
    r = Tools(synthetic_evidence).call("compare_regions", {})
    assert "error" not in r and "left_cheek_bpm" not in r and "forehead_bpm" in r


def _sine_evidence(amp):
    import math, random
    rng = random.Random(0)
    sig = [round(amp * math.sin(2 * math.pi * 1.2 * i / 10) + rng.gauss(0, 0.3), 1) for i in range(300)]
    return {"pulse_hz": 10, "signals": {"forehead/POS": sig}}


def test_peak_just_above_2_5db_is_a_stable_pulse():
    # 4 dB 太嚴: 組員新錄的真人影片訊雜比只有 3.2-3.9 dB, 會被擋掉
    r = Tools(_sine_evidence(0.35)).call("scan", {"region": "forehead"})
    assert 2.5 < r["median_snr_db"] < 3 and r["stable_pulse_found"] is True


def test_peak_below_2_5db_is_not_a_stable_pulse():
    r = Tools(_sine_evidence(0.33)).call("scan", {"region": "forehead"})
    assert r["median_snr_db"] < 2.5 and r["stable_pulse_found"] is False


def test_clear_peak_is_still_a_stable_pulse():
    r = Tools(_sine_evidence(0.8)).call("scan", {"region": "forehead"})
    assert r["median_snr_db"] > 6 and r["stable_pulse_found"] is True


def test_standalone_detector_uses_same_snr_threshold():
    import inspect
    import rppg_liveness
    import tools
    assert inspect.signature(rppg_liveness.analyze).parameters["snr_thr"].default == tools.SNR_THR == 2.5


@pytest.mark.parametrize("win_s", [5, 9.9])
def test_window_shorter_than_10s_is_an_error(synthetic_evidence, win_s):
    # 實測中 5 秒視窗讓雜訊被算成穩定心跳 (造成一次假臉判真), 解析度也只有約 12 BPM
    r = Tools(synthetic_evidence).call("scan", {"region": "forehead", "win_s": win_s})
    assert "error" in r and "10" in r["error"]


def test_segment_shorter_than_10s_is_an_error(synthetic_evidence):
    r = Tools(synthetic_evidence).call("scan", {"start_s": 0, "end_s": 8})
    assert "error" in r and "10" in r["error"]


@pytest.mark.parametrize("end_s,win_s", [(10, 10), (12, 10), (13, 10)])
def test_too_few_windows_is_never_a_stable_pulse(synthetic_evidence, end_s, win_s):
    # 實測中 qwen3-14b 只掃 5 秒片段 (1 個視窗) -> 穩定比例必然 1.0, 不能算找到心跳
    r = Tools(synthetic_evidence).call("scan", {"region": "forehead", "start_s": 0,
                                                "end_s": end_s, "win_s": win_s})
    assert r["n_windows"] < 5
    assert r["too_few_windows"] is True and r["stable_pulse_found"] is False


def test_enough_windows_still_finds_pulse(synthetic_evidence):
    r = Tools(synthetic_evidence).call("scan", {"region": "forehead", "start_s": 0,
                                                "end_s": 14, "win_s": 10})
    assert r["n_windows"] == 5
    assert r["too_few_windows"] is False and r["stable_pulse_found"] is True


def test_compare_regions_short_segment_not_stable(synthetic_evidence):
    r = Tools(synthetic_evidence).call("compare_regions", {"start_s": 0, "end_s": 12})  # 3 個視窗
    assert r["forehead_stable"] is False


def test_end_beyond_video_is_clipped(synthetic_evidence):    # Review Focus 4
    r = Tools(synthetic_evidence).call("scan", {"end_s": 999})
    assert r["segment_s"][1] == 30.0
