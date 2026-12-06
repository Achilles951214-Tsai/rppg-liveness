"""
LLM 可呼叫的調查工具 (只用標準函式庫, 可在課程伺服器執行)。

證據來自本機 export_evidence.py 的 v2 證據檔: 每支影片有多條脈搏訊號
("<區域>/<演算法>"), 工具讓 LLM 自己選擇要檢查哪條、哪個頻帶、哪個時間片段。
"""
import math
import statistics

# 與 rppg_liveness.py 相同。SNR 門檻 2.5 dB (主峰 + 二次諧波的能量約為其餘頻帶的 1.8 倍)。
# 4 dB 會擋掉訊雜比只有 3.2-3.9 dB 的自錄真人; 假臉靠「挑掃描」通過的問題改由
# validators 的證據標準處理 (真人必須引用整段影片的三區合併掃描)。
SNR_THR, BPM_TOL, STABLE_RATIO = 2.5, 8.0, 0.6
LUM_THR, BPP_THR, FACE_THR, MIN_SECS, MOTION_THR = 1.0, 0.05, 0.9, 15.0, 2.0
REGIONS = ("forehead", "left_cheek", "right_cheek", "combined")
METHODS = ("POS", "CHROM", "GREEN")
AGREE_BPM = 8.0                                      # 區域間心率差距在此之內視為一致
MIN_WINDOWS = 5     # 視窗太少時「穩定比例」沒有意義 (1 個視窗必為 1.0), 不算找到心跳
MIN_WIN_S = 10.0    # 5 秒視窗解析度只有約 12 BPM, 訊雜比也偏高, 實測中讓雜訊被算成心跳


# ---------------------------------------------------------------- 訊號運算
def spectrum(x, hz, low_bpm, high_bpm):
    """Hann 窗 + DFT, 回傳 [(bpm, power)], 每 1 BPM 一點。"""
    n = len(x)
    m = sum(x) / n
    xs = [(v - m) * (0.5 - 0.5 * math.cos(2 * math.pi * i / (n - 1))) for i, v in enumerate(x)]
    out = []
    for bpm in range(int(low_bpm), int(high_bpm) + 1):
        w = 2 * math.pi * bpm / 60 / hz
        re_ = sum(v * math.cos(w * i) for i, v in enumerate(xs))
        im = sum(v * math.sin(w * i) for i, v in enumerate(xs))
        out.append((bpm, re_ * re_ + im * im))
    return out


def peak_snr(spec, secs):
    """主峰心率與 SNR(dB): (主峰 + 二次諧波附近的能量) / (頻帶內其餘能量)。"""
    f0 = max(spec, key=lambda s: s[1])[0]
    half = max(0.1, 2.0 / secs) * 60
    sig = sum(p for b, p in spec if abs(b - f0) <= half or abs(b - 2 * f0) <= half)
    noise = sum(p for _, p in spec) - sig
    return f0, 10 * math.log10(sig / (noise + 1e-12))


class ToolError(Exception):
    pass


def _pick(value, options, what):
    """不分大小寫對應到合法名稱; 找不到時列出合法選項。"""
    for opt in options:
        if str(value).lower() == opt.lower():
            return opt
    raise ToolError(f"unknown {what} '{value}'; valid: {', '.join(options)}")


class Tools:
    """每次呼叫 (含錯誤) 都有遞增的 call_id 並存進 history; validator 只承認 history 裡的數字。"""

    def __init__(self, ev):
        self.ev = ev
        self.history = []

    # ---------------- 內部
    def _signal(self, region, method):
        region = _pick(region, REGIONS, "region")
        method = _pick(method, METHODS, "method")
        sig = self.ev["signals"].get(f"{region}/{method}")
        if sig is None:
            raise ToolError(f"signal {region}/{method} is not available for this video "
                            f"(face region was outside the frame); available: "
                            f"{', '.join(sorted(self.ev['signals']))}")
        return region, method, sig

    def _scan(self, sig, low_bpm, high_bpm, start_s, end_s, win_s):
        hz = self.ev["pulse_hz"]
        low_bpm, high_bpm = max(42, int(low_bpm)), min(240, int(high_bpm))
        if high_bpm - low_bpm < 10:
            raise ToolError("band must be at least 10 BPM wide within 42-240")
        total = len(sig) / hz
        start_s = max(0.0, float(start_s))
        end_s = total if end_s is None else min(float(end_s), total)
        if float(win_s) < MIN_WIN_S:
            raise ToolError(f"win_s must be at least {MIN_WIN_S:g} s: shorter windows cannot "
                            "resolve the heart rate and overstate the SNR")
        if end_s - start_s < MIN_WIN_S:
            raise ToolError(f"segment must be at least {MIN_WIN_S:g} s long; video is {total:.1f} s")
        seg = sig[int(start_s * hz):int(end_s * hz)]
        win = int(min(float(win_s), len(seg) / hz) * hz)
        bpms, snrs = [], []
        for s in range(0, len(seg) - win + 1, hz):
            b, snr = peak_snr(spectrum(seg[s:s + win], hz, low_bpm, high_bpm), win / hz)
            bpms.append(b)
            snrs.append(snr)
        med = statistics.median(bpms)
        good = [s >= SNR_THR and abs(b - med) <= BPM_TOL for b, s in zip(bpms, snrs)]
        res = {"band_bpm": [low_bpm, high_bpm], "segment_s": [start_s, round(end_s, 1)],
               "n_windows": len(bpms), "median_bpm": med,
               "median_snr_db": round(statistics.median(snrs), 1),
               "stable_window_ratio": round(sum(good) / len(good), 2),
               "bpm_per_window": bpms,
               "peak_at_band_edge": med <= low_bpm + 3 or med >= high_bpm - 3,
               "too_few_windows": len(bpms) < MIN_WINDOWS}
        res["stable_pulse_found"] = (res["stable_window_ratio"] >= STABLE_RATIO
                                     and not res["peak_at_band_edge"]
                                     and not res["too_few_windows"])
        if res["too_few_windows"]:
            res["note"] = (f"only {len(bpms)} window(s): stability cannot be judged; use a segment "
                           f"at least win_s + {MIN_WINDOWS - 1} s long")
        return res

    # ---------------- 工具
    def video_info(self):
        e = self.ev
        lum = statistics.median(e["lum_pct"])
        motion = statistics.median(e["motion_pct"]) if e["motion_pct"] else 0.0
        flags = []
        if lum > LUM_THR:
            flags.append("high_brightness_fluctuation")
        if motion > MOTION_THR:
            flags.append("high_head_motion")
        if e["bits_per_pixel"] < BPP_THR:
            flags.append("heavy_compression")
        if e["face_detect_rate"] is not None and e["face_detect_rate"] < FACE_THR:
            flags.append("unstable_face_tracking")
        if e["duration_s"] < MIN_SECS:
            flags.append("too_short")
        return {"duration_s": e["duration_s"], "fps": e["fps"],
                "resolution": f'{e["width"]}x{e["height"]}',
                "bits_per_pixel": e["bits_per_pixel"],
                "face_detect_rate": e["face_detect_rate"],
                "median_brightness_fluctuation_pct": round(lum, 2),
                "median_head_motion_pct": round(motion, 2),
                "available_signals": sorted(e["signals"]),
                "quality_flags": flags,
                "n_quality_flags": len(flags)}   # 可引用的單一數值; 列表 quality_flags 不能引用

    def scan(self, region="combined", method="POS", low_bpm=42, high_bpm=240,
             start_s=0, end_s=None, win_s=10):
        region, method, sig = self._signal(region, method)
        res = self._scan(sig, low_bpm, high_bpm, start_s, end_s, win_s)
        return {"region": region, "method": method, **res}

    def compare_regions(self, method="POS", start_s=0, end_s=None):
        method = _pick(method, METHODS, "method")
        res = {"method": method}
        bpms = []
        for region in REGIONS:
            sig = self.ev["signals"].get(f"{region}/{method}")
            if sig is None:
                continue
            s = self._scan(sig, 42, 240, start_s, end_s, 10)
            res[f"{region}_bpm"] = s["median_bpm"]
            res[f"{region}_snr_db"] = s["median_snr_db"]
            res[f"{region}_stable"] = s["stable_pulse_found"]
            res["segment_s"] = s["segment_s"]
            bpms.append(s["median_bpm"])
        if not bpms:
            raise ToolError(f"no signals available for method {method}")
        res["bpm_spread"] = max(bpms) - min(bpms)
        res["regions_agree"] = len(bpms) > 1 and res["bpm_spread"] <= AGREE_BPM
        return res

    def disturbance_timeline(self):
        return {"brightness_fluctuation_pct_per_second": self.ev["lum_pct"],
                "head_motion_pct_per_second": self.ev["motion_pct"],
                "note": f"brightness above {LUM_THR}% or head motion above {MOTION_THR}% "
                        "means that second is dominated by lighting change or movement"}

    def call(self, name, args):
        call_id = len(self.history) + 1
        tools = {"video_info": self.video_info, "scan": self.scan,
                 "compare_regions": self.compare_regions,
                 "disturbance_timeline": self.disturbance_timeline}
        try:
            fn = tools[_pick(name, tuple(tools), "tool")]
            result = fn(**(args or {}))
        except ToolError as e:
            result = {"error": str(e)}
        except (TypeError, ValueError, OverflowError) as e:
            result = {"error": f"bad arguments: {e}"}
        result = {"call_id": call_id, **result}
        self.history.append(result)
        return result
