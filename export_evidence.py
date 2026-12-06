"""
本機端: 把影片轉成精簡的「證據檔」, 給伺服器上的 LLM agent 使用。
(伺服器沒有 NumPy / OpenCV, 所以影像處理在本機做, agent 只需要標準函式庫)

  python export_evidence.py            ->  agent/evidence.json, agent/labels.json

證據檔格式 (version 2): {"version": 2, "videos": {影片名: 證據}}; 每支影片的證據:
  - 影片資訊 : 長度 / fps / 解析度 / 位元率 / 人臉偵測率
  - signals  : {"<區域>/<演算法>": 脈搏訊號}; 區域 forehead / left_cheek / right_cheek /
               combined (三區合併, 即舊版做法), 演算法 POS / CHROM / GREEN;
               每條已做 0.7~4 Hz FFT 帶通, 重新取樣到 10 Hz, 正規化
  - lum_pct  : 每秒的臉部亮度波動 (%), 用來判斷光線干擾
  - motion_pct: 每秒頭部移動量 (人臉框中心移動距離 / 臉寬, %)
"""
import glob
import json
import os

import cv2
import numpy as np

import rppg_liveness as r

HERE = os.path.dirname(os.path.abspath(__file__))
PULSE_HZ = 10
DURATION = 40.0
ROI_SYNTH = (100, 60, 120, 120)          # make_test_video.py 的 ROI


def _pulse_10hz(rgb, fps, method):
    pulse = r.fft_bandpass(r.METHODS[method](rgb, fps), fps)
    t10 = np.arange(0, len(rgb) / fps, 1 / PULSE_HZ)
    p10 = np.interp(t10, np.arange(len(pulse)) / fps, pulse)
    p10 = p10 / (p10.std() + 1e-9)
    return [round(float(v), 1) for v in p10]


def evidence_v2(path, roi=None):
    cap = cv2.VideoCapture(path)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 30)
    cap.release()

    rgb_by_region, fps, rate, motion = r.extract_rgb_regions(path, manual_roi=roi, duration=DURATION)
    rgb = rgb_by_region["combined"]
    secs = len(rgb) / fps
    signals = {f"{region}/{method}": _pulse_10hz(reg_rgb, fps, method)
               for region, reg_rgb in rgb_by_region.items() for method in r.METHODS}

    lum = rgb.mean(axis=1)
    n = int(round(fps))
    lum_pct = [min(100.0, float(lum[i:i + n].std() / (lum[i:i + n].mean() + 1e-6) * 100))
               for i in range(0, len(lum) - n + 1, n)]      # 全黑畫面 -> 視為最大干擾

    kbps = os.path.getsize(path) * 8 / max(total, 1e-9) / 1000
    return {
        "duration_s": round(secs, 1), "fps": round(fps, 1), "width": w, "height": h,
        "bitrate_kbps": round(kbps),
        "bits_per_pixel": round(kbps * 1000 / (w * h * fps), 4),
        "face_detect_rate": round(rate, 2) if roi is None else None,
        "pulse_hz": PULSE_HZ,
        "signals": signals,
        "lum_pct": [round(v, 2) for v in lum_pct],
        "motion_pct": [round(v, 2) for v in motion],
    }


if __name__ == "__main__":
    out, labels = {}, {}
    # dataset/ 是自己錄的影片 (record_webcam.py, make_attacks.py); 檔名前綴 real_ / fake_ 即標註
    jobs = []
    for folder in ("dataset", "web_videos"):
        for ext in ("avi", "mp4", "mov", "webm"):
            jobs += [(p, None) for p in sorted(glob.glob(os.path.join(HERE, folder, "*." + ext)))]
    jobs += [(os.path.join(HERE, f), ROI_SYNTH) for f in ("test_live.avi", "test_fake.avi")]
    for path, roi in jobs:
        name = os.path.splitext(os.path.basename(path))[0]
        if not os.path.exists(path):
            continue
        try:
            out[name] = evidence_v2(path, roi)
        except RuntimeError as e:               # 例如偵測不到人臉: 跳過這支, 不影響其他影片
            print(f"{name:24s} 跳過 - {e}")
            continue
        labels[name] = "live" if "live" in name or name.startswith("real_") else "not_live"
        e = out[name]
        print(f"{name:24s} {e['duration_s']:5.1f}s bpp={e['bits_per_pixel']:.3f} "
              f"face={e['face_detect_rate']} lum_med={np.median(e['lum_pct']):.2f}% "
              f"motion_med={np.median(e['motion_pct'] or [0]):.2f}% signals={len(e['signals'])}")
    os.makedirs(os.path.join(HERE, "agent"), exist_ok=True)
    with open(os.path.join(HERE, "agent", "evidence.json"), "w") as f:
        json.dump({"version": 2, "videos": out}, f, separators=(",", ":"))
    with open(os.path.join(HERE, "agent", "labels.json"), "w") as f:
        json.dump(labels, f, indent=1)
    print("已輸出 agent/evidence.json", os.path.getsize(os.path.join(HERE, "agent", "evidence.json")), "bytes")
