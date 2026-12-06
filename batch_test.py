"""
對資料夾內所有影片執行 rPPG 真人偵測並列出總表。
檔名以 real_ 開頭視為真人, fake_ 開頭視為非真人, 用來計算正確率。

  python batch_test.py web_videos --duration 40
"""
import argparse
import glob
import os

import rppg_liveness as r

ap = argparse.ArgumentParser()
ap.add_argument("folder")
ap.add_argument("--duration", type=float, default=40.0, help="每支影片分析前幾秒")
ap.add_argument("--snr-thr", type=float, default=2.5)
ap.add_argument("--plots", action="store_true", help="每支影片輸出一張圖")
a = ap.parse_args()

rows = []
for path in sorted(glob.glob(os.path.join(a.folder, "*"))):
    name = os.path.basename(path)
    if not name.lower().endswith((".webm", ".mp4", ".avi", ".mov", ".mkv", ".ogg", ".ogv")):
        continue
    truth = True if name.startswith("real_") else False if name.startswith("fake_") else None
    try:
        rgb, fps, rate = r.extract_rgb(path, duration=a.duration)
        res = r.analyze(rgb, fps, snr_thr=a.snr_thr)
        if a.plots:
            r.save_plot(rgb, fps, res, os.path.splitext(path)[0] + ".png")
        rows.append((name, truth, res["is_live"], len(rgb) / fps, fps, rate,
                     res["bpm"], res["snr_db"], res["good_ratio"]))
    except Exception as e:  # 單支影片失敗不影響其他影片
        rows.append((name, truth, None, 0, 0, 0, 0, 0, 0))
        print(f"{name}: 失敗 - {e}")

print(f"\n{'file':28s} {'truth':5s} {'pred':5s} {'sec':>5s} {'fps':>5s} {'face':>5s} "
      f"{'BPM':>5s} {'SNR':>6s} {'stable':>6s}")
ok = n = 0
for name, truth, pred, secs, fps, rate, bpm, snr, ratio in rows:
    lab = {True: "live", False: "fake", None: "?"}
    print(f"{name:28s} {lab[truth]:5s} {lab[pred]:5s} {secs:5.0f} {fps:5.1f} {rate:5.0%} "
          f"{bpm:5.0f} {snr:6.1f} {ratio:6.0%}")
    if truth is not None and pred is not None:
        n += 1
        ok += truth == pred
if n:
    print(f"\n正確 {ok}/{n}")
