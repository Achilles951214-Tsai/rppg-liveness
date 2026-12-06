"""
由真人影片產生「模擬照片攻擊」: 取一張靜止畫面, 加上手持晃動、亮度抖動與感光雜訊。
畫面裡的臉沒有任何脈動, 用來當作畫質良好的假臉對照組。

  python make_attacks.py                 # dataset/real_*.avi -> dataset/fake_photo_*.avi
  python make_attacks.py 某影片.mp4 --out 某資料夾

注意: 這是模擬出來的攻擊, 不是真的拿照片對著鏡頭拍; 報告中要註明。
"""
import argparse
import glob
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def photo_attack(src, dst, seconds=25.0, seed=0):
    cap = cv2.VideoCapture(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_MSEC, 2000)           # 跳過開頭的淡入 / 自動曝光
    ok, still = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"讀不到畫面: {src}")
    h, w = still.shape[:2]
    rng = np.random.default_rng(seed)
    out = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    out.set(cv2.VIDEOWRITER_PROP_QUALITY, 95)
    base = still.astype(np.float32)
    pos = np.zeros(2)
    for _ in range(int(seconds * fps)):
        pos = 0.97 * pos + rng.normal(0, 0.15, 2)              # 手持的緩慢晃動 (約 +-1 像素)
        m = np.float32([[1, 0, pos[0]], [0, 1, pos[1]]])
        f = cv2.warpAffine(base, m, (w, h), borderMode=cv2.BORDER_REPLICATE)
        f *= 1 + rng.normal(0, 0.002)                          # 自動曝光的亮度抖動
        f += rng.normal(0, 1.5, f.shape).astype(np.float32)    # 感光元件雜訊
        out.write(np.clip(f, 0, 255).astype(np.uint8))
    out.release()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("sources", nargs="*", help="來源影片 (預設 dataset/real_*)")
    ap.add_argument("--out", default=os.path.join(HERE, "dataset"))
    a = ap.parse_args()
    srcs = a.sources or sorted(glob.glob(os.path.join(HERE, "dataset", "real_*.avi")))
    if not srcs:
        raise SystemExit("找不到來源影片; 先用 record_webcam.py 錄製真人影片")
    os.makedirs(a.out, exist_ok=True)
    for i, src in enumerate(srcs):
        name = os.path.splitext(os.path.basename(src))[0]
        name = name[5:] if name.startswith("real_") else name
        dst = os.path.join(a.out, f"fake_photo_{name}.avi")
        photo_attack(src, dst, seed=i)
        print("已產生", dst)
