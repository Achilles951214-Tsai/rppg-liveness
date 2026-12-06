"""
把測試影片轉成瀏覽器能播的 WebM (VP9), 存到 demo/videos/。

  python convert_videos.py

只轉證據檔用到的前 40 秒, 寬度縮到 480 以內、每秒最多 15 幀: 網頁上的影片只給人看,
不需要原始畫質 (模擬照片攻擊的每一幀都有雜訊, 原尺寸壓縮後一支就要 15 MB 以上)。
已經轉過的影片會跳過。
"""
import glob
import os

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "videos")
MAX_SECONDS, MAX_WIDTH, MAX_FPS = 40.0, 480, 15.0


def sources():
    paths = glob.glob(os.path.join(ROOT, "dataset", "*.avi"))
    paths += glob.glob(os.path.join(ROOT, "web_videos", "*.webm"))
    paths += [os.path.join(ROOT, f) for f in ("test_live.avi", "test_fake.avi")]
    return sorted(p for p in paths if os.path.exists(p))


def convert(src, dst):
    cap = cv2.VideoCapture(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = min(1.0, MAX_WIDTH / w)
    size = (int(w * scale) // 2 * 2, int(h * scale) // 2 * 2)
    step = max(1, round(fps / MAX_FPS))                    # 30 fps -> 每 2 幀取 1 幀
    out = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"VP90"), fps / step, size)
    if not out.isOpened():
        raise RuntimeError("無法建立 WebM 寫入器")
    n = 0
    while n < MAX_SECONDS * fps:
        ok, frame = cap.read()
        if not ok:
            break
        if n % step == 0:
            out.write(cv2.resize(frame, size, interpolation=cv2.INTER_AREA))
        n += 1
    cap.release()
    out.release()
    return n / fps


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for src in sources():
        name = os.path.splitext(os.path.basename(src))[0]
        dst = os.path.join(OUT, name + ".webm")
        if os.path.exists(dst):
            print(f"{name:24s} 已存在, 跳過")
            continue
        secs = convert(src, dst)
        print(f"{name:24s} {secs:5.1f}s  {os.path.getsize(dst) / 1e6:5.1f} MB")
