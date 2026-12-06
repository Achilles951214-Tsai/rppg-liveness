"""
產生兩支合成測試影片 (不含真實人臉, 需搭配 --roi 使用):
  test_live.avi : 膚色方塊, 帶有 72 BPM 的微弱顏色脈動
  test_fake.avi : 同樣的方塊, 只有雜訊與光線漂移, 沒有脈動
"""
import cv2
import numpy as np

FPS, SECS, W, H = 30, 20, 320, 240
ROI = (100, 60, 120, 120)  # x, y, w, h


def make(path, bpm, seed):
    rng = np.random.default_rng(seed)
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
    x, y, w, h = ROI
    for i in range(FPS * SECS):
        t = i / FPS
        frame = np.full((H, W, 3), 60.0)
        skin = np.array([120.0, 150.0, 200.0])                    # BGR
        skin *= 1 + 0.03 * np.sin(2 * np.pi * 0.1 * t)            # 光線緩慢漂移
        skin *= 1 + rng.normal(0, 0.002)                          # 逐幀亮度抖動
        skin += rng.normal(0, 0.15, 3)                            # 各色版獨立雜訊
        if bpm:                                                   # 脈動: G 最強
            skin += np.array([0.4, 1.5, 0.7]) * np.sin(2 * np.pi * bpm / 60 * t)
        frame[y:y + h, x:x + w] = skin
        frame += rng.normal(0, 2.0, frame.shape)                  # 感光元件雜訊
        out.write(np.clip(frame, 0, 255).astype(np.uint8))
    out.release()
    print("已產生", path)


if __name__ == "__main__":
    make("test_live.avi", 72, seed=1)
    make("test_fake.avi", 0, seed=2)
    print("ROI 參數: --roi %d,%d,%d,%d" % ROI)
