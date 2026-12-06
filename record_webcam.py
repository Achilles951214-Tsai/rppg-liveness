"""
用 webcam 錄製 rPPG 測試影片 (高品質 MJPG, 避免壓縮把心跳訊號抹掉)。

  python record_webcam.py alice              -> dataset/real_alice_01.avi (25 秒)
  python record_webcam.py alice --seconds 30
  python record_webcam.py alice --label fake_screen   # 例如把手機上的影片對著鏡頭播放

拍攝要點: 光線穩定 (不要背光、不要螢幕閃爍當主光源)、臉正對鏡頭佔畫面 1/3 以上、
          錄影期間不要說話也不要動。
"""
import argparse
import glob
import os
import time

import cv2

import rppg_liveness as r

HERE = os.path.dirname(os.path.abspath(__file__))


def writer(path, fps, size):
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    w.set(cv2.VIDEOWRITER_PROP_QUALITY, 95)
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", help="受測者代號 (英數字)")
    ap.add_argument("--label", default="real", help="檔名前綴: real 或 fake_xxx")
    ap.add_argument("--seconds", type=float, default=25.0)
    ap.add_argument("--camera", default="0", help="webcam 編號 (或影片路徑, 測試用)")
    ap.add_argument("--out", default=os.path.join(HERE, "dataset"))
    ap.add_argument("--no-preview", action="store_true")
    ap.add_argument("--warmup", type=float, default=3.0, help="開始錄影前的倒數秒數")
    a = ap.parse_args()

    src = int(a.camera) if a.camera.isdigit() else a.camera
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"無法開啟攝影機: {a.camera}")
    if isinstance(src, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)

    os.makedirs(a.out, exist_ok=True)
    n = len(glob.glob(os.path.join(a.out, f"{a.label}_{a.name}_*.avi"))) + 1
    path = os.path.join(a.out, f"{a.label}_{a.name}_{n:02d}.avi")
    tmp = path + ".tmp.avi"

    tracker = r.FaceTracker()
    out, stamps, t_start = None, [], None
    warmup = a.warmup                              # 倒數: 讓自動曝光穩定並量測實際 fps
    t0 = time.time()
    warm_frames = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        now = time.time()
        if now - t0 < warmup:
            warm_frames += 1
            msg = f"start in {warmup - (now - t0):.0f}s - hold still"
        else:
            if out is None:
                fps_guess = min(60.0, max(5.0, warm_frames / max(warmup, 0.1)))
                out = writer(tmp, fps_guess, (frame.shape[1], frame.shape[0]))
                t_start = now
            out.write(frame)
            stamps.append(now)
            msg = f"REC {now - t_start:4.1f}/{a.seconds:.0f}s"
            if now - t_start >= a.seconds:
                break
        if not a.no_preview:
            vis = frame.copy()
            box = tracker.update(frame)
            for x0, y0, x1, y1 in (r.face_rois(box) if box is not None else []):
                cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 255, 0), 2)
            cv2.putText(vis, msg + "  (q = cancel)", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow("record", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                stamps = []
                break
    cap.release()
    cv2.destroyAllWindows()
    if out is not None:
        out.release()
    if len(stamps) < 30:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise SystemExit("已取消或錄到的畫面太少, 沒有存檔")

    # 以實際時間戳記算出真正的 fps 再寫入檔頭: fps 不對, 算出來的心率就會整個偏掉
    fps = (len(stamps) - 1) / (stamps[-1] - stamps[0])
    src_v = cv2.VideoCapture(tmp)
    size = (int(src_v.get(cv2.CAP_PROP_FRAME_WIDTH)), int(src_v.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    final = writer(path, fps, size)
    while True:
        ok, frame = src_v.read()
        if not ok:
            break
        final.write(frame)
    src_v.release()
    final.release()
    os.remove(tmp)

    gaps = [b - a_ for a_, b in zip(stamps, stamps[1:])]
    print(f"已存檔 {path}")
    print(f"{len(stamps)} 幀, {stamps[-1] - stamps[0]:.1f} 秒, 實際 {fps:.1f} fps, "
          f"{size[0]}x{size[1]}, 最長幀間隔 {max(gaps) * 1000:.0f} ms")
    if fps < 15:
        print("警告: fps 低於 15, 請改善光線 (太暗時攝影機會降低 fps) 後重錄")
    if max(gaps) > 3 / fps:
        print("警告: 錄影中有明顯掉幀, 建議關掉其他程式後重錄")


if __name__ == "__main__":
    main()
