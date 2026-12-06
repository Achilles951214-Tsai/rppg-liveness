"""
rPPG 真人偵測 (remote photoplethysmography liveness detection)

流程:
  1. 逐幀偵測人臉, 取額頭 + 兩頰的皮膚區域, 計算平均 R/G/B
  2. 用 POS 演算法把 RGB 三條時間序列合成一條脈搏訊號 (抵銷亮度/動作雜訊)
  3. 傅立葉轉換, 把心跳範圍 (預設 0.7~4.0 Hz = 42~240 BPM) 以外的頻率歸零
  4. 以滑動視窗檢查頻譜: 心跳頻帶內是否有明顯且穩定的單一峰值
     -> 有: 判定為真人; 沒有: 判定為非真人 (照片 / 面具 / 合成影像)

用法:
  python rppg_liveness.py 影片.mp4
  python rppg_liveness.py 0 --duration 20          # 用 webcam 錄 20 秒
  python rppg_liveness.py 影片.mp4 --roi 200,100,240,240   # 手動指定 ROI (x,y,w,h)
"""
import argparse
import sys
import time

import cv2
import numpy as np

HR_LOW_HZ = 0.7   # 42 BPM
HR_HIGH_HZ = 4.0  # 240 BPM


# --------------------------------------------------------------------------
# 1. 影像 -> RGB 時間序列
# --------------------------------------------------------------------------
class FaceTracker:
    """Haar cascade 人臉偵測 + 指數平滑, 避免框抖動造成假訊號。"""

    def __init__(self, detect_every=5, smooth=0.8):
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.cascade = cv2.CascadeClassifier(path)
        if self.cascade.empty():
            raise RuntimeError("無法載入 Haar cascade: " + path)
        self.detect_every = detect_every
        self.smooth = smooth
        self.box = None
        self.n = 0
        self.hits = 0
        self.tries = 0

    def update(self, frame):
        if self.n % self.detect_every == 0 or self.box is None:
            self.tries += 1
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            min_side = max(60, min(gray.shape) // 6)
            faces = self.cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_side, min_side))
            if len(faces):
                self.hits += 1
                new = np.array(max(faces, key=lambda f: f[2] * f[3]), dtype=float)
                if self.box is None:
                    self.box = new
                else:
                    self.box = self.smooth * self.box + (1 - self.smooth) * new
        self.n += 1
        return self.box


def face_rois(box):
    """由人臉框切出額頭與兩頰 (避開會眨眼/說話的眼睛與嘴巴)。"""
    x, y, w, h = box
    rel = [(0.25, 0.08, 0.75, 0.25),   # 額頭
           (0.15, 0.50, 0.40, 0.72),   # 左頰
           (0.60, 0.50, 0.85, 0.72)]   # 右頰
    return [(int(x + a * w), int(y + b * h), int(x + c * w), int(y + d * h))
            for a, b, c, d in rel]


def mean_rgb(frame, rects):
    """回傳所有矩形內像素的平均 [R, G, B]。"""
    H, W = frame.shape[:2]
    total = np.zeros(3)
    count = 0
    for x0, y0, x1, y1 in rects:
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        if x1 <= x0 or y1 <= y0:
            continue
        patch = frame[y0:y1, x0:x1].reshape(-1, 3)
        total += patch.sum(axis=0)
        count += len(patch)
    if count == 0:
        return None
    return (total / count)[::-1]  # BGR -> RGB


FACE_REGIONS = ("forehead", "left_cheek", "right_cheek")   # 順序與 face_rois 相同


def _rect_sum(frame, rect):
    """矩形內像素的 (BGR 總和, 像素數); 矩形完全在畫面外時像素數為 0。"""
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = rect
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 <= x0 or y1 <= y0:
        return np.zeros(3), 0
    patch = frame[y0:y1, x0:x1].reshape(-1, 3)
    return patch.sum(axis=0).astype(float), len(patch)


def _motion_per_second(centers, t_start, n_secs):
    """每秒人臉框中心移動的路徑長, 以臉寬的百分比表示。"""
    out = []
    for k in range(n_secs):
        pts = [(cx, cy, w) for t, cx, cy, w in centers if t_start + k <= t < t_start + k + 1]
        path = sum(np.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))
        width = np.median([p[2] for p in pts]) if pts else 0
        out.append(float(path / width * 100) if width > 0 else 0.0)
    return out


def extract_rgb_regions(source, manual_roi=None, duration=None, show=False):
    """讀影片或 webcam, 回傳 (各區域 rgb, fps, 人臉偵測率, 每秒頭部移動量%)。

    有人臉時區域為 forehead / left_cheek / right_cheek / combined (三區像素合併,
    即舊版做法); 手動 ROI 時只有 combined, 頭部移動量全為 0。
    某區域在某些幀落在畫面外時以內插補值; 整段都在畫面外的區域不回傳。
    """
    is_cam = isinstance(source, int)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"無法開啟影像來源: {source}")

    tracker = None if manual_roi else FaceTracker()
    names = ("combined",) if manual_roi else FACE_REGIONS + ("combined",)
    rows, ts, centers = [], [], []
    file_fps = cap.get(cv2.CAP_PROP_FPS) or 0
    t0 = time.time()
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = (time.time() - t0) if is_cam else (idx / file_fps if file_fps > 0 else idx / 30.0)
        idx += 1
        if duration and t > duration:
            break

        if manual_roi:
            x, y, w, h = manual_roi
            rects = [(x, y, x + w, y + h)]
        else:
            box = tracker.update(frame)
            rects = face_rois(box) if box is not None else None
            if box is not None:
                bx, by, bw, bh = box
                centers.append((t, bx + bw / 2, by + bh / 2, bw))

        if rects:
            sums = [_rect_sum(frame, rc) for rc in rects]
            total = sum(s for s, _ in sums)
            count = sum(c for _, c in sums)
            if count > 0:
                row = {"combined": (total / count)[::-1]}          # BGR -> RGB
                if not manual_roi:
                    for name, (s, c) in zip(FACE_REGIONS, sums):
                        row[name] = (s / c)[::-1] if c else np.full(3, np.nan)
                rows.append(row)
                ts.append(t)

        if show or is_cam:
            vis = frame.copy()
            for x0, y0, x1, y1 in rects or []:
                cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 255, 0), 2)
            cv2.putText(vis, f"{t:5.1f}s  (q = stop)", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow("rPPG", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release()
    cv2.destroyAllWindows()

    if len(rows) < 2:
        raise RuntimeError("影片中偵測不到人臉 (可改用 --roi x,y,w,h 手動指定區域)")

    ts = np.array(ts)
    # 重新取樣成等間隔 (webcam 的幀間隔不固定, FFT 需要等間隔取樣)
    fps = (len(ts) - 1) / (ts[-1] - ts[0])
    uniform = np.arange(len(ts)) / fps + ts[0]
    rgb_by_region = {}
    for name in names:
        arr = np.array([row[name] for row in rows])
        ok = ~np.isnan(arr[:, 0])
        if ok.sum() < 2:
            continue
        rgb_by_region[name] = np.stack(
            [np.interp(uniform, ts[ok], arr[ok, c]) for c in range(3)], axis=1)

    n_secs = int(len(ts) / fps)
    motion = [0.0] * n_secs if manual_roi else _motion_per_second(centers, ts[0], n_secs)
    rate = 1.0 if tracker is None else tracker.hits / max(1, tracker.tries)
    return rgb_by_region, fps, rate, motion


def extract_rgb(source, manual_roi=None, duration=None, show=False):
    """讀影片或 webcam, 回傳 (rgb[N,3], fps, 人臉偵測率); rgb 為三區合併 (舊版做法)。"""
    rgb_by_region, fps, rate, _ = extract_rgb_regions(source, manual_roi, duration, show)
    return rgb_by_region["combined"], fps, rate


# --------------------------------------------------------------------------
# 2. RGB -> 脈搏訊號 (POS, Wang et al. 2017)
# --------------------------------------------------------------------------
def pos_signal(rgb, fps):
    n = len(rgb)
    l = max(2, int(round(1.6 * fps)))
    P = np.array([[0.0, 1.0, -1.0], [-2.0, 1.0, 1.0]])
    out = np.zeros(n)
    for t in range(n - l + 1):
        c = rgb[t:t + l]
        cn = c / (c.mean(axis=0) + 1e-9)      # 時間正規化, 消除膚色/亮度差異
        s = cn @ P.T                           # 投影到與亮度變化垂直的平面
        h = s[:, 0] + (s[:, 0].std() / (s[:, 1].std() + 1e-9)) * s[:, 1]
        out[t:t + l] += h - h.mean()           # overlap-add
    return out


def chrom_signal(rgb, fps):
    """CHROM (de Haan & Jeanne 2013): 兩個色差訊號依標準差比例相減, 抵銷亮度變化。"""
    n = len(rgb)
    l = max(2, int(round(1.6 * fps)))
    out = np.zeros(n)
    for t in range(n - l + 1):
        c = rgb[t:t + l]
        cn = c / (c.mean(axis=0) + 1e-9)
        x = 3 * cn[:, 0] - 2 * cn[:, 1]
        y = 1.5 * cn[:, 0] + cn[:, 1] - 1.5 * cn[:, 2]
        s = x - (x.std() / (y.std() + 1e-9)) * y
        out[t:t + l] += s - s.mean()
    return out


def green_signal(rgb, fps):
    """只看綠色通道 (血紅素吸收最強), 以平均值正規化。fps 參數只為了介面一致。"""
    g = rgb[:, 1]
    return g / (g.mean() + 1e-9) - 1


METHODS = {"POS": pos_signal, "CHROM": chrom_signal, "GREEN": green_signal}


# --------------------------------------------------------------------------
# 3. 傅立葉濾波
# --------------------------------------------------------------------------
def fft_bandpass(x, fps, low=HR_LOW_HZ, high=HR_HIGH_HZ):
    """FFT -> 把心跳範圍以外的頻率成分歸零 -> 反轉換回時域。"""
    x = x - x.mean()
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(len(x), d=1.0 / fps)
    spec[(freqs < low) | (freqs > high)] = 0
    return np.fft.irfft(spec, n=len(x))


def band_spectrum(x, fps, low=HR_LOW_HZ, high=HR_HIGH_HZ):
    """回傳心跳頻帶內的 (頻率, 功率)。加 Hann 窗並補零以取得較細的峰值位置。"""
    x = (x - x.mean()) * np.hanning(len(x))
    nfft = int(2 ** np.ceil(np.log2(len(x) * 8)))
    power = np.abs(np.fft.rfft(x, nfft)) ** 2
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fps)
    m = (freqs >= low) & (freqs <= high)
    return freqs[m], power[m]


def peak_and_snr(freqs, power, duration):
    """主峰頻率與 SNR(dB): (主峰 + 二次諧波附近的能量) / (頻帶內其餘能量)。"""
    f0 = freqs[np.argmax(power)]
    half = max(0.1, 2.0 / duration)            # Hann 窗主瓣半寬
    sig = (np.abs(freqs - f0) <= half) | (np.abs(freqs - 2 * f0) <= half)
    noise = power[~sig].sum()
    return f0, 10 * np.log10(power[sig].sum() / (noise + 1e-12))


# --------------------------------------------------------------------------
# 4. 判定
# --------------------------------------------------------------------------
def analyze(rgb, fps, win_sec=10.0, snr_thr=2.5, bpm_tol=8.0, min_ratio=0.6):
    pulse = pos_signal(rgb, fps)
    filtered = fft_bandpass(pulse, fps)

    win = int(round(win_sec * fps))
    if len(pulse) < win:                       # 影片太短 -> 整段當一個視窗
        win = len(pulse)
    step = max(1, int(round(fps)))
    bpms, snrs = [], []
    for s in range(0, len(pulse) - win + 1, step):
        f, p = band_spectrum(pulse[s:s + win], fps)
        f0, snr = peak_and_snr(f, p, win / fps)
        bpms.append(f0 * 60)
        snrs.append(snr)
    bpms, snrs = np.array(bpms), np.array(snrs)

    # 真人: 頻譜峰值明顯 (SNR 高) 且各視窗的心率彼此一致 (雜訊的峰值會亂跳)
    bpm_med = float(np.median(bpms))
    good = (snrs >= snr_thr) & (np.abs(bpms - bpm_med) <= bpm_tol)
    ratio = float(good.mean())

    return {
        "is_live": ratio >= min_ratio,
        "good_ratio": ratio,
        "bpm": bpm_med,
        "snr_db": float(np.median(snrs)),
        "bpms": bpms, "snrs": snrs,
        "pulse": pulse, "filtered": filtered,
        "win_sec": win / fps, "n_windows": len(bpms),
    }


def save_plot(rgb, fps, res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.arange(len(rgb)) / fps
    fig, ax = plt.subplots(4, 1, figsize=(10, 11))
    for c, name in enumerate("RGB"):
        ax[0].plot(t, rgb[:, c] - rgb[:, c].mean(), color=name.lower(), lw=0.8, label=name)
    ax[0].set(title="Mean face colour (mean removed)", xlabel="time (s)")
    ax[0].legend(loc="upper right")

    ax[1].plot(t, res["filtered"], "k", lw=0.8)
    ax[1].set(title=f"Pulse signal after FFT band-pass ({HR_LOW_HZ}-{HR_HIGH_HZ} Hz)",
              xlabel="time (s)")

    f, p = band_spectrum(res["pulse"], fps)
    ax[2].plot(f * 60, p / p.max(), "k")
    ax[2].axvline(res["bpm"], color="r", ls="--", label=f"{res['bpm']:.0f} BPM")
    ax[2].set(title="Spectrum inside heart-rate band", xlabel="BPM")
    ax[2].legend()

    wt = np.arange(res["n_windows"]) + res["win_sec"] / 2
    ax[3].plot(wt, res["bpms"], "o-", ms=3, label="BPM per window")
    ax[3].set(xlabel="window centre (s)", ylabel="BPM", ylim=(40, 245))
    a2 = ax[3].twinx()
    a2.plot(wt, res["snrs"], "g.-", ms=3)
    a2.set_ylabel("SNR (dB)", color="g")
    verdict = "LIVE" if res["is_live"] else "NOT LIVE"
    ax[3].set_title(f"{verdict}  |  median SNR {res['snr_db']:.1f} dB  |  "
                    f"consistent windows {res['good_ratio']:.0%}")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="rPPG 真人偵測")
    ap.add_argument("source", help="影片路徑, 或 webcam 編號 (例如 0)")
    ap.add_argument("--duration", type=float, help="最多分析幾秒 (webcam 預設 20)")
    ap.add_argument("--roi", help="手動指定 ROI: x,y,w,h (略過人臉偵測)")
    ap.add_argument("--window", type=float, default=10.0, help="滑動視窗長度 (秒)")
    ap.add_argument("--snr-thr", type=float, default=2.5, help="SNR 門檻 (dB), 與 agent 的工具相同")
    ap.add_argument("--plot", default="rppg_result.png", help="結果圖檔路徑 ('' = 不輸出)")
    ap.add_argument("--show", action="store_true", help="分析影片檔時顯示預覽")
    a = ap.parse_args()

    source = int(a.source) if a.source.isdigit() else a.source
    duration = a.duration or (20.0 if isinstance(source, int) else None)
    roi = tuple(int(v) for v in a.roi.split(",")) if a.roi else None

    try:
        rgb, fps, rate = extract_rgb(source, roi, duration, a.show)
    except RuntimeError as e:
        sys.exit(f"錯誤: {e}")

    secs = len(rgb) / fps
    print(f"取得 {len(rgb)} 幀, {fps:.1f} fps, {secs:.1f} 秒, 人臉偵測率 {rate:.0%}")
    if secs < 8:
        print("警告: 影片少於 8 秒, 頻率解析度不足, 結果不可靠 (建議 15 秒以上)")
    if fps < 2 * HR_HIGH_HZ:
        sys.exit(f"錯誤: fps 太低 ({fps:.1f}), 無法解析到 {HR_HIGH_HZ} Hz")
    if rate < 0.5:
        print("警告: 人臉偵測率偏低, ROI 可能不穩定")

    res = analyze(rgb, fps, a.window, a.snr_thr)
    print(f"估計心率    : {res['bpm']:.0f} BPM")
    print(f"SNR (中位數): {res['snr_db']:.1f} dB (門檻 {a.snr_thr} dB)")
    print(f"穩定視窗比例: {res['good_ratio']:.0%} ({res['n_windows']} 個視窗)")
    print("判定結果    : " + ("真人 (偵測到穩定的心跳訊號)" if res["is_live"]
                              else "非真人 / 無法確認 (沒有穩定的心跳訊號)"))
    if a.plot:
        save_plot(rgb, fps, res, a.plot)
        print(f"圖表已存至  : {a.plot}")
    return 0 if res["is_live"] else 1


if __name__ == "__main__":
    sys.exit(main())
