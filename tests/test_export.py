import numpy as np
import pytest

import export_evidence as ee
import make_test_video

ROI = (100, 60, 120, 120)


@pytest.fixture(scope="module")
def live_video(tmp_path_factory):
    path = tmp_path_factory.mktemp("vid") / "test_live.avi"
    make_test_video.make(str(path), 72, seed=1)
    return path


def test_manual_roi_v2(live_video):
    ev = ee.evidence_v2(str(live_video), roi=ROI)
    assert set(ev["signals"]) == {"combined/POS", "combined/CHROM", "combined/GREEN"}
    assert all(abs(len(s) - round(ev["duration_s"] * 10)) <= 1 for s in ev["signals"].values())
    assert set(ev["motion_pct"]) == {0}
    assert ev["pulse_hz"] == 10
    for key in ("duration_s", "fps", "width", "height", "bitrate_kbps", "bits_per_pixel",
                "face_detect_rate", "lum_pct"):
        assert key in ev


def test_missing_region_is_omitted(live_video, monkeypatch):
    t = np.arange(600) / 30.0
    rgb = np.array([180.0, 140.0, 110.0]) + np.outer(np.sin(2 * np.pi * 1.2 * t), [0.4, 1.0, 0.5])
    fake = {"forehead": rgb, "right_cheek": rgb, "combined": rgb}     # left_cheek 一直在畫面外
    monkeypatch.setattr(ee.r, "extract_rgb_regions",
                        lambda *a, **k: (fake, 30.0, 1.0, [0.0] * 20))
    ev = ee.evidence_v2(str(live_video))
    assert len(ev["signals"]) == 9
    assert not any(k.startswith("left_cheek/") for k in ev["signals"])
