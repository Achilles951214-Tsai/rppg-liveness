import os
from pathlib import Path

import numpy as np
import pytest

import make_test_video
import rppg_liveness as r

ROOT = Path(__file__).resolve().parents[1]
MARTA = ROOT / "web_videos" / "real_marta.webm"
ROI = (100, 60, 120, 120)


@pytest.fixture(scope="module")
def live_video(tmp_path_factory):
    path = tmp_path_factory.mktemp("vid") / "test_live.avi"
    make_test_video.make(str(path), 72, seed=1)
    return path


def test_manual_roi_only_combined(live_video):
    rgb, fps, rate, motion = r.extract_rgb_regions(str(live_video), manual_roi=ROI)
    assert set(rgb) == {"combined"}
    assert abs(fps - 30) < 0.5
    assert len(motion) > 0 and all(m == 0 for m in motion)
    old, _, _ = r.extract_rgb(str(live_video), manual_roi=ROI)
    assert np.allclose(rgb["combined"], old)


@pytest.mark.skipif(not MARTA.exists(), reason="web video missing")
def test_face_regions_match_old_combined():
    rgb, fps, rate, motion = r.extract_rgb_regions(str(MARTA), duration=6)
    assert set(rgb) == {"forehead", "left_cheek", "right_cheek", "combined"}
    assert len({len(v) for v in rgb.values()}) == 1
    old, _, _ = r.extract_rgb(str(MARTA), duration=6)
    assert np.allclose(rgb["combined"], old)
    assert len(motion) == int(len(rgb["combined"]) / fps)
    assert min(motion) >= 0
