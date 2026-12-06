import copy
import math
import os
import random
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "agent"))

REGIONS = ("forehead", "left_cheek", "right_cheek", "combined")
METHODS = ("POS", "CHROM", "GREEN")


def _make_synthetic_evidence():
    """30 s, 10 Hz: forehead/POS and combined/CHROM = 72 BPM sine + small noise; other 10 = white noise.

    combined/CHROM carries the pulse so a full-video combined scan can support a 'live' verdict
    (the evidence standard); combined/POS stays noise for tests that need a no-pulse scan."""
    rng = random.Random(0)
    hz, secs = 10, 30
    n = hz * secs
    signals = {}
    for region in REGIONS:
        for method in METHODS:
            key = f"{region}/{method}"
            if key in ("forehead/POS", "combined/CHROM"):
                signals[key] = [round(math.sin(2 * math.pi * 1.2 * i / hz) + rng.gauss(0, 0.3), 1)
                                for i in range(n)]
            else:
                signals[key] = [round(rng.gauss(0, 1), 1) for _ in range(n)]
    return {
        "duration_s": 30.0, "fps": 30.0, "width": 640, "height": 480,
        "bitrate_kbps": 1800, "bits_per_pixel": 0.2, "face_detect_rate": 1.0,
        "pulse_hz": hz, "signals": signals,
        "lum_pct": [0.3] * secs, "motion_pct": [0.5] * secs,
    }


_BASE = _make_synthetic_evidence()


@pytest.fixture
def synthetic_evidence():
    return copy.deepcopy(_BASE)
