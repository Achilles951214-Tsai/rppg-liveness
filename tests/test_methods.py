import numpy as np
import pytest

import rppg_liveness as r

FPS = 30.0
T = np.arange(900) / FPS


def _pulse_rgb(seed=1):
    rng = np.random.default_rng(seed)
    return (np.array([180.0, 140.0, 110.0])
            + np.outer(np.sin(2 * np.pi * 1.2 * T), [0.4, 1.0, 0.5])
            + rng.normal(0, 0.2, (len(T), 3)))


def _power_near(sig, bpm):
    f, p = r.band_spectrum(sig, FPS)
    return p[np.abs(f * 60 - bpm) <= 2].max()


@pytest.mark.parametrize("method", ["POS", "CHROM", "GREEN"])
def test_methods_find_72_bpm(method):
    sig = r.METHODS[method](_pulse_rgb(), FPS)
    assert len(sig) == len(T)
    f, p = r.band_spectrum(sig, FPS)
    assert abs(f[np.argmax(p)] * 60 - 72) <= 3


def test_chrom_suppresses_pure_brightness():
    # 三通道等比例的亮度變化 (0.9 Hz = 54 BPM, 幅度 2%) 比脈動大得多;
    # CHROM 應把它壓下去, 讓 72 BPM 的脈動仍比 54 BPM 強
    rgb = _pulse_rgb() * (1 + 0.02 * np.sin(2 * np.pi * 0.9 * T))[:, None]
    sig = r.chrom_signal(rgb, FPS)
    assert _power_near(sig, 72) > _power_near(sig, 54)
