"""Mono signals for analysis without destructive stereo cancellation."""
from __future__ import annotations

import numpy as np


def analysis_mono(data: np.ndarray) -> np.ndarray:
    """Keep the normal channel average unless it loses most channel power.

    Opposite-polarity channels can cancel when averaged even though both carry
    audible music. For those blocks, analyse the strongest channel instead.
    This affects detection only: playback and exported samples stay untouched.
    """
    data = np.asarray(data, dtype=np.float32)
    if data.ndim == 1:
        return data
    if data.shape[0] == 0 or data.shape[1] == 0:
        return np.zeros(data.shape[0], dtype=np.float32)
    if data.shape[1] == 1:
        return data[:, 0]
    mono = data.mean(axis=1)
    channel_power = np.einsum("ij,ij->j", data, data, dtype=np.float64) / data.shape[0]
    mixed_power = np.einsum("i,i->", mono, mono, dtype=np.float64) / data.shape[0]
    if mixed_power < 0.25 * float(channel_power.mean()):
        return data[:, int(np.argmax(channel_power))]
    return mono
