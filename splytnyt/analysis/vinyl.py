"""Conservative quiet-edge trimming for export copies of album tracks.

Only the head and tail are examined. Interior pauses are never removed.
The threshold follows each track's recording level, so quiet vinyl rips do
not depend on a fixed digital-silence threshold. This is an auditionable
proposal, not a classifier that can distinguish groove noise from soft music.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter, binary_opening


def trim_quiet_edges(reader, start: int, end: int, sample_rate: int) -> tuple[int, int]:
    """Return retained frames with 150 ms before and 500 ms after content.

    Use 20 ms envelopes, a 300 ms median and one second of sustained activity
    to reject isolated vinyl clicks and needle-drop thumps.
Inspect at most 90 seconds at either edge, leaving a track unchanged when
there is no credible music/noise contrast. Never trim an entirely quiet track.
"""
    sr = int(sample_rate)
    step = max(1, round(.020 * sr))
    window = min(end - start, 90 * sr)
    if window < sr:
        return start, end

    def envelope(a, count):
        data = reader.read(a, count)
        # Channel power avoids cancellation in out-of-phase stereo.
        count = data.shape[0] // step
        if not count:
            return np.array([], dtype=float)
        power = np.mean(np.square(data[:count*step].astype(np.float64)).reshape(count, step, -1), axis=(1, 2))
        return 10 * np.log10(np.maximum(power, 1e-12))

    head = envelope(start, window)
    tail_start = end - window
    tail = envelope(tail_start, window)
    levels = np.r_[head, tail]
    if levels.size == 0:
        return start, end
    music_level = float(np.percentile(levels, 80))
    if music_level < -80 or music_level - float(np.percentile(levels, 10)) < 12:
        return start, end
    threshold = music_level - 20
    def active(env):
        mask = median_filter(env, size=15, mode="nearest") > threshold
        return np.flatnonzero(binary_opening(mask, structure=np.ones(50, dtype=bool)))

    head_active = active(head)
    tail_active = active(tail)
    if not head_active.size or not tail_active.size:
        return start, end
    a = max(start, start + int(head_active[0]) * step - round(.150 * sr))
    b = min(end, tail_start + (int(tail_active[-1]) + 1) * step + round(.500 * sr))
    if b - a < sr or a - start > window - sr or end - b > window - sr:
        return start, end
    # Avoid tiny edits and keep original boundaries on gapless tracks.
    return (a if a-start >= round(.5*sr) else start,
            b if end-b >= round(.5*sr) else end)
