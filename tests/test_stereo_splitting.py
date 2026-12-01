"""Changing stereo polarity must not erase songs from boundary analysis."""
from types import SimpleNamespace

import numpy as np
import pytest

from splytnyt.analysis.metadata_split import split_album_with_metadata
from splytnyt.app.jobs import AnalysisJob
from splytnyt.core.model import Worklist, WorklistItem
from splytnyt.metadata.identify import IdentificationResult


class Reader:
    def __init__(self, data):
        self.data = data
    def read(self, start, count):
        return self.data[start:start + count]
    def close(self):
        pass


def album(seed=0):
    sr = 8000
    rng = np.random.default_rng(seed)
    parts = [np.zeros(3 * sr)]
    for i, (duration, frequency) in enumerate(zip([25, 35, 20, 40], [220, 880, 330, 1320])):
        time = np.arange(duration * sr) / sr
        parts.append(.15 * np.sin(2 * np.pi * frequency * time) + rng.normal(0, .00001, len(time)))
        if i == 0:
            parts.append(np.zeros(2 * sr))
        if i == 1:
            parts.append(np.zeros(6 * sr))
    parts.append(np.zeros(2 * sr))
    return np.concatenate(parts).astype(np.float32), sr


@pytest.mark.parametrize("seed", [0, 19, 71])
@pytest.mark.parametrize("right_gain", [-1.0, -.8, 0.0])
def test_album_boundaries_survive_stereo_phase_and_channel_loss(seed, right_gain):
    mono, sr = album(seed)
    worklist = Worklist(provider="Reference", items=[
        WorklistItem(title=str(i + 1), duration_hint=d, position=i + 1, set_number="A" if i < 2 else "B")
        for i, d in enumerate([25, 35, 20, 40])
    ])
    ident = IdentificationResult(recording_kind="album", worklist=worklist)
    baseline = split_album_with_metadata(Reader(np.column_stack([mono, mono])), sr, len(mono), ident)
    changed = split_album_with_metadata(Reader(np.column_stack([mono, right_gain * mono])), sr, len(mono), ident)
    reference = [track.start_frame / sr for track in baseline.tracks[1:]]
    actual = [track.start_frame / sr for track in changed.tracks[1:]]
    assert len(actual) == 3
    assert actual == pytest.approx(reference, abs=.05)
    # The known song starts are 30, 71 and 91 seconds. The metadata mode
    # preserves some breathing room before the attack, so allow one second.
    assert actual == pytest.approx([30, 71, 91], abs=1.0)


@pytest.mark.parametrize("right_gain", [-1.0, -.8, 0.0])
def test_audio_only_analysis_survives_stereo_phase(monkeypatch, right_gain):
    mono, sr = album()
    project = SimpleNamespace(sample_rate=lambda: sr, total_frames=lambda: len(mono))
    def run(data):
        monkeypatch.setattr("splytnyt.audio.timeline.build_reader", lambda _: Reader(data))
        return AnalysisJob(project, classify=False).run()
    baseline = run(np.column_stack([mono, mono]))
    changed = run(np.column_stack([mono, right_gain * mono]))
    assert len(baseline.suggestions) >= 2
    assert [s.frame for s in changed.suggestions] == pytest.approx([s.frame for s in baseline.suggestions], abs=sr * .05)
