"""Vinyl regression cases: noisy edges, album export, levels, and side labels."""
from copy import deepcopy
import os
import numpy as np
import pytest
import soundfile as sf

from splytnyt.analysis.vinyl import trim_quiet_edges
from splytnyt.app.exporting import export_project
from splytnyt.app.session import Session
from splytnyt.audio.measure import LoudnessResult
from splytnyt.audio.gain import plan_fixed_gain


class Reader:
    def __init__(self, data):
        self.data = data

    def read(self, start, count):
        return self.data[start:start+count]


def recording(sr=8000):
    rng = np.random.default_rng(42)
    # A very quiet, phase-inverted stereo vinyl rip. An isolated needle
    # drop precedes two musical phrases with a deliberate interior pause.
    data = rng.normal(0, .00001, 22*sr)
    for a, b in ((4, 9), (12, 18)):
        t = np.arange((b-a)*sr)/sr
        data[a*sr:b*sr] += .008*np.sin(2*np.pi*440*t)
    data[sr:sr+80] += .08
    return np.column_stack((data, -data)).astype(np.float32)


def test_trim_rejects_needle_click_and_preserves_interior_pause():
    sr=8000
    data=recording(sr)
    a,b=trim_quiet_edges(Reader(data),0,len(data),sr)
    assert 3.6 < a/sr < 4
    assert 18 < b/sr < 18.8
    assert a < 9*sr < 12*sr < b


def test_trim_keeps_gapless_and_unassessable_audio():
    sr=8000
    for data in (np.zeros((4*sr,2)), np.full((4*sr,2),.01)):
        assert trim_quiet_edges(Reader(data),0,len(data),sr)==(0,len(data))


def test_export_music_with_trim_gain_and_no_project_mutation(tmp_path):
    sr=8000
    data=recording(sr)
    path=tmp_path/'vinyl.wav'
    sf.write(path,data,sr,subtype='FLOAT')
    session=Session()
    session.import_files([str(path)])
    p=session.project
    p.tracks[0].section_type='music'
    p.tracks[0].title='Album song'
    original=deepcopy(p.tracks)
    settings=p.export_settings
    settings.output_dir=str(tmp_path/'export')
    settings.export_profile='songs'
    settings.trim_quiet_edges=True
    settings.gain_mode='shared'
    settings.shared_gain_db=6
    report=export_project(p,settings)
    assert len(report.files)==1
    assert len(report.omissions)==2
    assert 'shared gain +6.0 dB' in report.gain_description
    assert p.tracks==original
    exported,out_sr=sf.read(report.files[0],always_2d=True)
    assert out_sr==sr
    assert 14*sr < len(exported) < 15*sr
    assert np.max(np.abs(exported)) == pytest.approx(.008*10**(6/20),abs=.0002)


def test_fixed_shared_gain_respects_peak_ceiling():
    measured=LoudnessResult(integrated_lufs=-38,true_peak_dbtp=-14,duration_frames=8000)
    plan=plan_fixed_gain(measured,20,-1)
    assert not plan.feasible
    assert plan.safe_gain_db==13
    assert plan_fixed_gain(measured,6,-1).gain_db==6


def test_soft_side_opening_is_not_delayed_to_loud_music():
    from splytnyt.analysis.metadata_split import split_album_with_metadata
    from splytnyt.core.model import Worklist, WorklistItem
    from splytnyt.metadata.identify import IdentificationResult
    sr=8000
    def tone(seconds, frequency, amp=.02):
        return amp*np.sin(2*np.pi*frequency*np.arange(seconds*sr)/sr)
    data=np.r_[np.zeros(2*sr),tone(20,220),tone(20,440),np.zeros(8*sr),
               tone(10,660,.0002),tone(10,660),tone(20,880),np.zeros(2*sr)]
    wl=Worklist(items=[WorklistItem(title=str(i),duration_hint=20,
                                  set_number='A' if i<2 else 'B') for i in range(4)])
    out=split_album_with_metadata(Reader(np.column_stack((data,data))),sr,len(data),
        IdentificationResult(recording_kind='album',worklist=wl))
    assert abs(out.tracks[2].start_frame/sr-50)<2


def test_trim_preserves_anchored_soft_side_opening(tmp_path):
    sr=8000
    t=np.arange(10*sr)/sr
    mono=np.r_[.0002*np.sin(2*np.pi*660*t),.02*np.sin(2*np.pi*660*t),np.zeros(4*sr)]
    path=tmp_path/'side.wav'
    sf.write(path,np.column_stack((mono,mono)),sr,subtype='FLOAT')
    session=Session();session.import_files([str(path)])
    p=session.project
    track=p.tracks[0]
    track.section_type='music';track.worklist_index=0;track.worklist_id='release'
    track.boundary_placement='metadata_album'
    p.active_worklist_id='release'
    p.cache['smart_identification']={'diagnostics':{'side_anchors':{'0':[0,0]}}}
    p.export_settings.output_dir=str(tmp_path/'out')
    p.export_settings.trim_quiet_edges=True
    report=export_project(p,p.export_settings)
    data,_=sf.read(report.files[0],always_2d=True)
    assert 20*sr < len(data) < 21*sr
    assert np.max(np.abs(data[:sr]))==pytest.approx(.0002,abs=.00001)


def test_lookup_preserves_vinyl_sides_and_export_controls():
    os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
    from PySide6.QtWidgets import QApplication
    from splytnyt.ui.providers import ProviderLookupDialog
    from splytnyt.ui.dialogs import ExportDialog
    from splytnyt.metadata import TrackCandidate
    from splytnyt.core.model import ExportSettings
    app=QApplication.instance() or QApplication([])
    dialog=ProviderLookupDialog('album')
    dialog._on_tracks_ready([TrackCandidate(title='Song A',side='A'),TrackCandidate(title='Song B',side='B')])
    assert [i.set_number for i in dialog.worklist().items]==['A','B']
    export=ExportDialog(ExportSettings(shared_gain_db=12,trim_quiet_edges=True,gain_mode='shared'))
    assert export.values().shared_gain_db==12
    assert export.values().trim_quiet_edges
    assert export.shared_gain_spin.isEnabled()
    assert not export.target_spin.isEnabled()
    dialog.close()
    export.close()
    dialog.deleteLater()
    export.deleteLater()
    app.processEvents()


def test_continuous_cue_uses_exported_positions_after_trimming(tmp_path):
    sr=8000
    data=recording(sr)
    path=tmp_path/'vinyl.wav';sf.write(path,data,sr,subtype='FLOAT')
    session=Session();session.import_files([str(path)])
    session.split_at(11*sr)
    p=session.project
    for track in p.tracks:
        track.section_type='music'
    settings=p.export_settings
    settings.output_dir=str(tmp_path/'continuous')
    settings.mode='continuous';settings.trim_quiet_edges=True
    report=export_project(p,settings)
    cue=open(report.cue_path,encoding='utf-8').read()
    indexes=[line.strip().split()[-1] for line in cue.splitlines() if 'INDEX 01' in line]
    first_frames=sf.info(report.files[0]).frames
    from splytnyt.core.units import frames_to_tc
    assert indexes==['00:00:00',frames_to_tc(first_frames,sr)]


def test_album_lookup_runs_metadata_split_for_imported_audio(monkeypatch):
    from types import SimpleNamespace
    from splytnyt.ui import main_window
    from splytnyt.core.model import Worklist, WorklistItem
    wl=Worklist(name='Exact release',provider='MusicBrainz',items=[WorklistItem(title='Song',duration_hint=120)])
    prefilled = {}
    dialog=SimpleNamespace(exec=lambda:1,worklist=lambda:wl,
                           artist_edit=SimpleNamespace(text=lambda:'Sui Generis', setText=lambda text:prefilled.update(artist=text)),
                           title_edit=SimpleNamespace(setText=lambda text:prefilled.update(album=text)))
    factory=lambda *args:dialog
    factory.Accepted=1
    monkeypatch.setattr(main_window,'ProviderLookupDialog',factory)
    outcomes=[]
    window=SimpleNamespace(session=SimpleNamespace(project=SimpleNamespace(sources=[object()], metadata=SimpleNamespace(artist='Sui Generis', album='Vida'))),
                           run_smart_split=lambda identification:outcomes.append(identification))
    main_window.MainWindow.lookup_album(window)
    assert prefilled == {'artist': 'Sui Generis', 'album': 'Vida'}
    assert outcomes[0].worklist is wl
    assert outcomes[0].artist=='Sui Generis'
    assert outcomes[0].title=='Exact release'


def test_export_start_preview_uses_retained_audio():
    from types import SimpleNamespace
    from splytnyt.ui.main_window import MainWindow
    from splytnyt.core.model import Track, Project, Source
    sr=8000
    data=recording(sr)
    reader=Reader(data);reader.sample_rate=sr
    track=Track(start_frame=0,end_frame=len(data),section_type='music')
    p=Project(sources=[Source(sample_rate=sr,channels=2,frames=len(data))],tracks=[track])
    p.export_settings.trim_quiet_edges=True
    played=[]
    window=SimpleNamespace(session=SimpleNamespace(project=p),_reader=reader,
        _current_boundary=lambda:0,_track_starting_at=lambda frame:track,
        _play_range=lambda a,b,message:played.append((a,b)))
    MainWindow.preview_exported_start(window)
    assert 3.6*sr < played[0][0] < 4*sr
    assert played[0][1]-played[0][0]==3*sr


def test_export_embeds_artwork_in_flac_and_saves_cover_copy(tmp_path):
    import struct, zlib
    sr = 8000
    data = recording(sr)
    wav_path = tmp_path / 'album.wav'
    sf.write(wav_path, data, sr, subtype='FLOAT')

    # Build a minimal valid 4x4 PNG
    raw = b''.join(b'\x00' + bytes((120, 40, 200)) * 4 for _ in range(4))
    def _chunk(tag, payload):
        return struct.pack('>I', len(payload)) + tag + payload + struct.pack('>I', zlib.crc32(tag + payload) & 0xFFFFFFFF)
    png_bytes = (
        b'\x89PNG\r\n\x1a\n'
        + _chunk(b'IHDR', struct.pack('>IIBBBBB', 4, 4, 8, 2, 0, 0, 0))
        + _chunk(b'IDAT', zlib.compress(raw))
        + _chunk(b'IEND', b'')
    )
    art_path = tmp_path / 'front.png'
    art_path.write_bytes(png_bytes)

    session = Session()
    session.import_files([str(wav_path)])
    p = session.project
    p.tracks[0].section_type = 'music'
    p.tracks[0].title = 'Test Song'
    p.export_settings.output_dir = str(tmp_path / 'out')
    p.export_settings.container = 'flac'
    p.export_settings.artwork_path = str(art_path)
    report = export_project(p, p.export_settings)

    assert len(report.files) == 1
    assert os.path.isfile(report.artwork_path)
    assert os.path.basename(report.artwork_path) == 'cover.png'

    # Check that FLAC contains a METADATA_PICTURE block (type 6) with our PNG
    from splytnyt.audio.tags.flac import METADATA_PICTURE, _read_metadata_blocks
    blocks, _ = _read_metadata_blocks(report.files[0])
    pic_blocks = [payload for btype, payload in blocks if btype == METADATA_PICTURE]
    assert len(pic_blocks) == 1
    assert png_bytes in pic_blocks[0]


def test_export_dialog_hides_mp3_for_flac_and_filters_recording_types(tmp_path):
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from PySide6.QtWidgets import QApplication
    from splytnyt.ui.dialogs import ExportDialog, ExportProgressDialog
    from splytnyt.core.model import ExportSettings

    app = QApplication.instance() or QApplication([])
    import struct, zlib
    raw = b''.join(b'\x00' + bytes((120, 40, 200)) * 4 for _ in range(4))
    def _chunk(tag, payload):
        return struct.pack('>I', len(payload)) + tag + payload + struct.pack('>I', zlib.crc32(tag + payload) & 0xFFFFFFFF)
    png_bytes = (
        b'\x89PNG\r\n\x1a\n'
        + _chunk(b'IHDR', struct.pack('>IIBBBBB', 4, 4, 8, 2, 0, 0, 0))
        + _chunk(b'IDAT', zlib.compress(raw))
        + _chunk(b'IEND', b'')
    )
    art = tmp_path / 'cover.png'
    art.write_bytes(png_bytes)
    dlg = ExportDialog(
        ExportSettings(container='flac', artwork_path=str(art), trim_quiet_edges=True),
        recording_mode='album',
        musicbrainz_release_id='5610f6e9-2fcc-40c4-a617-4022df9b6d83',
    )
    # MP3 quality must be hidden when exporting FLAC, shown only for MP3
    assert dlg.mp3_bitrate.isHidden()
    dlg.container_combo.setCurrentIndex(dlg.container_combo.findData('mp3'))
    assert not dlg.mp3_bitrate.isHidden()
    dlg.container_combo.setCurrentIndex(dlg.container_combo.findData('wav'))
    assert dlg.mp3_bitrate.isHidden()
    dlg.container_combo.setCurrentIndex(dlg.container_combo.findData('flac'))

    # Album mode shows vinyl trim and hides concert/theatre options
    assert not dlg.trim_edges_check.isHidden()
    assert dlg.section_combo.isHidden()
    assert dlg.profile_combo.isHidden()
    assert dlg.submarker_check.isHidden()
    assert dlg.values().artwork_path == str(art)
    assert not dlg.artwork_fetch_btn.isHidden()

    # Concert mode shows applause/banter and hides vinyl/theatre
    dlg.recording_type_combo.setCurrentIndex(dlg.recording_type_combo.findData('concert'))
    assert dlg.trim_edges_check.isHidden()
    assert not dlg.section_combo.isHidden()
    assert dlg.profile_combo.isHidden()

    # Theatre mode shows theatre profile & submarkers and hides vinyl/concert
    dlg.recording_type_combo.setCurrentIndex(dlg.recording_type_combo.findData('theater'))
    assert dlg.trim_edges_check.isHidden()
    assert dlg.section_combo.isHidden()
    assert not dlg.profile_combo.isHidden()
    assert not dlg.submarker_check.isHidden()
    dlg.close()
    dlg.deleteLater()

    # Progress dialog updates and emits cancel
    cancelled = []
    prog = ExportProgressDialog('flac', str(tmp_path))
    prog.cancel_requested.connect(lambda: cancelled.append(True))
    prog.update_progress(0.5, 'Writing track 4...')
    assert prog.progress_bar.value() == 50
    assert prog.status_label.text() == 'Writing track 4...'
    prog.cancel_button.click()
    assert cancelled == [True]
    prog.close()
    prog.deleteLater()
    app.processEvents()


def test_reversed_vinyl_side_order_is_detected():
    from splytnyt.analysis.metadata_split import split_album_with_metadata
    from splytnyt.core.model import Worklist, WorklistItem
    from splytnyt.metadata.identify import IdentificationResult

    sr = 4000
    def tone(seconds, freq, amp=0.05):
        return amp * np.sin(2 * np.pi * freq * np.arange(seconds * sr) / sr)

    # Side A is 120s (60 + 60), Side B is 80s (40 + 40), recorded B first then A
    data = np.r_[
        np.zeros(2 * sr),
        tone(39, 330), np.zeros(1 * sr), tone(40, 440),
        np.zeros(10 * sr),  # side flip
        tone(59, 550), np.zeros(1 * sr), tone(60, 660),
        np.zeros(2 * sr),
    ]
    wl = Worklist(items=[
        WorklistItem(title='A1', duration_hint=60, set_number='A', position=1),
        WorklistItem(title='A2', duration_hint=60, set_number='A', position=2),
        WorklistItem(title='B1', duration_hint=40, set_number='B', position=3),
        WorklistItem(title='B2', duration_hint=40, set_number='B', position=4),
    ])
    out = split_album_with_metadata(
        Reader(np.column_stack((data, data)).astype(np.float32)),
        sr,
        len(data),
        IdentificationResult(recording_kind='album', worklist=wl),
    )
    assert out.diagnostics.get('sides_reordered') is True
    assert [t.title for t in out.tracks] == ['B1', 'B2', 'A1', 'A2']
    assert [t.track_number for t in out.tracks] == [3, 4, 1, 2]


def test_trim_never_removes_breathing_space_between_songs_on_same_side(tmp_path):
    sr = 8000
    t_song = np.arange(8 * sr) / sr
    tone1 = 0.05 * np.sin(2 * np.pi * 440 * t_song)
    # Soft piano-like intro (20 dB quieter than main song) preceded by 1.5s gap
    soft_intro = 0.004 * np.sin(2 * np.pi * 523 * np.arange(1 * sr) / sr)
    tone2 = 0.05 * np.sin(2 * np.pi * 660 * np.arange(7 * sr) / sr)
    # 4s lead-in | Song 1 (8s) | 3s gap | Song 2 (1s soft intro + 7s) | 4s lead-out
    mono = np.r_[np.zeros(4 * sr), tone1, np.zeros(3 * sr), soft_intro, tone2, np.zeros(4 * sr)]
    wav_path = tmp_path / 'side_a.wav'
    sf.write(wav_path, np.column_stack((mono, mono)).astype(np.float32), sr, subtype='FLOAT')

    session = Session()
    session.import_files([str(wav_path)])
    cut_frame = int(13.5 * sr)  # middle of the 3s gap between Song 1 and Song 2
    session.split_at(cut_frame)
    p = session.project
    for i, trk in enumerate(p.sorted_tracks(), 1):
        trk.section_type = 'music'
        trk.title = f'Song {i}'

    p.export_settings.output_dir = str(tmp_path / 'out')
    p.export_settings.trim_quiet_edges = True
    report = export_project(p, p.export_settings)

    assert len(report.files) == 2
    # Only Song 1 lead-in and Song 2 lead-out should be trimmed; the interior gap & soft intro stay intact!
    assert len(report.omissions) == 2
    assert 'Song 1' in report.omissions[0][0] and 'lead-in' in report.omissions[0][1]
    assert 'Song 2' in report.omissions[1][0] and 'lead-out' in report.omissions[1][1]

    # Song 2 must start at exact cut_frame (keeping 1.5s breathing room + 1s soft intro before tone2)
    s2_data, _ = sf.read(report.files[1], always_2d=True)
    # At 1.5s..2.5s inside Song 2, the soft intro must be present!
    intro_peak = float(np.max(np.abs(s2_data[int(1.6 * sr):int(2.4 * sr)])))
    assert intro_peak == pytest.approx(0.004, abs=0.0005)
