"""Exercise the same buttons and asynchronous steps used by desktop users."""

import threading
import time

import pytest
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog

from splytnyt.metadata import ITUNES, MUSICBRAINZ, ProviderUnavailable, ReleaseCandidate, TrackCandidate
from splytnyt.metadata.musicbrainz import MusicBrainzProvider
from splytnyt.ui.providers import ALBUM, CONCERT, ProviderLookupDialog


def wait_for_lookup(dialog):
    deadline = time.monotonic() + 3
    while dialog._worker is not None and time.monotonic() < deadline:
        QApplication.processEvents()
        QTest.qWait(5)
    assert dialog._worker is None, "lookup failed to finish through the Qt event loop"


def release(identifier, title="Vida"):
    return ReleaseCandidate(provider="musicbrainz", provider_id=identifier, title=title, artist="Sui Generis")


def test_album_search_buttons_reach_an_editable_tracklist(monkeypatch):
    calls = []
    monkeypatch.setattr(MusicBrainzProvider, "search_albums", lambda _, artist, title: calls.append((artist, title)) or [release("group")])
    monkeypatch.setattr(MusicBrainzProvider, "releases_of", lambda _, identifier: [release("edition")])
    monkeypatch.setattr(MusicBrainzProvider, "release_tracks", lambda _, identifier: [
        TrackCandidate(title="Canción para mi muerte", duration_seconds=144.426, position=1, side="A"),
        TrackCandidate(title="Amigo, vuelve a casa pronto", duration_seconds=210, position=2, side="B"),
    ])
    dialog = ProviderLookupDialog(ALBUM)
    dialog.source_combo.setCurrentIndex(dialog.source_combo.findData(MUSICBRAINZ))
    dialog.artist_edit.setText("Sui Generis")
    dialog.title_edit.setText("Vida")
    dialog.search_button.click()
    wait_for_lookup(dialog)
    assert calls == [("Sui Generis", "Vida")]
    assert dialog.stack.currentIndex() == 1
    dialog.choose_button.click()
    wait_for_lookup(dialog)
    assert dialog.stack.currentIndex() == 2
    dialog.edition_button.click()
    wait_for_lookup(dialog)
    assert dialog.stack.currentIndex() == 3
    assert dialog.use_button.isEnabled()
    assert dialog.worklist().items[0].duration_hint == pytest.approx(144.426)
    dialog.track_table.selectRow(0)
    dialog._remove_row()
    assert dialog.worklist().items[0].set_number == "B"
    dialog.back_button.click()
    assert dialog.stack.currentIndex() == 2
    assert not dialog.use_button.isEnabled()
    dialog.reject()


def test_failed_search_can_be_retried(monkeypatch):
    def fail(*args):
        raise ProviderUnavailable("MusicBrainz did not answer in time.")
    monkeypatch.setattr(MusicBrainzProvider, "search_albums", fail)
    dialog = ProviderLookupDialog()
    dialog.source_combo.setCurrentIndex(dialog.source_combo.findData(MUSICBRAINZ))
    dialog.artist_edit.setText("Sui Generis")
    dialog.search_button.click()
    wait_for_lookup(dialog)
    assert "did not answer" in dialog.status_label.text()
    assert dialog.search_button.isEnabled()
    monkeypatch.setattr(MusicBrainzProvider, "search_albums", lambda *args: [release("group")])
    dialog.artist_edit.returnPressed.emit()
    wait_for_lookup(dialog)
    assert dialog.stack.currentIndex() == 1
    dialog.reject()


@pytest.mark.parametrize("mode", [ALBUM, CONCERT])
def test_empty_input_does_not_start_a_worker(mode):
    dialog = ProviderLookupDialog(mode)
    dialog.search_button.click()
    assert dialog._worker is None
    assert dialog.search_button.isEnabled()
    assert "Type an artist" in dialog.status_label.text()
    dialog.reject()


def test_concert_search_also_starts_the_worker(monkeypatch):
    from splytnyt.metadata.setlistfm import SetlistFmProvider
    calls = []
    monkeypatch.setattr(SetlistFmProvider, "search_concerts", lambda _, **kwargs: calls.append(kwargs) or [])
    dialog = ProviderLookupDialog(CONCERT)
    dialog.artist_edit.setText("Sui Generis")
    dialog.search_button.click()
    wait_for_lookup(dialog)
    assert calls[0]["artist"] == "Sui Generis"
    assert "no concert" in dialog.status_label.text()
    dialog.reject()


def test_cancel_during_request_keeps_worker_alive_and_ignores_late_result(monkeypatch):
    gate = threading.Event()
    calls = []
    def slow_search(*args):
        calls.append(True)
        gate.wait(2)
        return [release("group")]
    monkeypatch.setattr(MusicBrainzProvider, "search_albums", slow_search)
    dialog = ProviderLookupDialog()
    dialog.source_combo.setCurrentIndex(dialog.source_combo.findData(MUSICBRAINZ))
    dialog.artist_edit.setText("Sui Generis")
    dialog.search_button.click()
    worker = dialog._worker
    try:
        assert not dialog.stack.isEnabled()
        dialog._start_search()
        assert dialog._worker is worker
        dialog.reject()
        assert worker.parent() is QApplication.instance()
    finally:
        gate.set()
        wait_for_lookup(dialog)
    assert calls == [True]
    assert dialog.stack.currentIndex() == 0
    assert dialog.result() == QDialog.DialogCode.Rejected


def test_empty_tracklist_cannot_be_applied():
    dialog = ProviderLookupDialog()
    dialog._on_tracks_ready([])
    assert not dialog.use_button.isEnabled()
    assert "no tracks" in dialog.status_label.text()
    dialog.reject()


@pytest.mark.parametrize("fails", [False, True])
def test_main_edition_picker_keeps_event_loop_responsive(monkeypatch, fails):
    from types import SimpleNamespace
    from PySide6.QtWidgets import QComboBox
    from splytnyt.metadata import identify
    from splytnyt.ui.main_window import MainWindow

    gate = threading.Event()
    candidate = SimpleNamespace(label="Another edition", detail="Vinyl")
    ident = SimpleNamespace(candidates=[None, candidate], selected_index=0, worklist="old")
    combo = QComboBox()
    combo.addItems(["Old edition", "Another edition"])
    combo.setCurrentIndex(1)
    outcomes, messages, threads = [], [], []

    def lookup(cand):
        threads.append(threading.get_ident())
        gate.wait(2)
        if fails:
            raise ProviderUnavailable("temporarily unavailable")
        return "new tracklist"

    monkeypatch.setattr(identify, "load_candidate_worklist", lookup)
    window = SimpleNamespace(
        _release_worker=None, _last_identification=ident, release_combo=combo,
        session=SimpleNamespace(status=messages.append),
        run_smart_split=lambda identification: outcomes.append(identification.worklist),
    )
    MainWindow._on_release_candidate_changed(window, 1)
    try:
        assert window._release_worker is not None
        assert not combo.isEnabled()
        QApplication.processEvents()
    finally:
        gate.set()
        deadline = time.monotonic() + 3
        while window._release_worker is not None and time.monotonic() < deadline:
            QTest.qWait(5)
    assert window._release_worker is None
    assert threads[0] != threading.get_ident()
    assert combo.isEnabled()
    assert ident.selected_index == (0 if fails else 1)
    assert outcomes == ([] if fails else ["new tracklist"])
    if fails:
        assert combo.currentIndex() == 0
        assert "failed" in messages[-1]
