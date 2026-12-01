"""Replay real Vida metadata through the HTTP adapter and desktop dialog."""

import json
from pathlib import Path
import urllib.error

import pytest
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from splytnyt.metadata import ITUNES, MUSICBRAINZ, ProviderError, ProviderNotFound, ProviderUnavailable
from splytnyt.metadata import itunes
from splytnyt.metadata.base import RateLimiter
from splytnyt.ui.providers import ProviderLookupDialog

FIXTURES = Path(__file__).parent / "fixtures"


class Response:
    def __init__(self, payload):
        self.payload = payload
    def __enter__(self):
        return self
    def __exit__(self, *args):
        pass
    def read(self):
        return self.payload


@pytest.fixture
def transport(monkeypatch):
    calls = []
    monkeypatch.setattr(itunes, "_REQUEST_LIMITER", RateLimiter(0))
    def open_request(request, timeout=None):
        calls.append(request.full_url)
        name = "itunes_vida_search.json" if "/search?" in request.full_url else "itunes_vida_tracks.json"
        return Response((FIXTURES / name).read_bytes())
    monkeypatch.setattr("urllib.request.urlopen", open_request)
    # Keep these tests independent of any real user's provider cache.
    monkeypatch.setattr(itunes, "default_cache_dir", lambda: "")
    return calls


def wait(dialog):
    for _ in range(600):
        QApplication.processEvents()
        if dialog._worker is None:
            return
        QTest.qWait(5)
    pytest.fail("album request did not complete")


def test_live_vida_response_has_exact_album_and_ordered_tracks(transport):
    provider = itunes.ITunesProvider(cache_dir="")
    albums = provider.search_albums("Sui Generis", "Vida")
    assert [(a.title, a.artist, a.provider_id, a.track_count) for a in albums] == [
        ("Vida", "Sui Generis", "321615255", 11)
    ]
    tracks = provider.release_tracks(albums[0].provider_id)
    assert len(tracks) == 11
    assert tracks[0].title == "Canción Para Mi Muerte"
    assert tracks[-1].title == "Pos Ludio"
    assert tracks[0].duration_seconds == pytest.approx(215.868)
    assert sum(t.duration_seconds for t in tracks) == pytest.approx(1997.104)
    assert [t.position for t in tracks] == list(range(1, 12))
    assert all(not t.side for t in tracks)
    assert "country=US" in transport[0]
    assert len(transport) == 2


def test_selectable_apple_source_reaches_vida_tracklist_without_musicbrainz(transport, monkeypatch):
    from splytnyt.metadata.musicbrainz import MusicBrainzProvider
    monkeypatch.setattr(MusicBrainzProvider, "search_albums", lambda *args: pytest.fail("Apple must not depend on MusicBrainz"))
    dialog = ProviderLookupDialog()
    assert dialog.source_combo.currentData() == ITUNES
    dialog.artist_edit.setText("Sui Generis")
    dialog.title_edit.setText("Vida")
    dialog.search_button.click()
    wait(dialog)
    assert dialog.stack.currentIndex() == 1
    dialog.choose_button.click()
    wait(dialog)
    assert dialog.stack.currentIndex() == 3
    worklist = dialog.worklist()
    assert worklist.provider == ITUNES
    assert worklist.provider_id == "321615255"
    assert worklist.name == "Vida"
    assert len(worklist.items) == 11
    assert worklist.items[0].duration_hint == pytest.approx(215.868)
    assert dialog.use_button.isEnabled()
    dialog.back_button.click()
    assert dialog.stack.currentIndex() == 1
    dialog.back_button.click()
    dialog.source_combo.setCurrentIndex(dialog.source_combo.findData(MUSICBRAINZ))
    assert dialog.worklist() is None
    assert dialog._selected_release is None
    assert "physical" in dialog.source_note.text()
    dialog.reject()


def test_lookup_orders_discs_and_excludes_unrelated_results(transport, monkeypatch):
    payload = {"results": [
        {"kind": "song", "collectionId": 7, "trackName": "Wrong album"},
        {"kind": "song", "collectionId": 42, "trackName": "Disc 2", "discNumber": 2, "trackNumber": 1},
        {"kind": "song", "collectionId": 42, "trackName": "Disc 1", "discNumber": 1, "trackNumber": 2},
        {"wrapperType": "collection", "collectionId": 42},
    ]}
    monkeypatch.setattr("urllib.request.urlopen", lambda *args, **kwargs: Response(json.dumps(payload).encode()))
    tracks = itunes.ITunesProvider(cache_dir="").release_tracks("42")
    assert [(t.title, t.disc, t.position) for t in tracks] == [("Disc 1", 1, 1), ("Disc 2", 2, 2)]


def test_empty_queries_and_invalid_ids_never_send_requests(transport):
    provider = itunes.ITunesProvider(cache_dir="")
    with pytest.raises(ProviderNotFound):
        provider.search_albums(" ", " ")
    with pytest.raises(ProviderNotFound):
        provider.release_tracks("not-an-album")
    assert not transport


@pytest.mark.parametrize("payload", [{"results": []}, {"wrong": "response"}])
def test_no_match_and_malformed_responses_are_distinct(transport, monkeypatch, payload):
    monkeypatch.setattr("urllib.request.urlopen", lambda *args, **kwargs: Response(json.dumps(payload).encode()))
    provider = itunes.ITunesProvider(cache_dir="")
    if "results" in payload:
        assert provider.search_albums("Nobody") == []
    else:
        with pytest.raises(ProviderError, match="unexpected"):
            provider.search_albums("Nobody")


def test_network_failure_is_reported_and_dialog_can_retry(transport, monkeypatch):
    def fail(*args, **kwargs):
        raise urllib.error.URLError("offline")
    monkeypatch.setattr("urllib.request.urlopen", fail)
    dialog = ProviderLookupDialog()
    dialog.artist_edit.setText("Sui Generis")
    dialog.search_button.click()
    wait(dialog)
    assert "Apple iTunes" in dialog.status_label.text()
    assert dialog.search_button.isEnabled()
    dialog.reject()
