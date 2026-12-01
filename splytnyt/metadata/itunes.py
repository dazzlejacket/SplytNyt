"""Free album and song metadata from Apple's public iTunes catalog.

Only text metadata and durations are used; previews and artwork are not fetched.
Catalog editions do not describe vinyl sides or a particular physical pressing.
API documentation: https://performance-partners.apple.com/search-api
"""

from __future__ import annotations

import unicodedata
from typing import Optional

from . import ITUNES, ProviderError, ProviderNotFound, ReleaseCandidate, TrackCandidate
from .base import HttpClient, RateLimiter, default_cache_dir

API_ROOT = "https://itunes.apple.com"
_REQUEST_LIMITER = RateLimiter(3.1)


def _normal(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.casefold())
    return " ".join("".join(c for c in text if not unicodedata.combining(c)).split())


class ITunesProvider:
    name = ITUNES

    def __init__(self, cache_dir: Optional[str] = None, country: str = "US") -> None:
        self.country = country
        self.client = HttpClient(
            ITUNES,
            cache_dir=default_cache_dir() if cache_dir is None else cache_dir,
            min_interval=3.1,
            timeout=12.0,
            max_retries=1,
        )
        self.client.limiter = _REQUEST_LIMITER

    def search_albums(self, artist: str, title: str = "", limit: int = 25) -> list[ReleaseCandidate]:
        term = " ".join(part.strip() for part in (artist, title) if part.strip())
        if not term:
            raise ProviderNotFound("Type an artist or an album title to search for.")
        data = self.client.get_json(
            f"{API_ROOT}/search",
            params={"term": term, "entity": "album", "media": "music",
                    "country": self.country, "limit": max(1, min(200, limit))},
        )
        if not isinstance(data, dict) or not isinstance(data.get("results"), list):
            raise ProviderError("Apple iTunes returned an unexpected album response.")
        results = []
        seen = set()
        for album in data["results"]:
            identifier = str(album.get("collectionId") or "")
            if not identifier or identifier in seen or not album.get("collectionName"):
                continue
            seen.add(identifier)
            year = str(album.get("releaseDate") or "")[:4]
            count = int(album.get("trackCount") or 0)
            results.append(ReleaseCandidate(
                provider=ITUNES, provider_id=identifier,
                title=album["collectionName"], artist=album.get("artistName") or "",
                year=year, track_count=count, format="Digital",
                country=self.country,
                detail=f"Digital catalog · {count} tracks · {self.country}",
            ))
        results.sort(key=lambda item: (
            _normal(item.title) == _normal(title) if title.strip() else False,
            _normal(item.artist) == _normal(artist) if artist.strip() else False,
        ), reverse=True)
        return results

    def release_tracks(self, release_id: str) -> list[TrackCandidate]:
        if not release_id.isascii() or not release_id.isdecimal():
            raise ProviderNotFound("Choose an Apple iTunes album first.")
        data = self.client.get_json(
            f"{API_ROOT}/lookup",
            params={"id": release_id, "entity": "song", "country": self.country, "limit": 200},
        )
        if not isinstance(data, dict) or not isinstance(data.get("results"), list):
            raise ProviderError("Apple iTunes returned an unexpected tracklist response.")
        songs = [item for item in data["results"]
                 if item.get("kind") == "song" and item.get("trackName")
                 and str(item.get("collectionId")) == release_id]
        songs.sort(key=lambda item: (int(item.get("discNumber") or 1), int(item.get("trackNumber") or 0)))
        return [TrackCandidate(
            title=song["trackName"],
            duration_seconds=max(0.0, float(song.get("trackTimeMillis") or 0) / 1000.0),
            position=index, disc=int(song.get("discNumber") or 1),
        ) for index, song in enumerate(songs, start=1)]
