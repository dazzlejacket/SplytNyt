"""Dialogs.

Each dialog is a thin shell over the service layer: it collects choices and
hands them back, and never performs audio work itself.
"""

from __future__ import annotations

import os
from typing import Optional

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from ..core.model import ExportSettings
from ..core.serialize import parse_tracklist
from ..core.units import frames_to_timestamp


class TracklistDialog(QDialog):
    """Paste a tracklist. Works without any network service."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Paste tracklist")
        self.setMinimumSize(620, 480)

        layout = QVBoxLayout(self)

        intro = QLabel(
            "Paste one track per line. A leading number is ignored; a trailing "
            "(4:32) is read as a duration hint."
        )
        intro.setProperty("hint", True)
        intro.setWordWrap(True)
        layout.addWidget(intro)

        self.name_edit = QLineEdit("Pasted tracklist")
        layout.addWidget(self.name_edit)

        self.mode_combo = QComboBox()
        self.mode_combo.addItem("Unknown / smart split", "unknown")
        self.mode_combo.addItem("Concert", "concert")
        self.mode_combo.addItem("Vinyl / cassette", "album")
        self.mode_combo.addItem("Musical theatre", "theater")
        layout.addWidget(self.mode_combo)

        self.text_edit = QPlainTextEdit()
        self.text_edit.setPlaceholderText(
            "1. The Song of the Storm\n2. Another Song (4:32)\n3. - Encore -\n"
        )
        self.text_edit.setTabChangesFocus(True)
        layout.addWidget(self.text_edit)

        self.preview_label = QLabel("")
        self.preview_label.setProperty("hint", True)
        self.preview_label.setWordWrap(True)
        layout.addWidget(self.preview_label)

        self.text_edit.textChanged.connect(self._update_preview)
        self._update_preview()

        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel, Qt.Horizontal, self
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _update_preview(self) -> None:
        items = parse_tracklist(self.text_edit.toPlainText())
        hinted = sum(1 for item in items if item.duration_hint > 0)
        self.preview_label.setText(
            f"{len(items)} entr{'y' if len(items) == 1 else 'ies'} recognised"
            + (f", {hinted} with a duration hint" if hinted else "")
        )

    def values(self) -> tuple[str, str, list]:
        return (
            self.name_edit.text().strip() or "Tracklist",
            self.mode_combo.currentData(),
            parse_tracklist(self.text_edit.toPlainText()),
        )


class ReferenceDialog(QDialog):
    """Choose one of the bundled theatrical reference lists.

    A reference list suggests names and an order. It does not establish a
    timestamp and it does not prove that a number is in the recording, so
    the dialog says so and shows where the list came from.
    """

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Load a reference list")
        self.setMinimumSize(660, 560)

        from ..metadata import references as reference_tools

        self._references = reference_tools.list_references()
        self._worklist = None

        layout = QVBoxLayout(self)

        intro = QLabel(
            "A reference list suggests the names and the order of the musical "
            "numbers of a production. It does not establish any timestamp and "
            "it does not prove that a number is in your recording. You can edit "
            "the list before you use it, and nothing is ever forced to match."
        )
        intro.setProperty("hint", True)
        intro.setWordWrap(True)
        layout.addWidget(intro)

        self.reference_combo = QComboBox()
        for reference in self._references:
            self.reference_combo.addItem(reference.title, reference.reference_id)
        layout.addWidget(self.reference_combo)

        self.version_combo = QComboBox()
        layout.addWidget(self.version_combo)

        self.act_combo = QComboBox()
        self.act_combo.addItem("Every act", None)
        self.act_combo.addItem("Act 1 only", 1)
        self.act_combo.addItem("Act 2 only", 2)
        layout.addWidget(self.act_combo)

        self.sources_view = QTextBrowser()
        self.sources_view.setReadOnly(True)
        layout.addWidget(self.sources_view)

        self.reference_combo.currentIndexChanged.connect(self._refresh)
        self.act_combo.currentIndexChanged.connect(self._refresh)

        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel, Qt.Horizontal, self
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self._refresh()

    # ------------------------------------------------------------------
    def _current(self):
        index = self.reference_combo.currentIndex()
        if index < 0 or index >= len(self._references):
            return None
        return self._references[index]

    def _refresh(self) -> None:
        reference = self._current()
        self.version_combo.blockSignals(True)
        self.version_combo.clear()
        if reference:
            for version in reference.versions:
                self.version_combo.addItem(version.label, version.version_id)
        self.version_combo.blockSignals(False)

        if reference:
            from ..metadata import references as reference_tools

            text = reference_tools.provenance_text(
                reference, self.version_combo.currentData()
            )
            self.sources_view.setPlainText(text)
        else:
            self.sources_view.setPlainText(
                "No reference lists are installed. A pasted tracklist works "
                "without one."
            )

    # ------------------------------------------------------------------
    def worklist(self):
        """The worklist the user asked for, or ``None``."""
        from ..metadata import references as reference_tools

        reference = self._current()
        if reference is None:
            return None
        return reference_tools.build_worklist(
            reference,
            self.version_combo.currentData(),
            self.act_combo.currentData(),
        )


class _CoverArtWorker(QThread):
    """Downloads album cover art from Cover Art Archive off the UI thread."""

    fetched = Signal(str)
    failed = Signal(str)

    def __init__(self, release_id: str, dest_dir: str, parent=None) -> None:
        super().__init__(parent)
        self._release_id = release_id
        self._dest_dir = dest_dir

    def run(self) -> None:
        try:
            from ..metadata.musicbrainz import fetch_cover_art

            path = fetch_cover_art(self._release_id, self._dest_dir)
            self.fetched.emit(path)
        except Exception as exc:
            self.failed.emit(str(exc))


class ExportProgressDialog(QDialog):
    """Clear visual feedback while an export job is running."""

    cancel_requested = Signal()

    def __init__(
        self,
        container: str,
        output_dir: str,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Exporting...")
        self.setModal(False)
        self.setMinimumWidth(440)
        self.setWindowFlag(Qt.WindowCloseButtonHint, False)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)

        self.heading_label = QLabel(f"Exporting {container.upper()} files...")
        self.heading_label.setProperty("heading", True)
        layout.addWidget(self.heading_label)

        self.dest_label = QLabel(output_dir)
        self.dest_label.setProperty("hint", True)
        self.dest_label.setWordWrap(True)
        layout.addWidget(self.dest_label)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        layout.addWidget(self.progress_bar)

        self.status_label = QLabel("Starting export...")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        self.cancel_button = QPushButton("Cancel export")
        self.cancel_button.clicked.connect(self._on_cancel)
        btn_row.addWidget(self.cancel_button)
        layout.addLayout(btn_row)

    def _on_cancel(self) -> None:
        self.cancel_button.setEnabled(False)
        self.cancel_button.setText("Cancelling...")
        self.status_label.setText("Cancelling export...")
        self.cancel_requested.emit()

    def update_progress(self, fraction: float, message: str) -> None:
        pct = int(max(0.0, min(1.0, fraction)) * 100)
        self.progress_bar.setValue(pct)
        if message:
            self.status_label.setText(message)


class ExportDialog(QDialog):
    """Export options.

    The "Measure levels" button runs a background measurement and fills in
    the measured loudness, the measured peak and the proposed gain, including
    the explicit trade-off when a target cannot be met under the ceiling.
    """

    def __init__(
        self,
        settings: ExportSettings,
        parent: Optional[QWidget] = None,
        *,
        recording_mode: str = "",
        musicbrainz_release_id: str = "",
        artwork_cache_dir: str = "",
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Export")
        self.setMinimumWidth(580)
        self._mb_release_id = (musicbrainz_release_id or "").strip()
        self._artwork_cache_dir = artwork_cache_dir
        self._cover_worker: Optional[_CoverArtWorker] = None

        layout = QVBoxLayout(self)
        tabs = QTabWidget()
        layout.addWidget(tabs)

        # ---- files ----------------------------------------------------
        files = QWidget()
        files_layout = QFormLayout(files)
        self._files_layout = files_layout

        dir_row = QHBoxLayout()
        self.dir_edit = QLineEdit(settings.output_dir)
        browse = QPushButton("Browse...")
        browse.clicked.connect(self._choose_directory)
        dir_row.addWidget(self.dir_edit)
        dir_row.addWidget(browse)
        files_layout.addRow("Output folder", dir_row)

        self.template_edit = QLineEdit(settings.filename_template)
        self.template_edit.setToolTip(
            "Available fields: {n} {track} {title} {artist} {album} "
            "{albumartist} {disc} {date} {genre}"
        )
        files_layout.addRow("Filename template", self.template_edit)

        self.container_combo = QComboBox()
        self.container_combo.addItem("FLAC (lossless)", "flac")
        self.container_combo.addItem("WAV (uncompressed)", "wav")
        self.container_combo.addItem("MP3 (lossy)", "mp3")
        self.container_combo.setCurrentIndex(max(0, self.container_combo.findData(settings.container)))
        self.container_combo.currentIndexChanged.connect(self._update_format_state)
        files_layout.addRow("Format", self.container_combo)

        self.mp3_bitrate = QComboBox()
        for rate in (128, 160, 192, 256, 320):
            self.mp3_bitrate.addItem(f"{rate} kbit/s", rate)
        self.mp3_bitrate.setCurrentIndex(max(0, self.mp3_bitrate.findData(settings.mp3_bitrate_kbps)))
        files_layout.addRow("MP3 quality", self.mp3_bitrate)

        self.mode_combo = QComboBox()
        self.mode_combo.addItem("Separate track files", "separate")
        self.mode_combo.addItem("One continuous file + CUE sheet", "continuous")
        self.mode_combo.setCurrentIndex(max(0, self.mode_combo.findData(settings.mode)))
        files_layout.addRow("Layout", self.mode_combo)

        # ---- album artwork --------------------------------------------
        art_container = QWidget()
        art_outer = QHBoxLayout(art_container)
        art_outer.setContentsMargins(0, 0, 0, 0)
        art_outer.setSpacing(8)

        self.artwork_preview = QLabel()
        self.artwork_preview.setFixedSize(44, 44)
        self.artwork_preview.setAlignment(Qt.AlignCenter)
        self.artwork_preview.setStyleSheet(
            "border: 1px solid #555; border-radius: 3px; color: #888; font-size: 10px;"
        )
        self.artwork_preview.setText("No art")
        art_outer.addWidget(self.artwork_preview)

        art_right = QVBoxLayout()
        art_right.setContentsMargins(0, 0, 0, 0)
        art_right.setSpacing(4)
        art_row = QHBoxLayout()
        art_row.setContentsMargins(0, 0, 0, 0)
        self.artwork_edit = QLineEdit(getattr(settings, "artwork_path", "") or "")
        self.artwork_edit.setPlaceholderText("Optional cover image (PNG or JPG)")
        self.artwork_edit.textChanged.connect(self._refresh_artwork_preview)
        art_row.addWidget(self.artwork_edit, 1)

        self.artwork_browse_btn = QPushButton("Choose...")
        self.artwork_browse_btn.clicked.connect(self._choose_artwork)
        art_row.addWidget(self.artwork_browse_btn)

        self.artwork_fetch_btn = QPushButton("Fetch cover")
        self.artwork_fetch_btn.setToolTip(
            "Download front cover art from Cover Art Archive for the matched MusicBrainz release."
        )
        self.artwork_fetch_btn.setVisible(bool(self._mb_release_id))
        self.artwork_fetch_btn.clicked.connect(self._fetch_cover_art)
        art_row.addWidget(self.artwork_fetch_btn)

        self.artwork_clear_btn = QPushButton("Clear")
        self.artwork_clear_btn.clicked.connect(lambda: self.artwork_edit.setText(""))
        art_row.addWidget(self.artwork_clear_btn)
        art_right.addLayout(art_row)

        self.artwork_hint = QLabel("")
        self.artwork_hint.setProperty("hint", True)
        self.artwork_hint.setWordWrap(True)
        art_right.addWidget(self.artwork_hint)

        art_outer.addLayout(art_right, 1)
        files_layout.addRow("Album artwork", art_container)

        # ---- recording-type specific export options -------------------
        self.recording_type_combo = QComboBox()
        self.recording_type_combo.addItem("Album / Vinyl", "album")
        self.recording_type_combo.addItem("Live concert", "concert")
        self.recording_type_combo.addItem("Musical theatre", "theater")
        self.recording_type_combo.addItem("Show all options", "all")
        initial_type = self._initial_recording_type(recording_mode, settings)
        self.recording_type_combo.setCurrentIndex(
            max(0, self.recording_type_combo.findData(initial_type))
        )
        self.recording_type_combo.currentIndexChanged.connect(self._update_recording_type_state)
        files_layout.addRow("Recording type", self.recording_type_combo)

        self.trim_edges_check = QCheckBox("Trim quiet space before/after each side (keeps space between songs)")
        self.trim_edges_check.setChecked(getattr(settings, "trim_quiet_edges", False))
        self.trim_edges_check.setToolTip(
            "For vinyl / tape rips: trims quiet space before the first song and after the last "
            "song of each side (including side-change space), while leaving natural breathing "
            "space between songs on the same side untouched. Every omission is reported."
        )
        files_layout.addRow("", self.trim_edges_check)

        self.section_combo = QComboBox()
        self.section_combo.addItem("Keep applause / banter as its own track", "keep_as_own")
        self.section_combo.addItem("Attach applause / banter to the previous track", "attach_previous")
        self.section_combo.addItem("Attach applause / banter to the next track", "attach_next")
        self.section_combo.addItem("Omit applause / banter from this export", "omit")
        files_layout.addRow("Applause / banter", self.section_combo)

        self.profile_combo = QComboBox()
        self.profile_combo.addItem(
            "Complete performance (keep every section)", "complete"
        )
        self.profile_combo.addItem(
            "Musical numbers only (omit dialogue; report exclusions)", "songs"
        )
        self.profile_combo.setToolTip(
            "Complete export keeps every stretch of the recording. Musical numbers only "
            "writes just the songs and reports every excluded section."
        )
        self.profile_combo.setCurrentIndex(
            max(0, self.profile_combo.findData(getattr(settings, "export_profile", "complete")))
        )
        files_layout.addRow("Theatre export", self.profile_combo)

        self.submarker_check = QCheckBox(
            "Write songs inside medleys as submarkers (submarkers.json)"
        )
        self.submarker_check.setChecked(bool(getattr(settings, "export_submarkers", False)))
        self.submarker_check.setToolTip(
            "A medley is one number that holds several songs. The number keeps "
            "its own title; the songs inside it are written separately."
        )
        files_layout.addRow("", self.submarker_check)

        self.selected_only_check = QCheckBox("Export only the track selected in the table")
        self.selected_only_check.setToolTip(
            "Leave unticked to export the whole project."
        )
        files_layout.addRow("", self.selected_only_check)

        tabs.addTab(files, "Files")

        # ---- levels ---------------------------------------------------
        levels = QWidget()
        levels_layout = QFormLayout(levels)

        self.gain_combo = QComboBox()
        self.gain_combo.addItem("Untouched (no gain applied)", "untouched")
        self.gain_combo.addItem("Shared gain for the whole recording", "shared")
        self.gain_combo.addItem("Loudness normalisation (whole recording)", "loudness")
        self.gain_combo.addItem("Normalise each track separately", "per_track")
        self.gain_combo.setCurrentIndex(max(0, self.gain_combo.findData(settings.gain_mode)))
        self.gain_combo.currentIndexChanged.connect(self._update_level_state)
        levels_layout.addRow("Level handling", self.gain_combo)

        self.shared_gain_spin = QDoubleSpinBox()
        self.shared_gain_spin.setRange(-60.0, 40.0)
        self.shared_gain_spin.setSingleStep(0.5)
        self.shared_gain_spin.setSuffix(" dB")
        self.shared_gain_spin.setValue(settings.shared_gain_db)
        levels_layout.addRow("Shared gain", self.shared_gain_spin)

        self.target_spin = QDoubleSpinBox()
        self.target_spin.setRange(-40.0, -5.0)
        self.target_spin.setSingleStep(0.5)
        self.target_spin.setSuffix(" LUFS")
        self.target_spin.setValue(settings.loudness_target_lufs)
        levels_layout.addRow("Target loudness", self.target_spin)

        self.ceiling_spin = QDoubleSpinBox()
        self.ceiling_spin.setRange(-20.0, 0.0)
        self.ceiling_spin.setSingleStep(0.5)
        self.ceiling_spin.setSuffix(" dBTP")
        self.ceiling_spin.setValue(settings.true_peak_ceiling_dbtp)
        levels_layout.addRow("True-peak ceiling", self.ceiling_spin)

        self.limiter_check = QCheckBox("Allow an explicit limiter to reach the target")
        self.limiter_check.setChecked(settings.allow_limiter)
        self.limiter_check.setToolTip(
            "Off by default. Without this, SplytNyt uses less gain rather than "
            "altering the signal."
        )
        levels_layout.addRow("", self.limiter_check)

        self.replaygain_check = QCheckBox("Write ReplayGain metadata where supported")
        self.replaygain_check.setChecked(settings.replaygain)
        levels_layout.addRow("", self.replaygain_check)

        warning = QLabel(
            "SplytNyt never compresses, limits, denoises or resamples on its own. "
            "Stereo balance is preserved."
        )
        warning.setProperty("hint", True)
        warning.setWordWrap(True)
        levels_layout.addRow("", warning)

        self.measure_button = QPushButton("Measure levels")
        self.measure_button.clicked.connect(self._request_measurement)
        levels_layout.addRow("", self.measure_button)

        self.measure_label = QLabel("Not measured yet.")
        self.measure_label.setWordWrap(True)
        self.measure_label.setTextFormat(Qt.RichText)
        levels_layout.addRow("", self.measure_label)

        tabs.addTab(levels, "Levels")

        # ---- extras ---------------------------------------------------
        extras = QWidget()
        extras_layout = QFormLayout(extras)

        self.tags_check = QCheckBox("Write tags and embedded artwork (title, artist, album, cover)")
        self.tags_check.setChecked(settings.write_tags)
        extras_layout.addRow("", self.tags_check)

        self.cue_check = QCheckBox("Write a CUE sheet")
        self.cue_check.setChecked(settings.include_cue)
        extras_layout.addRow("", self.cue_check)

        self.m3u_check = QCheckBox("Write an M3U playlist")
        self.m3u_check.setChecked(settings.include_m3u)
        extras_layout.addRow("", self.m3u_check)

        self.info_check = QCheckBox("Write the plain-text info file (archival package)")
        self.info_check.setChecked(settings.include_info)
        extras_layout.addRow("", self.info_check)

        self.checksum_check = QCheckBox("Write SHA-256 checksums")
        self.checksum_check.setChecked(settings.include_checksums)
        extras_layout.addRow("", self.checksum_check)

        tabs.addTab(extras, "Extras")

        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel, Qt.Horizontal, self
        )
        buttons.button(QDialogButtonBox.Ok).setText("Export")
        buttons.button(QDialogButtonBox.Ok).setProperty("primary", True)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self._update_format_state()
        self._update_recording_type_state()
        self._update_level_state()
        self._refresh_artwork_preview()

    # ------------------------------------------------------------------
    @staticmethod
    def _initial_recording_type(recording_mode: str, settings: ExportSettings) -> str:
        mode = (recording_mode or "").strip().lower()
        if mode in ("album", "vinyl"):
            return "album"
        if mode == "concert":
            return "concert"
        if mode in ("theater", "theatre", "broadway"):
            return "theater"
        if getattr(settings, "export_submarkers", False) or getattr(settings, "export_profile", "complete") == "songs":
            return "theater"
        return "album"

    def _choose_directory(self) -> None:
        directory = QFileDialog.getExistingDirectory(
            self, "Choose the output folder", self.dir_edit.text()
        )
        if directory:
            self.dir_edit.setText(directory)

    def _choose_artwork(self) -> None:
        start_dir = os.path.dirname(self.artwork_edit.text().strip()) or self.dir_edit.text().strip()
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Choose album artwork",
            start_dir,
            "Images (*.jpg *.jpeg *.png *.webp *.bmp);;All files (*)",
        )
        if path:
            self.artwork_edit.setText(path)

    def _fetch_cover_art(self) -> None:
        if not self._mb_release_id:
            return
        if self._cover_worker is not None and self._cover_worker.isRunning():
            return
        dest_dir = self._artwork_cache_dir or self.dir_edit.text().strip() or os.path.expanduser("~")
        self.artwork_fetch_btn.setEnabled(False)
        self.artwork_fetch_btn.setText("Fetching...")
        self.artwork_hint.setText("Downloading cover art from Cover Art Archive...")
        worker = _CoverArtWorker(self._mb_release_id, dest_dir, self)
        self._cover_worker = worker
        worker.fetched.connect(self._on_cover_fetched)
        worker.failed.connect(self._on_cover_failed)
        worker.start()

    def _on_cover_fetched(self, path: str) -> None:
        self.artwork_fetch_btn.setEnabled(True)
        self.artwork_fetch_btn.setText("Fetch cover")
        self.artwork_edit.setText(path)
        self.artwork_hint.setText("Fetched front cover from Cover Art Archive.")

    def _on_cover_failed(self, message: str) -> None:
        self.artwork_fetch_btn.setEnabled(True)
        self.artwork_fetch_btn.setText("Fetch cover")
        self.artwork_hint.setText(message)

    def _refresh_artwork_preview(self) -> None:
        path = self.artwork_edit.text().strip()
        if path and os.path.isfile(path):
            pix = QPixmap(path)
            if not pix.isNull():
                self.artwork_preview.setPixmap(
                    pix.scaled(42, 42, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                )
            else:
                self.artwork_preview.setPixmap(QPixmap())
                self.artwork_preview.setText("Invalid")
        else:
            self.artwork_preview.setPixmap(QPixmap())
            self.artwork_preview.setText("No art")
        self._update_artwork_hint()

    def _update_artwork_hint(self) -> None:
        path = self.artwork_edit.text().strip()
        container = self.container_combo.currentData()
        if not path:
            self.artwork_hint.setText("")
        elif not os.path.isfile(path):
            self.artwork_hint.setText("Image file not found.")
        elif container in ("flac", "mp3"):
            self.artwork_hint.setText(
                f"Will embed into each {container.upper()} file and save cover image in the output folder."
            )
        else:
            self.artwork_hint.setText(
                "WAV does not embed cover art; image will be saved alongside exported files."
            )

    def _update_format_state(self) -> None:
        container = self.container_combo.currentData()
        self._files_layout.setRowVisible(self.mp3_bitrate, container == "mp3")
        self._update_artwork_hint()

    def _update_recording_type_state(self) -> None:
        rec_type = self.recording_type_combo.currentData()
        show_all = rec_type == "all"
        self._files_layout.setRowVisible(
            self.trim_edges_check, show_all or rec_type == "album"
        )
        self._files_layout.setRowVisible(
            self.section_combo, show_all or rec_type == "concert"
        )
        self._files_layout.setRowVisible(
            self.profile_combo, show_all or rec_type == "theater"
        )
        self._files_layout.setRowVisible(
            self.submarker_check, show_all or rec_type == "theater"
        )

    def _update_level_state(self) -> None:
        mode = self.gain_combo.currentData()
        enabled = mode in ("shared", "loudness", "per_track")
        self.ceiling_spin.setEnabled(enabled)
        self.limiter_check.setEnabled(enabled)
        self.shared_gain_spin.setEnabled(mode == "shared")
        self.target_spin.setEnabled(mode in ("loudness", "per_track"))

    def _request_measurement(self) -> None:
        parent = self.parent()
        if parent is not None and hasattr(parent, "measure_for_dialog"):
            parent.measure_for_dialog(self)
        else:
            self.measure_label.setText("Measurement is not available in this context.")

    def set_measurement(self, text: str) -> None:
        self.measure_label.setText(text)

    def values(self) -> ExportSettings:
        settings = ExportSettings()
        settings.output_dir = self.dir_edit.text().strip()
        settings.filename_template = self.template_edit.text().strip() or "{n:02d} {title}"
        settings.container = self.container_combo.currentData()
        settings.mode = self.mode_combo.currentData()
        settings.artwork_path = self.artwork_edit.text().strip()
        settings.gain_mode = self.gain_combo.currentData()
        settings.shared_gain_db = self.shared_gain_spin.value()
        settings.loudness_target_lufs = self.target_spin.value()
        settings.true_peak_ceiling_dbtp = self.ceiling_spin.value()
        settings.allow_limiter = self.limiter_check.isChecked()
        settings.replaygain = self.replaygain_check.isChecked()
        rec_type = self.recording_type_combo.currentData()
        settings.trim_quiet_edges = (
            self.trim_edges_check.isChecked()
            if rec_type in ("album", "all")
            else False
        )
        settings.mp3_bitrate_kbps = self.mp3_bitrate.currentData()
        settings.write_tags = self.tags_check.isChecked()
        settings.include_cue = self.cue_check.isChecked()
        settings.include_m3u = self.m3u_check.isChecked()
        settings.include_info = self.info_check.isChecked()
        settings.include_checksums = self.checksum_check.isChecked()
        settings.export_profile = (
            self.profile_combo.currentData()
            if rec_type in ("theater", "all")
            else "complete"
        )
        settings.export_submarkers = (
            self.submarker_check.isChecked()
            if rec_type in ("theater", "all")
            else False
        )
        return settings

    def section_policy(self) -> str:
        if self.recording_type_combo.currentData() in ("concert", "all"):
            return self.section_combo.currentData()
        return "keep_as_own"


class MetadataDialog(QDialog):
    """Project-level metadata and the live performance fields."""

    FIELDS = [
        ("title", "Title", "album", "Album"),
        ("artist", "Artist", "album_artist", "Album artist"),
        ("album", "Album", "composer", "Composer"),
        ("genre", "Genre", "publisher", "Publisher"),
        ("date", "Date", "conductor", "Conductor"),
        ("comments", "Comments", "performer", "Performer"),
        ("performance_date", "Performance date", "venue", "Venue"),
        ("city", "City", "country", "Country"),
        ("tour", "Tour", "source_notes", "Source notes"),
        ("equipment", "Equipment", "lineage", "Lineage"),
        ("production", "Production", "act", "Act"),
        ("song", "Song", "identifier", "Identifier"),
    ]

    def __init__(self, metadata, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Project metadata")
        self.setMinimumWidth(520)

        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.edits: dict[str, QLineEdit] = {}
        for left, left_label, right, right_label in self.FIELDS:
            left_edit = QLineEdit(str(getattr(metadata, left, "") or ""))
            right_edit = QLineEdit(str(getattr(metadata, right, "") or ""))
            self.edits[left] = left_edit
            self.edits[right] = right_edit
            row = QHBoxLayout()
            row.addWidget(left_edit)
            row.addWidget(right_edit)
            form.addRow(f"{left_label} / {right_label}", row)
        layout.addWidget(form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel, Qt.Horizontal, self
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def values(self) -> dict:
        return {key: edit.text().strip() for key, edit in self.edits.items()}


class ShortcutsDialog(QDialog):
    """The keyboard reference."""

    SHORTCUTS = [
        ("Space", "Play / pause"),
        ("Left / Right", "Previous / next boundary"),
        ("Enter", "Preview the boundary at the cursor"),
        ("S", "Split at the cursor"),
        ("M", "Merge with the previous track"),
        ("Backspace", "Remove the track at the cursor (audio is kept)"),
        ("[ / ]", "Nudge the boundary by 10 ms"),
        ("Shift+[ / Shift+]", "Nudge the boundary by 1 second"),
        ("L", "Lock or unlock the selected track"),
        ("A", "Accept all suggestions (locked tracks are untouched)"),
        ("Ctrl+Z", "Undo"),
        ("Ctrl+Shift+Z", "Redo"),
        ("Ctrl+wheel", "Zoom in / out at the pointer"),
        ("0", "Zoom to fit"),
        ("F", "Zoom to the selected track"),
    ]

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Keyboard shortcuts")
        layout = QVBoxLayout(self)
        browser = QTextBrowser()
        rows = "".join(
            f"<tr><td><b>{key}</b></td><td>{description}</td></tr>"
            for key, description in self.SHORTCUTS
        )
        browser.setHtml(
            f"<table cellpadding='4'>{rows}</table>"
            "<p><i>Arrow keys move to the previous / next boundary.</i></p>"
        )
        layout.addWidget(browser)
        buttons = QDialogButtonBox(QDialogButtonBox.Close, Qt.Horizontal, self)
        buttons.rejected.connect(self.reject)
        buttons.accepted.connect(self.accept)
        layout.addWidget(buttons)


class AboutDialog(QDialog):
    """About box with the third-party notices."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("About SplytNyt")
        self.setMinimumSize(560, 420)
        layout = QVBoxLayout(self)
        browser = QTextBrowser()
        browser.setHtml(
            """
            <h2>SplytNyt</h2>
            <p>Local-first splitting and tagging of long audio recordings.<br>
            The working title is provisional.</p>
            <h3>What this build does</h3>
            <ul>
              <li>Import audio into one ordered timeline</li>
              <li>Zoomable waveform with draggable boundaries</li>
              <li>Sample-accurate playback and boundary preview</li>
              <li>Adaptive boundary suggestions with stated evidence</li>
              <li>Tracklist alignment</li>
              <li>Non-destructive export to FLAC, WAV and MP3</li>
            </ul>
            <h3>Privacy</h3>
            <p>Processing is local. Nothing is uploaded. No account is required.</p>
            <h3>Third-party components</h3>
            <ul>
              <li>Qt for Python (PySide6) - LGPL v3</li>
              <li>libsndfile via python-soundfile - LGPL v2.1</li>
              <li>LAME via lameenc - LGPL v2.1</li>
              <li>NumPy and SciPy - BSD 3-Clause</li>
              <li>PortAudio via sounddevice - MIT</li>
            </ul>
            <p><i>Model weights, if optional models are enabled later, are downloaded
            on request and their size is shown before the download starts.</i></p>
            """
        )
        layout.addWidget(browser)
        buttons = QDialogButtonBox(QDialogButtonBox.Close, Qt.Horizontal, self)
        buttons.rejected.connect(self.reject)
        buttons.accepted.connect(self.accept)
        layout.addWidget(buttons)


class RefinePreviewDialog(QDialog):
    """Show where the existing boundaries would move before they move.

    Refining is never silent: the proposal is shown first, every move can be
    unticked, and the whole set is one undoable step.
    """

    def __init__(self, proposals, sample_rate: int = 44100,
                 parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Refine boundaries")
        self.setMinimumSize(640, 420)
        self._proposals = list(proposals)
        self._sample_rate = sample_rate or 44100

        layout = QVBoxLayout(self)

        heading = QLabel("These cuts would move")
        heading.setProperty("heading", True)
        layout.addWidget(heading)

        note = QLabel(
            "Nothing has changed yet. Untick a move to leave that cut where it "
            "is. Locked tracks are never moved."
        )
        note.setProperty("hint", True)
        note.setWordWrap(True)
        layout.addWidget(note)

        from PySide6.QtWidgets import QTableWidget, QTableWidgetItem

        self.table = QTableWidget(len(self._proposals), 4)
        self.table.setHorizontalHeaderLabels(["Move", "From", "To", "Why"])
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, self.table.horizontalHeader().Fixed)
        header.setSectionResizeMode(1, self.table.horizontalHeader().Fixed)
        header.setSectionResizeMode(2, self.table.horizontalHeader().Fixed)
        header.setSectionResizeMode(3, self.table.horizontalHeader().Stretch)
        self.table.setColumnWidth(0, 60)
        self.table.setColumnWidth(1, 100)
        self.table.setColumnWidth(2, 100)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)

        self._checks: list[QCheckBox] = []
        for row, proposal in enumerate(self._proposals):
            self.table.setRowCount(row + 1)
            check = QCheckBox("")
            check.setChecked(True)
            self._checks.append(check)
            self.table.setCellWidget(row, 0, check)
            self.table.setItem(row, 1, QTableWidgetItem(
                frames_to_timestamp(proposal.old_frame, self._sample_rate)))
            self.table.setItem(row, 2, QTableWidgetItem(
                frames_to_timestamp(proposal.new_frame, self._sample_rate)))
            self.table.setItem(row, 3, QTableWidgetItem(proposal.reason))
        layout.addWidget(self.table, 1)

        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel, Qt.Horizontal, self
        )
        buttons.button(QDialogButtonBox.Ok).setText("Move these cuts")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def selected_proposals(self) -> list:
        """The proposals the user kept."""
        return [
            proposal
            for proposal, check in zip(self._proposals, self._checks)
            if check.isChecked()
        ]


class SourcesDialog(QDialog):
    """List the imported sources and let the user set the gap between them."""

    def __init__(self, project, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Source files")
        self.setMinimumSize(620, 340)
        layout = QVBoxLayout(self)

        from PySide6.QtWidgets import QTableWidget, QTableWidgetItem

        self.table = QTableWidget(len(project.sources), 5)
        self.table.setHorizontalHeaderLabels(
            ["File", "Format", "Sample rate", "Channels", "Gap before (s)"]
        )
        self.table.horizontalHeader().setStretchLastSection(False)
        self.table.horizontalHeader().setSectionResizeMode(0, self.table.horizontalHeader().Stretch)
        self.table.setEditTriggers(QTableWidget.DoubleClicked | QTableWidget.EditKeyPressed)
        self.table.verticalHeader().setVisible(False)

        self._gaps: list[QDoubleSpinBox] = []
        for row, source in enumerate(project.sources):
            self.table.setItem(row, 0, QTableWidgetItem(os.path.basename(source.path)))
            self.table.setItem(row, 1, QTableWidgetItem(source.original_format))
            self.table.setItem(row, 2, QTableWidgetItem(f"{source.sample_rate} Hz"))
            self.table.setItem(row, 3, QTableWidgetItem(str(source.channels)))
            if row == 0:
                self.table.setItem(row, 4, QTableWidgetItem("-"))
                continue
            spin = QDoubleSpinBox()
            spin.setRange(-600.0, 600.0)
            spin.setDecimals(3)
            spin.setSingleStep(0.1)
            spin.setSuffix(" s")
            spin.setValue(source.gap_frames / (project.sample_rate() or 44100))
            spin.setToolTip(
                "Positive values insert silence between the files; negative values "
                "make them overlap. Both are preserved exactly."
            )
            self._gaps.append(spin)
            self.table.setCellWidget(row, 4, spin)
        layout.addWidget(self.table)

        note = QLabel(
            "Gaps and overlaps between source files are preserved. They are never "
            "removed silently."
        )
        note.setProperty("hint", True)
        note.setWordWrap(True)
        layout.addWidget(note)

        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel, Qt.Horizontal, self
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def gap_values(self) -> list[float]:
        return [spin.value() for spin in self._gaps]
