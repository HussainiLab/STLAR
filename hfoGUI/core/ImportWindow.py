"""Window behind 'Import Other Format': Intan, SpikeGLX (Neuropixels), Open Ephys and NWB recordings -> Axona sessions.

The work is done in importer.py; this file only collects the choices and runs it in a thread."""
import os
import re

from pyqtgraph.Qt import QtCore, QtWidgets

from core import importer
from core.GUI_Utils import background, center

NO_POSITION, FROM_NWB = 'No position', 'Position stored in the NWB file'
CHOOSE_FILE = 'Text file: timestamp, x, y'
POSITION_HELP = ("Text file (.csv, .txt) with three columns:\n\n"
                 "    timestamp,x,y\n    0.00,12.4,30.1\n    0.02,12.5,30.3\n\n"
                 "timestamp: seconds from the start of the recording\n"
                 "x, y: cm, with y pointing up (other units: choose them here, or name the columns x_mm, y_mm ...)\n"
                 "Leave x and y empty where the animal was not found.")


class Task(QtCore.QThread):
    """Runs one function; signals its result, or a message the user can act on."""
    done = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)
    progress = QtCore.pyqtSignal(int, str)

    def __init__(self, function, parent=None):
        super().__init__(parent)
        self.function = function

    def run(self):
        try:
            result = self.function(self)
        except importer.ImportCancelled:
            self.failed.emit('')
        except (importer.ImportFailed, OSError) as exc:
            self.failed.emit(str(exc))
        except Exception as exc:                          # an exception leaving run() would close the program
            import traceback
            traceback.print_exc()
            self.failed.emit(f'{type(exc).__name__}: {exc}')
        else:
            self.done.emit(result)


class ImportWindow(QtWidgets.QWidget):

    def __init__(self, open_session):
        super().__init__()
        background(self)
        self.setWindowTitle('Import Other Format')
        self.open_session = open_session                  # called with the .set file of a new session
        self.recording, self.task, self.path = None, None, ''
        self._cancel = False

        layout = QtWidgets.QVBoxLayout(self)
        intro = QtWidgets.QLabel('Writes a recording of another system as files that STLAR opens like an Axona session. '
                                 'The recording itself is only read.')
        intro.setWordWrap(True)
        layout.addWidget(intro)

        # 1. recording
        box, form = self._box('1. Recording', layout)
        self.path_edit = QtWidgets.QLineEdit()
        self.path_edit.setReadOnly(True)
        self.path_edit.setPlaceholderText('Intan (.rhd, .rhs), Neuropixels (SpikeGLX), Open Ephys (binary) or NWB')
        self.file_btn, self.folder_btn = QtWidgets.QPushButton('Choose file'), QtWidgets.QPushButton('Choose folder')
        self.folder_btn.setToolTip('For a SpikeGLX or Open Ephys recording, or an Intan session that is split over many files')
        self.file_btn.clicked.connect(self.choose_file)
        self.folder_btn.clicked.connect(self.choose_folder)
        form.addLayout(self._row(self.path_edit, self.file_btn, self.folder_btn))
        self.stream_label, self.stream_box = QtWidgets.QLabel('Stream:'), QtWidgets.QComboBox()
        self.stream_box.activated.connect(lambda: self.load(self.path, self.stream_box.currentText()))
        form.addLayout(self._row(self.stream_label, self.stream_box))
        self.info = QtWidgets.QLabel('')
        self.info.setWordWrap(True)
        form.addWidget(self.info)

        # 2. channels
        box, form = self._box('2. Channels', layout, stretch=1)
        self.channels = QtWidgets.QTreeWidget()
        self.channels.setHeaderLabels(['Channel', 'Depth (µm)'])
        self.channels.itemChanged.connect(self._update_count)
        form.addWidget(self.channels)
        self.all_btn, self.none_btn = QtWidgets.QPushButton('Select all'), QtWidgets.QPushButton('Select none')
        self.all_btn.clicked.connect(lambda: self._check_all(True))
        self.none_btn.clicked.connect(lambda: self._check_all(False))
        self.every = QtWidgets.QSpinBox()
        self.every.setRange(2, 100)
        self.every.setValue(20)
        self.every_btn = QtWidgets.QPushButton('Select every')
        self.every_btn.setToolTip('For probes with hundreds of channels: neighbours carry almost the same LFP')
        self.every_btn.clicked.connect(self._check_every)
        self.count = QtWidgets.QLabel('')
        form.addLayout(self._row(self.all_btn, self.none_btn, self.every_btn, self.every, QtWidgets.QLabel('th channel'),
                                 None, self.count))
        self.split = QtWidgets.QCheckBox('Separate session for each port / shank (two animals recorded together)')
        form.addWidget(self.split)

        # 3. position
        box, form = self._box('3. Position (optional)', layout)
        self.position_box = QtWidgets.QComboBox()
        self.position_box.addItems([NO_POSITION, CHOOSE_FILE])
        self.position_box.setToolTip(POSITION_HELP)
        self.position_box.activated.connect(self._position_chosen)
        self.position_edit = QtWidgets.QLineEdit()
        self.position_edit.setReadOnly(True)
        self.position_edit.setPlaceholderText('Three columns: seconds, x, y')
        self.position_edit.setToolTip(POSITION_HELP)
        self.position_btn = QtWidgets.QPushButton('Choose')
        self.position_btn.clicked.connect(self.choose_position)
        form.addLayout(self._row(self.position_box, self.position_edit, self.position_btn))
        self.unit_box = QtWidgets.QComboBox()
        self.unit_box.addItems(['from the file, else cm', 'cm', 'm', 'mm', 'pixels'])
        self.ppm_edit = QtWidgets.QLineEdit()
        self.ppm_edit.setPlaceholderText('PPM')
        self.ppm_edit.setToolTip('Pixels per metre of the camera (only for positions in pixels)')
        self.y_box = QtWidgets.QComboBox()
        self.y_box.addItems(['y points up', 'y points down (camera image)'])
        self.unit_box.currentIndexChanged.connect(self._unit_changed)
        self.unit_label = QtWidgets.QLabel('Unit of x and y:')
        form.addLayout(self._row(self.unit_label, self.unit_box, self.ppm_edit, self.y_box, None))

        # 4. output
        box, form = self._box('4. Save as', layout)
        self.out_edit, self.name_edit = QtWidgets.QLineEdit(), QtWidgets.QLineEdit()
        self.out_btn = QtWidgets.QPushButton('Choose folder')
        self.out_btn.clicked.connect(self.choose_output)
        form.addLayout(self._row(QtWidgets.QLabel('Folder:'), self.out_edit, self.out_btn))
        self.start_edit, self.stop_edit = QtWidgets.QLineEdit(), QtWidgets.QLineEdit()
        self.start_edit.setPlaceholderText('start')
        self.stop_edit.setPlaceholderText('end')
        for edit in (self.start_edit, self.stop_edit, self.ppm_edit):
            edit.setMaximumWidth(80)
        form.addLayout(self._row(QtWidgets.QLabel('Session name:'), self.name_edit, QtWidgets.QLabel('Only minutes'),
                                 self.start_edit, QtWidgets.QLabel('to'), self.stop_edit))

        self.bar = QtWidgets.QProgressBar()
        self.bar.setTextVisible(True)
        layout.addWidget(self.bar)
        self.log = QtWidgets.QTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(110)
        layout.addWidget(self.log)
        self.import_btn, self.back_btn = QtWidgets.QPushButton('Import'), QtWidgets.QPushButton('Back')
        self.open_btn = QtWidgets.QPushButton('Open in STLAR')
        self.import_btn.clicked.connect(self.start_or_cancel)
        self.open_btn.clicked.connect(self.open_first)
        layout.addLayout(self._row(self.import_btn, self.open_btn, self.back_btn))
        self.results = []
        self._show_recording(None)
        self._position_chosen()
        self._enable()
        self.resize(760, 860)
        center(self)

    # ---------------------------------------------------------------------------------------- small helpers
    @staticmethod
    def _box(title, layout, stretch=0):
        box = QtWidgets.QGroupBox(title)
        inner = QtWidgets.QVBoxLayout(box)
        layout.addWidget(box, stretch)
        return box, inner

    @staticmethod
    def _row(*widgets):
        row = QtWidgets.QHBoxLayout()
        for w in widgets:
            row.addStretch(1) if w is None else row.addWidget(w)
        return row

    def _run(self, function, done):
        self.task = Task(function, self)
        self.task.done.connect(done)
        self.task.failed.connect(self._failed)
        self.task.progress.connect(self._progress)
        self.task.finished.connect(self._enable)
        self.task.start()
        self._enable()

    def _busy(self):
        return self.task is not None and self.task.isRunning()

    def _enable(self):
        busy = self._busy()
        importing = busy and self.import_btn.text() == 'Cancel'
        for w in self.findChildren(QtWidgets.QGroupBox):
            w.setEnabled(not busy)
        self.import_btn.setEnabled(importing or (not busy and self.recording is not None))
        if not busy:
            self.import_btn.setText('Import')
        self.open_btn.setEnabled(not busy and bool(self.results))

    def _progress(self, percent, text):
        self.bar.setValue(percent)
        self.bar.setFormat(f'{text}  %p%')

    def _failed(self, message):
        self.bar.setValue(0)
        self.bar.setFormat('')
        if message:
            self.log.append(f'Not imported: {message}')
            QtWidgets.QMessageBox.warning(self, 'Import', message)
        else:
            self.log.append('Cancelled. Nothing was kept.')

    # ----------------------------------------------------------------------------------------- 1. recording
    def choose_file(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, 'Choose a recording', os.path.dirname(self.path),
            'Recordings (*.rhd *.rhs *.nwb *.bin *.meta *.oebin);;All files (*)')
        if path:
            self.load(path)

    def choose_folder(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, 'Choose the folder of a recording', os.path.dirname(self.path))
        if path:
            self.load(path)

    def load(self, path, stream=None):
        """Read what is in the recording (the packages behind it can take seconds to load, hence the thread)."""
        if self._busy():
            return
        new = path != self.path
        self.path = path
        self.path_edit.setText(path)
        self._show_recording(None)
        self.info.setText('Reading ...')

        def read(_task):
            return importer.streams(path), importer.open_recording(path, stream)

        def show(result):
            names, recording = result
            self.stream_box.clear()
            self.stream_box.addItems(names)
            self.stream_box.setCurrentIndex(max(0, self.stream_box.findText(recording.stream or '')))
            self._show_recording(recording)
            if new:                                       # nothing of the previous recording may stay selected
                self.results = []
                beside = importer.position_beside(path)
                self.position_edit.setText(str(beside or ''))
                self.position_box.setCurrentText(CHOOSE_FILE if beside else FROM_NWB if recording.position else NO_POSITION)
                self.unit_box.setCurrentIndex(0)
                self._position_chosen()
                self.split.setChecked(False)
                self.name_edit.setText(importer.default_name(path))
                self.out_edit.setText(os.path.join(os.path.dirname(os.path.abspath(path)), 'STLAR_import'))
                self.start_edit.clear()
                self.stop_edit.clear()
        self._run(read, show)

    def _show_recording(self, recording):
        self.recording = recording
        for w in (self.stream_label, self.stream_box):
            w.setVisible(recording is not None and self.stream_box.count() > 1)
        self.channels.blockSignals(True)
        self.channels.clear()
        stored = self.position_box.findText(FROM_NWB)
        if recording is None:
            self.info.setText('')
            if stored >= 0:
                self.position_box.removeItem(stored)
        else:
            depths = getattr(recording, 'depths', None)
            many = len(recording.channels) > 32
            items = {}
            for i, (name, group) in enumerate(zip(recording.channels, recording.groups)):
                if group not in items:
                    items[group] = QtWidgets.QTreeWidgetItem(self.channels, [group])
                    items[group].setFlags(items[group].flags() | QtCore.Qt.ItemIsAutoTristate | QtCore.Qt.ItemIsUserCheckable)
                item = QtWidgets.QTreeWidgetItem(items[group], [name, f'{depths[i]:g}' if depths else ''])
                item.setData(0, QtCore.Qt.UserRole, i)
                item.setCheckState(0, QtCore.Qt.Unchecked if many else QtCore.Qt.Checked)
            self.channels.expandAll()
            self.channels.setColumnHidden(1, not depths)
            self.channels.resizeColumnToContents(0)
            self.split.setVisible(len(items) > 1)
            text = [f'{importer.SYSTEM_NAMES[recording.system]}, {len(recording.channels)} channels, {recording.fs:g} Hz, '
                    f'{recording.duration_s / 60:.1f} min' + (f', {recording.date:%d %b %Y %H:%M}' if recording.date else '')]
            if len(recording.parts) > 1:
                text.append(f'The recording was interrupted. Its {len(recording.parts)} parts become separate sessions: ' +
                            ', '.join(f'{p.start_s / 60:.1f}-{(p.start_s + p.n_samples / recording.fs) / 60:.1f} min'
                                      for p in recording.parts[:8]) + (' ...' if len(recording.parts) > 8 else '') +
                            f'. Parts under {importer.MIN_PART_S} s are left out.')
            if recording.max_frequency < importer.BAND_EDGE_HZ:
                text.append(f'It holds nothing above {recording.max_frequency:.0f} Hz.')
            self.info.setText('\n'.join(text + recording.notes))
            if recording.position is not None and stored < 0:
                self.position_box.insertItem(0, FROM_NWB)
                self.position_box.setCurrentIndex(0)
            elif recording.position is None and stored >= 0:
                self.position_box.removeItem(stored)
            self._position_chosen()
        self.channels.blockSignals(False)
        if recording is None:
            self.split.setVisible(False)
        self._update_count()

    # ------------------------------------------------------------------------------------------ 2. channels
    def _items(self):
        for g in range(self.channels.topLevelItemCount()):
            group = self.channels.topLevelItem(g)
            for i in range(group.childCount()):
                yield group.child(i)

    def selected_channels(self):
        return [item.data(0, QtCore.Qt.UserRole) for item in self._items() if item.checkState(0) == QtCore.Qt.Checked]

    def _check(self, wanted):
        self.channels.blockSignals(True)
        for item in self._items():
            item.setCheckState(0, QtCore.Qt.Checked if wanted(item) else QtCore.Qt.Unchecked)
        self.channels.blockSignals(False)
        self.channels.viewport().update()
        self._update_count()

    def _check_all(self, on):
        self._check(lambda _item: on)

    def _check_every(self):
        step = self.every.value()
        self._check(lambda item: item.parent().indexOfChild(item) % step == 0)

    def _update_count(self, *_):
        n = len(self.selected_channels()) if self.recording is not None else 0
        size = ''
        if n:
            gb = n * self.recording.duration_s * (2 * importer.EGF_FS + importer.EEG_FS) / 1e9
            size = f', about {gb:.1f} GB' if gb >= 0.1 else f', about {max(1, round(1000 * gb))} MB'
        self.count.setText(f'{n} selected{size}' if self.recording is not None else '')

    # ------------------------------------------------------------------------------------------ 3. position
    def _position_chosen(self, *_):
        from_file = self.position_box.currentText() == CHOOSE_FILE
        for w in (self.position_edit, self.position_btn, self.unit_label, self.unit_box, self.y_box):
            w.setVisible(from_file)
        self.ppm_edit.setVisible(from_file and self.unit_box.currentText() == 'pixels')

    def _unit_changed(self, *_):
        pixels = self.unit_box.currentText() == 'pixels'
        self.ppm_edit.setVisible(pixels)
        self.y_box.setCurrentIndex(1 if pixels else 0)     # camera images count y downwards

    def choose_position(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, 'Choose the position file', os.path.dirname(
            self.position_edit.text() or self.path), 'Text files (*.csv *.txt *.tsv);;All files (*)')
        if path:
            self.position_edit.setText(path)

    def _read_position(self):
        """The arguments for read_position, or None."""
        if self.position_box.currentText() != CHOOSE_FILE:
            return None
        if not self.position_edit.text():
            raise importer.ImportFailed('Choose the position file, or set the position to "No position".')
        unit = self.unit_box.currentText()
        ppm = self._number(self.ppm_edit, 'PPM') if unit == 'pixels' else None
        return dict(path=self.position_edit.text(), unit={'pixels': 'px'}.get(unit, unit if unit in importer.UNIT_CM else None),
                    ppm=ppm, y_down=self.y_box.currentIndex() == 1)

    @staticmethod
    def _number(edit, what, default=None):
        text = edit.text().strip().replace(',', '.')
        if not text:
            return default
        try:
            value = float(text)
        except ValueError:
            value = -1
        if not 0 <= value < float('inf'):
            raise importer.ImportFailed(f"{what}: '{edit.text()}' is not a number.")
        return value

    # -------------------------------------------------------------------------------------------- 4. import
    def choose_output(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, 'Folder for the imported session', self.out_edit.text())
        if path:
            self.out_edit.setText(path)

    def start_or_cancel(self):
        if self._busy():
            self._cancel = True
            self.import_btn.setEnabled(False)
            return
        try:
            channels = self.selected_channels()
            if not channels:
                raise importer.ImportFailed('Choose at least one channel.')
            name, out_dir = self.name_edit.text().strip(), self.out_edit.text().strip()
            if not name or re.search(r'[\\/:*?"<>|]', name) or not out_dir:
                raise importer.ImportFailed('Type a folder and a session name (without \\ / : * ? " < > |).')
            position = self._read_position()
            start = 60 * self._number(self.start_edit, 'Only minutes', 0.0)
            stop = self._number(self.stop_edit, 'Only minutes')
            stop = None if stop is None else 60 * stop
        except importer.ImportFailed as exc:
            QtWidgets.QMessageBox.warning(self, 'Import', str(exc))
            return
        recording = self.recording
        use_stored = self.position_box.currentText() == FROM_NWB
        split = self.split.isVisible() and self.split.isChecked()
        self._cancel, self.results = False, []

        def work(task):
            where = importer.read_position(**position) if position else (recording.position if use_stored else False)
            return importer.convert(recording, out_dir, name, channels, where, start, stop, split,
                                    progress=lambda done, text: task.progress.emit(int(100 * done), text),
                                    cancelled=lambda: self._cancel)
        self.log.append(f'Importing {self.path} ...')
        self.import_btn.setText('Cancel')
        self._run(work, self._imported)

    def _imported(self, results):
        self.results = results
        self._progress(100, 'Done')
        for r in results:
            self.log.append(f"Saved {r['set']} ({len(r['channels'])} channels, {r['duration_s'] / 60:.1f} min)")
            for note in r['notes']:
                self.log.append(f'   Note: {note}.')

    def open_first(self):
        self.open_session(self.results[0]['set'])

    def closeEvent(self, event):
        self._cancel = True
        if self._busy():
            self.task.wait(10000)
        super().closeEvent(event)
