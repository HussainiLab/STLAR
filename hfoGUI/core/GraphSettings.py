from core.GUI_Utils import Worker, find_consec, background, Communicate, screen_share
from core.Tint_Matlab import ReadEEG, get_setfile_parameter, find_unit, detect_peaks, bits2uV, getspikes, \
    TintException, getpos, resolve_ppm, remBadTrack, speed2D, centerBox
import os, time, json, functools
from scipy.signal import hilbert
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
import matplotlib.pyplot as plt
import core.filtering as filt
import scipy
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets

# Import Signal and Slot from the Qt backend
try:
    from PyQt5.QtCore import pyqtSignal, pyqtSlot, QObject
except ImportError:
    try:
        from PyQt6.QtCore import pyqtSignal, pyqtSlot, QObject
    except ImportError:
        from PySide6.QtCore import Signal as pyqtSignal, Slot as pyqtSlot, QObject

import numpy as np
from scipy import signal



def parse_ppm(text):
    """(PPM or None, error or None) of a 'PPM (pixels/meter)' entry; blank / 'N/A' -> None = .pos header value."""
    text = str(text or '').strip()
    if text in ('', 'N/A'):
        return None, None
    try:
        value = float(text)
    except ValueError:
        value = np.nan
    if not np.isfinite(value) or value <= 0:
        return None, f"PPM '{text}' is not a positive number. Leave it blank to use the .pos header value."
    return value, None


class update_plots_signal(QObject):
    mysignal = pyqtSignal(str, object, object, dict)
    # could have combined these two into a single signal... but who has time for that?
    mouse_signal = pyqtSignal(str)
    lr_signal = pyqtSignal(str)


class customProgress_signal(QObject):
    start_signal = pyqtSignal(str)
    mysignal = pyqtSignal(str, dict)
    close_signal = pyqtSignal(str)


class GraphSettingsWindows(QtWidgets.QWidget):
    """This is going to be the QWidget class that will be the popup window if the user
    decides they want to add a Graph, this will handle all graphing on the main QWidget as well"""

    def __init__(self, main):
        super(GraphSettingsWindows, self).__init__()
        background(self)
        width, height = screen_share(self, 1 / 4.2, 2 / 3)

        self.newData = update_plots_signal()
        self.newData.mysignal.connect(self.update_plots)
        self.newData.mouse_signal.connect(self.mouse_slot)

        self.progress_signal = customProgress_signal()
        self.progress_signal.start_signal.connect(lambda x: self.Progress('start'))
        self.progress_signal.mysignal.connect(self.update_progress)
        self.progress_signal.close_signal.connect(lambda x: self.Progress('stop'))

        self.ActiveSourceSignal = Communicate()
        self.RePlotTFSignal = Communicate()

        self.profile_filename = os.path.join(main.SETTINGS_DIR, 'profiles.json')

        self.mainWindow = main

        self.initialize_attributes()

        self.newData.lr_signal.connect(self.mainWindow.create_lr)

        self.mainWindow.vb.mouseDragEvent = self.drag  # overriding the drag event

        self.proxy_mouse_signal = pg.SignalProxy(
            self.mainWindow.graphics_window.scene().sigMouseClicked, rateLimit=60, slot=self.mousePress,
        )

        self.setWindowTitle("STLAR - Graph Settings Window")  # sets the title of the window

        main_location = main.frameGeometry().getCoords()

        left, top = main_location[2] - 1.5 * main_location[-1] - 45, main_location[1] + 30
        self.setGeometry(round(left), round(top), width, height)

        self.FilterResponse = plt.figure(figsize=(3, 3))
        self.FilterResponseCanvas = FigureCanvas(self.FilterResponse)
        self.FilterResponseAxis = self.FilterResponse.add_axes([0.1, 0.2, 0.85, 0.75], frameon=False)

        FilterResponseLabel = QtWidgets.QLabel('Filter Response:')
        FilterResponse = QtWidgets.QVBoxLayout()

        for filter_widget in [FilterResponseLabel, self.FilterResponseCanvas]:
            FilterResponse.addWidget(filter_widget)

        # --------- widgets ---------------------

        self.graphs = QtWidgets.QTreeWidget()
        self.graphs.itemSelectionChanged.connect(self.sourceSelected)

        #  allowing the selection of multiple scores
        self.graph_header_options = ['Load Data Profile:', '', 'Save Profile', '', '', '',
                                     'Source:', '', 'Filter Method:', '', 'Filter Type:', '',
                                     'Filter Order', '', 'Lower Cutoff (Hz):', '', 'Upper Cutoff (Hz):', '',
                                     'Notch Filter (Hz):', '', 'Mark Peaks', '', 'Gain (V/V):', '',
                                     'Arena:', '', 'PPM (pixels/meter):', '', 'Hilbert:', '', '', '']

        self.graph_header_option_fields = {}
        self.graph_header_option_positions = {}

        positions = [(i, j) for i in range(5) for j in range(6)]
        self.graph_header_option_layout = QtWidgets.QGridLayout()

        for (i, j), parameter in zip(positions, self.graph_header_options):

            if parameter == '':
                continue
            else:
                self.graph_header_option_positions[parameter] = (i, j)

                if any((x in parameter for x in ['Filter Type:', 'Arena', 'Filter Method', 'Source', 'Notch', 'Mark',
                                                 'Load Data Profile'])):
                    self.graph_header_option_fields[i, j] = QtWidgets.QLabel(parameter)
                    self.graph_header_option_fields[i, j + 1] = QtWidgets.QComboBox()
                    self.graph_header_option_fields[i, j + 1].setEditable(True)
                    self.graph_header_option_fields[i, j + 1].lineEdit().setReadOnly(True)
                    self.graph_header_option_fields[i, j + 1].lineEdit().setAlignment(QtCore.Qt.AlignHCenter)
                    self.graph_header_option_fields[i, j + 1].setSizePolicy(QtWidgets.QSizePolicy(
                        QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed))
                    if 'Filter Type' in parameter:
                        options = ['None', 'Low Pass', 'High Pass', 'Bandpass']

                    elif 'Filter Method' in parameter:
                        options = ['butter',
                                   # 'fftbandpass',
                                   'cheby1', 'cheby2', 'ellip', 'bessel']

                    elif 'Source' in parameter:
                        options = ['Import .Set!']

                    elif 'Notch' in parameter:
                        options = ['None', '60 Hz', '50 Hz']

                    elif 'Mark' in parameter:
                        options = ['No', 'Yes']

                    elif 'Arena' in parameter:
                        options = ['DarkRoom', 'BehaviorRoom', 'Room4']

                    elif 'Load Data Profile' in parameter:
                        options = ['None']
                        self.current_profile = 'None'
                        try:
                            with open(self.profile_filename, 'r+') as f:
                                profiles = json.load(f)
                            options.extend(sorted(list(profiles.keys())))
                        except FileNotFoundError:
                            pass

                    for option_value in options:
                        self.graph_header_option_fields[i, j + 1].addItem(option_value)

                    if 'Filter Type' in parameter:
                        self.graph_header_option_fields[i, j + 1].currentIndexChanged.connect(
                            functools.partial(self.changeFilter, i, j))

                    if 'Filter Method' in parameter:
                        self.graph_header_option_fields[i, j + 1].currentIndexChanged.connect(
                            functools.partial(self.changeMethod, i, j))

                    combobox_layout = QtWidgets.QHBoxLayout()
                    combobox_layout.addWidget(self.graph_header_option_fields[i, j])
                    combobox_layout.addWidget(self.graph_header_option_fields[i, j + 1])
                    self.graph_header_option_layout.addLayout(combobox_layout, *(i, j))

                elif 'Cutoff' in parameter:
                    self.graph_header_option_fields[i, j] = QtWidgets.QLabel(parameter)
                    self.graph_header_option_fields[i, j].setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)

                    self.graph_header_option_fields[i, j + 1] = QtWidgets.QLineEdit()
                    self.graph_header_option_fields[i, j + 1].setAlignment(QtCore.Qt.AlignCenter | QtCore.Qt.AlignVCenter)
                    self.graph_header_option_fields[i, j + 1].setDisabled(1)
                    self.graph_header_option_fields[i, j + 1].setText('N/A')

                    cutoff_layout = QtWidgets.QHBoxLayout()
                    cutoff_layout.addWidget(self.graph_header_option_fields[i, j])
                    cutoff_layout.addWidget(self.graph_header_option_fields[i, j + 1])
                    self.graph_header_option_layout.addLayout(cutoff_layout, *(i, j))

                elif 'Order' in parameter:
                    self.graph_header_option_fields[i, j] = QtWidgets.QLabel(parameter)
                    self.graph_header_option_fields[i, j].setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)

                    self.graph_header_option_fields[i, j + 1] = QtWidgets.QLineEdit()
                    self.graph_header_option_fields[i, j + 1].setAlignment(
                        QtCore.Qt.AlignCenter | QtCore.Qt.AlignVCenter)

                    self.graph_header_option_fields[i, j + 1].setText('3')

                    Order_layout = QtWidgets.QHBoxLayout()
                    Order_layout.addWidget(self.graph_header_option_fields[i, j])
                    Order_layout.addWidget(self.graph_header_option_fields[i, j + 1])
                    self.graph_header_option_layout.addLayout(Order_layout, *(i, j))

                elif 'Gain' in parameter:

                    self.graph_header_option_fields[i, j] = QtWidgets.QLabel(parameter)
                    self.graph_header_option_fields[i, j].setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)

                    self.graph_header_option_fields[i, j + 1] = QtWidgets.QLineEdit()
                    self.graph_header_option_fields[i, j + 1].setText('1')
                    self.graph_header_option_fields[i, j + 1].setAlignment(
                        QtCore.Qt.AlignCenter | QtCore.Qt.AlignVCenter)

                    gain_layout = QtWidgets.QHBoxLayout()
                    gain_layout.addWidget(self.graph_header_option_fields[i, j])
                    gain_layout.addWidget(self.graph_header_option_fields[i, j + 1])
                    self.graph_header_option_layout.addLayout(gain_layout, *(i, j))

                elif 'PPM' in parameter:

                    self.graph_header_option_fields[i, j] = QtWidgets.QLabel(parameter)
                    self.graph_header_option_fields[i, j].setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)

                    self.graph_header_option_fields[i, j + 1] = QtWidgets.QLineEdit()
                    self.graph_header_option_fields[i, j + 1].setText('')
                    self.graph_header_option_fields[i, j + 1].setPlaceholderText('Auto')
                    self.graph_header_option_fields[i, j + 1].setAlignment(
                        QtCore.Qt.AlignCenter | QtCore.Qt.AlignVCenter)

                    ppm_layout = QtWidgets.QHBoxLayout()
                    ppm_layout.addWidget(self.graph_header_option_fields[i, j])
                    ppm_layout.addWidget(self.graph_header_option_fields[i, j + 1])
                    self.graph_header_option_layout.addLayout(ppm_layout, *(i, j))

                elif 'Save' in parameter:
                    self.save_profile_btn = QtWidgets.QPushButton('Save Profile')
                    self.save_profile_btn.clicked.connect(self.saveProfile)

                    self.load_profile_btn = QtWidgets.QPushButton('Load Profile')
                    self.load_profile_btn.clicked.connect(self.changeProfile)

                    self.delete_profile_btn = QtWidgets.QPushButton('Delete Profile')
                    self.delete_profile_btn.clicked.connect(self.deleteProfile)

                    button_layout = QtWidgets.QHBoxLayout()
                    button_layout.addWidget(self.load_profile_btn)
                    button_layout.addWidget(self.save_profile_btn)
                    button_layout.addWidget(self.delete_profile_btn)

                    self.graph_header_option_layout.addLayout(button_layout, i, j, i + 1, j + 1)

                elif 'Hilbert' in parameter:
                    self.graph_header_option_fields[i, j + 1] = QtWidgets.QCheckBox(parameter[:-1])
                    self.graph_header_option_layout.addWidget(self.graph_header_option_fields[i, j + 1], *(i, j))

        option_index = 0
        for option in self.graph_header_options:
            if option == '' or any((x in option for x in ['Load Data Profile', 'Save'])):
                continue
            self.option_field = option
            self.graphs.headerItem().setText(option_index, option)
            option_index += 1

        # ------------------------------button layout --------------------------------------
        self.hide_btn = QtWidgets.QPushButton('Hide', self)
        self.add_btn = QtWidgets.QPushButton('Add Graph Source', self)
        self.add_btn.clicked.connect(functools.partial(self.validateSource, 'add'))
        self.update_btn = QtWidgets.QPushButton('Update Selected Graph Source', self)
        self.update_btn.clicked.connect(functools.partial(self.validateSource, 'update'))
        self.remove_btn = QtWidgets.QPushButton('Remove Selected Graph Source', self)
        self.remove_btn.clicked.connect(self.removeSource)
        self.plot_resp = QtWidgets.QPushButton('Plot Filter Response', self)
        self.plot_resp.clicked.connect(self.plot_response)

        # PPM (and its source) the current speed trace was computed with
        self.ppm_status_label = QtWidgets.QLabel('')
        self.ppm_status_label.setAlignment(QtCore.Qt.AlignCenter)
        i, j = self.graph_header_option_positions['PPM (pixels/meter):']
        self.ppm_field = self.graph_header_option_fields[i, j + 1]
        self.ppm_field.setPlaceholderText('blank = .pos header')
        self.ppm_field.setToolTip('Pixels per metre for the Speed source. Typed value: always used. Blank: the value '
                                  'in the .pos header.\nTo change it, select the Speed row, type the value and click '
                                  'Update Selected Graph Source.')
        self.ppm_field.textChanged.connect(lambda *a: self._refresh_ppm_status())

        btn_layout = QtWidgets.QHBoxLayout()

        for button in [self.add_btn, self.plot_resp, self.update_btn, self.remove_btn, self.hide_btn]:
            btn_layout.addWidget(button)
        # ------------------ layout ------------------------------

        layout_order = [self.graphs, FilterResponse, self.graph_header_option_layout, self.ppm_status_label, btn_layout]

        layout_score = QtWidgets.QVBoxLayout()

        for order in layout_order:
            if 'Layout' in order.__str__():
                layout_score.addLayout(order)

            else:
                layout_score.addWidget(order)

        self.setDefaultOptions()
        self.setLayout(layout_score)

        self.drag_start = None
        self.drag_stop = None
        self.lines = None

    def drag(self, ev):

        if ev.button() != QtCore.Qt.LeftButton:
            ev.ignore()
            return

        elif self.mainWindow.lr is None:
            ev.ignore()
            return

        if ev.button() == QtCore.Qt.LeftButton:
            ev.accept()
            if ev.isStart():
                self.mainWindow.lr.show()  # showing the linear region selector
                self.drag_start = self.mainWindow.vb.mapToView(ev.pos()).x()
                return
            elif ev.isFinish():
                self.drag_stop = self.mainWindow.vb.mapToView(ev.pos()).x()
            else:
                drag_stop = self.mainWindow.vb.mapToView(ev.pos()).x()
                self.mainWindow.lr.setRegion([self.drag_start, drag_stop])
                self.mainWindow.show_selection(self.drag_start, drag_stop)
                return

            # dragged from right to left: the score had its start and stop swapped and no duration
            self.drag_start, self.drag_stop = sorted((self.drag_start, self.drag_stop))

            # defining the selected region
            self.mainWindow.lr.setRegion([self.drag_start, self.drag_stop])

            # Store times in milliseconds for Score/EOI tables
            self.mainWindow.score_x1 = self.drag_start * 1000.0  # start in ms
            self.mainWindow.score_x2 = self.drag_stop * 1000.0  # stop in ms
            self.mainWindow.show_selection(self.drag_start, self.drag_stop)

            # Also update T-F plot to center of selection
            center_time = (self.drag_start + self.drag_stop) / 2.0

            # Remove any existing T-F plot line
            self.remove_lines()

            # Create a new vertical line at the center of the selection
            self.lines = pg.InfiniteLine(pos=center_time, angle=90, movable=False, pen=(0, 0, 0))
            self.mainWindow.Graph_axis.addItem(self.lines)
            self.selected_time = center_time

            # Emit signal to replot T-F plots
            self.RePlotTFSignal.myGUI_signal.emit('RePlot')

            self.drag_start = None
            self.drag_stop = None

        else:
            pg.ViewBox.mouseDragEvent(self.mainWindow.vb, ev)

    def remove_lines(self):
        """
        This method will remove any lines used to indicate the location of the TF-Plots centroid.
        :return:
        """
        # skip removing lines if the lines do not exist
        if self.selected_time is None or self.lines is None:
            return

        self.mainWindow.Graph_axis.removeItem(self.lines)
        self.selected_time = None

    def initialize_attributes(self):
        self.active_sources = []

        self.mainWindow.source_duration = None
        self.lines = None

        self.selected_time = None

        self.plotting = False
        self.loaded_sources = {}
        self._speed_cache_params = {}   # .pos file -> (arena, ppm) its cached speed was computed with
        self.speed_ppm_typed = None     # PPM typed for the loaded speed trace (None = .pos header value) ...
        self.speed_ppm_used = None      # ... and the number and source actually used
        self.speed_ppm_source = ''
        self._refresh_ppm_status()
        self.cell_spike_time_array = []
        self.tetrode_spikes = {}
        self.cell_labels = []
        self.mark_source = []
        self.source_values = []
        self.hilbert_sources = []
        self.gain_sources = []

    def Progress(self, string):

        if 'start' in string:
            self.progress_value = 0
            self.progdialog = QtWidgets.QProgressDialog(
                "Plotting Sources...", "Cancel", 0, 100, self)
            self.progdialog.setWindowTitle("Plotting")
            self.progdialog.setWindowModality(QtCore.Qt.WindowModal)
            self.progdialog.show()
            self.progdialog.setValue(0)
        elif 'stop' in string:
            self.progdialog.close()

    def update_progress(self, action, kwargs):

        if 'setText' in action:
            self.progdialog.setLabelText(kwargs['text'])

        elif 'setValue' in action:
            self.progdialog.setValue(min(round(kwargs['value']), 100))

    def _refresh_ppm_status(self):
        """Show the PPM behind the current speed trace, and that a typed value has not been applied yet."""
        label = getattr(self, 'ppm_status_label', None)
        if label is None:
            return
        if self.speed_ppm_used is None:
            label.setText('')
            return
        text = f"PPM used for Speed: {self.speed_ppm_used:.10g} ({self.speed_ppm_source})"
        typed, error = parse_ppm(self.ppm_field.text())
        if error or typed != self.speed_ppm_typed:
            text += " - PPM field not applied: select the Speed row, then Update Selected Graph Source"
        label.setText(text)

    def spatial_ppm(self):
        """PPM for the Spatial GUI: the one typed for the loaded speed trace (None = .pos header value). The PPM field
        shows whichever row was clicked last, so it only counts while no speed trace is loaded."""
        if self.speed_ppm_used is not None:
            return self.speed_ppm_typed
        return parse_ppm(self.ppm_field.text())[0]

    def _load_speed_trace(self, source_filename, arena, custom_ppm):
        """Compute (or reuse) the speed trace of a .pos source in loaded_sources[source_filename].

        The cache is keyed by file AND the arena/PPM used: before 2026-12-21 it was keyed by file only, so changing
        the PPM (or arena) after the first plot kept showing - and gating rest/active with - the old speed.
        """
        if not hasattr(self, '_speed_cache_params'):
            self._speed_cache_params = {}
        speed_key = (arena, custom_ppm)
        cached_key = self._speed_cache_params.get(source_filename)
        if source_filename not in self.loaded_sources.keys() or cached_key != speed_key:
            posx, posy, post, Fs_pos = getpos(source_filename, arena, custom_ppm=custom_ppm)

            # centering the positions
            center = centerBox(posx, posy)
            posx = posx - center[0]
            posy = posy - center[1]

            # Threshold for how far a mouse can move (100cm/s), in one sample (sampFreq = 50 Hz
            threshold = 100 / 50  # defining the threshold

            posx, posy, post = remBadTrack(posx, posy, post,
                                           threshold)  # removing bad tracks (faster than threshold)

            nonNanValues = np.where(np.isnan(posx) == False)[0]
            # removing any NaNs
            post = post[nonNanValues]
            posx = posx[nonNanValues]
            posy = posy[nonNanValues]

            # box car smoothing, closest we could get to replicating Tint's speeds
            B = np.ones((int(np.ceil(0.4 * Fs_pos)), 1)) / np.ceil(0.4 * Fs_pos)
            posx = scipy.ndimage.convolve(posx, B, mode='nearest')
            posy = scipy.ndimage.convolve(posy, B, mode='nearest')

            speed = speed2D(posx, posy, post)
            # Frames were dropped above (bad tracking / NaN), so the trace is not evenly
            # sampled; consumers index it as trace[int(t * Fs_pos)]. Resample onto t = k/Fs_pos.
            # (linear across gaps, no NaN: the plotting code below uses np.amax/np.amin)
            _t = np.asarray(post, dtype=float).ravel()
            _grid = np.arange(0.0, _t[-1] + 0.5 / Fs_pos, 1.0 / Fs_pos)
            speed = np.interp(_grid, _t, np.asarray(speed, dtype=float).ravel())
            self.loaded_sources[source_filename] = [speed, Fs_pos]  # [speed (cm/s), pos Fs]
            self._speed_cache_params[source_filename] = speed_key

            speed = None
            posx = None
            posy = None
            post = None
        ppm, source = resolve_ppm(source_filename, custom_ppm)
        if (ppm, source) != (getattr(self, 'speed_ppm_used', None), getattr(self, 'speed_ppm_source', '')):
            print(f"[Speed] {os.path.basename(source_filename)}: PPM {ppm} ({source})")
        self.speed_ppm_typed, self.speed_ppm_used, self.speed_ppm_source = custom_ppm, ppm, source
        if hasattr(self, '_refresh_ppm_status'):
            self._refresh_ppm_status()
        return self.loaded_sources[source_filename]

    def plot_response(self):

        # get the filter parameters
        for parameter, (i, j) in self.graph_header_option_positions.items():
            if 'Filter Method' in parameter:
                filttype = self.graph_header_option_fields[i, j + 1].currentText()
            elif 'Filter Order' in parameter:
                order = int(self.graph_header_option_fields[i, j + 1].text())
            elif 'Filter Type' in parameter:
                bandtype = self.graph_header_option_fields[i, j + 1].currentText()

            elif 'Lower Cutoff' in parameter:
                try:
                    lower_cutoff = float(self.graph_header_option_fields[i, j + 1].text())
                except ValueError:
                    try:
                        lower_cutoff = int(self.graph_header_option_fields[i, j + 1].text())
                    except:
                        lower_cutoff = None
                i_lower = i
                j_lower = j

            elif 'Upper Cutoff' in parameter:
                try:
                    upper_cutoff = float(self.graph_header_option_fields[i, j + 1].text())
                except ValueError:
                    try:
                        upper_cutoff = int(self.graph_header_option_fields[i, j + 1].text())
                    except:
                        upper_cutoff = None

                i_upper = i
                j_upper = j
            elif 'Source' in parameter:
                source = self.graph_header_option_fields[i, j + 1].currentText()

        if 'Import' in source:
            return
        else:
            if '.eeg' in source:
                Fs = 250
            elif '.egf' in source:
                Fs = 4.8e3

        self.FilterResponseAxis.clear()  # clearing the current plot

        if upper_cutoff is not None:
            if upper_cutoff > Fs/2:
                upper_cutoff = Fs/2
                self.graph_header_option_fields[i_upper, j_upper + 1].setText(str(upper_cutoff))

        if lower_cutoff is not None:
            if lower_cutoff < 0:
                lower_cutoff = 0
                self.graph_header_option_fields[i_lower, j_lower + 1].setText(str(lower_cutoff))

        if 'fft' not in filttype:
            analog_val = False

            if 'Band' in bandtype:

                if upper_cutoff >= Fs/2 and lower_cutoff <= 0:
                    pass

                elif upper_cutoff >= Fs/2:
                    b, a = filt.get_a_b('high', Fs, lower_cutoff, [], order=order, Rp=0.1, As=60, analog_val=False,
                                        filttype=filttype)

                elif lower_cutoff <= 0:
                    b, a = filt.get_a_b('low', Fs, upper_cutoff, [], order=order, Rp=0.1, As=60, analog_val=False,
                                        filttype=filttype)
                else:

                    b, a = filt.get_a_b('band', Fs, lower_cutoff, upper_cutoff, order=order, Rp=0.1, As=60,
                                        analog_val=False, filttype=filttype)

            elif 'Low' in bandtype:

                b, a = filt.get_a_b('low', Fs, upper_cutoff, [], order=order, Rp=0.1, As=60,
                                    analog_val=False, filttype=filttype)

                lower_cutoff = None
            elif 'High' in bandtype:
                b, a = filt.get_a_b('high', Fs, lower_cutoff, [], order=order, Rp=0.1, As=60,
                                    analog_val=False, filttype=filttype)
                upper_cutoff = None
            else:
                return

            if not analog_val:
                w, h = signal.freqz(b, a, worN=8000)  # returns the requency response h, and the normalized angular
                # frequencies w in radians/sample
                # w (radians/sample) * Fs (samples/sec) * (1 cycle/2pi*radians) = Hz
                f = Fs * w / (2 * np.pi)  # Hz
            else:
                w, h = signal.freqs(b, a, worN=8000)  # returns the requency response h,
                # and the angular frequencies w in radians/sec
                # w (radians/sec) * (1 cycle/2pi*radians) = Hz
                f = w / (2 * np.pi)  # Hz

            self.FilterResponseAxis.semilogx(f, np.abs(h), 'b')
            self.FilterResponseAxis.set_xscale('log')

            if 'low' in bandtype.lower():
                self.FilterResponseAxis.axvline(upper_cutoff, color='green')
            elif 'high' in bandtype.lower():
                self.FilterResponseAxis.axvline(lower_cutoff, color='green')
            else:
                self.FilterResponseAxis.axvline(upper_cutoff, color='green')
                self.FilterResponseAxis.axvline(lower_cutoff, color='green')

        else:
            # I used to have this fftbandpass function. We will just skip that, takes too long. Keep this code
            # in case I bring it back
            '''
            # get the response of an arbitrary 10 seconds worth of data
            Fs1 = lower_cutoff - 1
            if Fs1 <= 0:
                Fs1 = 0.1

                if Fs1 >= lower_cutoff:
                    lower_cutoff = Fs1 + 0.1
                    self.graph_header_option_fields[i_lower, j_lower + 1].setText(str(lower_cutoff))

            Fs2 = upper_cutoff + 1
            if Fs2 >= Fs/2:
                Fs2 = Fs/2-0.1
                if Fs2 <= upper_cutoff:
                    upper_cutoff = Fs2 - 0.1
                    self.graph_header_option_fields[i_upper, j_upper + 1].setText(str(upper_cutoff))

            f, H = filt.fftbandpass(np.arange(1000), Fs, Fs1, lower_cutoff, upper_cutoff, Fs2, output='response')

            self.FilterResponseAxis.semilogx(f, H, 'b')

            self.FilterResponseAxis.axvline(upper_cutoff, color='green')
            self.FilterResponseAxis.axvline(lower_cutoff, color='green')
            '''
            pass

        self.FilterResponseAxis.set_xscale('log')
        self.FilterResponseAxis.grid(which='both', axis='both')
        self.FilterResponseAxis.set_ylim(0, 1.1)
        self.FilterResponseAxis.set_xlabel('Frequency(Hz)')
        self.FilterResponseAxis.set_ylabel('Gain [V/V]')

        self.FilterResponseCanvas.draw()

    def update_plots(self, source, x, y, kwargs):
        if source == 'Main':

            self.mainWindow.Graph_axis.plot(x/1000, y, **kwargs)

            self.mainWindow.Graph_axis.setXRange(self.mainWindow.current_time/1000, (self.mainWindow.current_time +
                                 self.mainWindow.windowsize)/1000, padding=0)
            self.mainWindow.Graph_axis.setClipToView(True)
            self.mainWindow.Graph_axis.showLabel('left', False)
            self.mainWindow.Graph_axis.showAxis('left', False)

            if hasattr(self.mainWindow, 'graph_max'):
                self.mainWindow.Graph_axis.setYRange(0, self.mainWindow.graph_max, padding=0)

        elif source == 'AddText':
            # x is the text item, y is the y-position
            text_item = x
            y_pos = y
            self.mainWindow.Graph_axis.addItem(text_item, ignoreBounds=True)
            # the main window keeps the labels at the left edge while the user scrolls
            self.mainWindow.trace_labels.append((text_item, y_pos))
            self.mainWindow.place_trace_labels()
            
        elif source == 'MarkPeaks':
            vlines = custom_vlines(x/1000, y[0], y[1], **kwargs)
            self.mainWindow.Graph_axis.addItem(vlines)

            self.mainWindow.Graph_axis.setClipToView(True)
        elif source == 'PlotSpikes':
            if 'colors' in kwargs.keys():
                pen = kwargs['colors']
            vlines = custom_vlines(x/1000, y[0], y[1], pen=pen, width=2)
            self.mainWindow.Graph_axis.addItem(vlines)
            self.mainWindow.Graph_axis.setClipToView(True)

    def mouse_slot(self, action):
        if action == 'create':
            self.mainWindow.mouse_vLine = pg.InfiniteLine(angle=90, movable=False)

            self.mainWindow.Graph_axis.addItem(self.mainWindow.mouse_vLine, ignoreBounds=True)

            self.mainWindow.proxy = pg.SignalProxy(self.mainWindow.Graph_axis.scene().sigMouseMoved, rateLimit=60,
                                   slot=self.mainWindow.mouseMoved)

    def changeFilter(self, i, j, index=None):
        lower = False
        upper = False
        for option, position in self.graph_header_option_positions.items():
            if 'low' in option.lower():
                i_lower, j_lower = position
                lower = True
                if lower and upper:
                    break
            elif 'upper' in option.lower():
                i_upper, j_upper = position
                upper = True
                if lower and upper:
                    break

        filter_choice = self.graph_header_option_fields[i, j + 1].currentText().lower()

        if 'low' in filter_choice:
            self.graph_header_option_fields[i_lower, j_lower + 1].setDisabled(1)
            self.graph_header_option_fields[i_lower, j_lower + 1].setText('N/A')
            self.graph_header_option_fields[i_upper, j_upper + 1].setEnabled(1)
            self.graph_header_option_fields[i_upper, j_upper + 1].setText('')

        elif 'high' in filter_choice:
            self.graph_header_option_fields[i_lower, j_lower + 1].setEnabled(1)
            self.graph_header_option_fields[i_lower, j_lower + 1].setText('')
            self.graph_header_option_fields[i_upper, j_upper + 1].setDisabled(1)
            self.graph_header_option_fields[i_upper, j_upper + 1].setText('N/A')

        elif 'band' in filter_choice:
            self.graph_header_option_fields[i_lower, j_lower + 1].setEnabled(1)
            self.graph_header_option_fields[i_lower, j_lower + 1].setText('')
            self.graph_header_option_fields[i_upper, j_upper + 1].setEnabled(1)
            self.graph_header_option_fields[i_upper, j_upper + 1].setText('')

        elif 'none' in filter_choice:
            self.graph_header_option_fields[i_lower, j_lower + 1].setDisabled(1)
            self.graph_header_option_fields[i_lower, j_lower + 1].setText('N/A')
            self.graph_header_option_fields[i_upper, j_upper + 1].setDisabled(1)
            self.graph_header_option_fields[i_upper, j_upper + 1].setText('N/A')

    def changeMethod(self, i, j, index=None):
        for option, position in self.graph_header_option_positions.items():
            if 'Filter Type' in option:
                i_type, j_type = position
                break

        current_type = self.graph_header_option_fields[i, j + 1].currentText()
        if 'fft' in current_type:
            # this can only be a bandpass filter
            self.graph_header_option_fields[i_type, j_type + 1].setCurrentIndex(
                self.graph_header_option_fields[i_type, j_type + 1].findText('Bandpass'))

            # disable filter type options
            self.graph_header_option_fields[i_type, j_type + 1].setDisabled(1)
        else:
            # enable filter type options
            self.graph_header_option_fields[i_type, j_type + 1].setEnabled(1)

    def validateSource(self, action):
        # check that the Source is valid
        for option_value, (i, j) in self.graph_header_option_positions.items():
            if 'Source' in option_value:
                if 'Combo' in str(self.graph_header_option_fields[i, j + 1]):
                    value = self.graph_header_option_fields[i, j + 1].currentText()
                else:
                    value = self.graph_header_option_fields[i, j + 1].text()
                # Check if set filename is valid
                if (not hasattr(self.mainWindow, 'current_set_filename') or 
                    not self.mainWindow.current_set_filename or 
                    self.mainWindow.current_set_filename == '' or
                    self.mainWindow.current_set_filename == 'Import a Set file!'):
                    '''the current_set_filename attribute doesnt exist yet, is empty, or is placeholder text'''
                    self.mainWindow.ErrorDialogue.myGUI_signal.emit("ImportSetError")
                    return
                
                try:
                    session_path, set_filename = os.path.split(self.mainWindow.current_set_filename)
                except (AttributeError, ValueError):
                    '''Failed to parse set filename'''
                    self.mainWindow.ErrorDialogue.myGUI_signal.emit("ImportSetError")
                    return

                session = os.path.splitext(set_filename)[0]
                if 'Speed' not in value:
                    source_filename = os.path.join(session_path, '%s%s' % (session, value))
                else:
                    source_filename = os.path.join(session_path, '%s.pos' % session)

                if 'Import a .Set' in value:
                    '''emit no .set chosen'''
                    self.mainWindow.ErrorDialogue.myGUI_signal.emit("ImportSetError")
                    return
                elif not os.path.exists(source_filename):
                    self.mainWindow.ErrorDialogue.myGUI_signal.emit("InvalidSourceFname")
                    return
                break

        if 'Speed' in value:
            _, error = parse_ppm(self.ppm_field.text())
            if error:      # an unusable PPM was silently replaced (header / room constant) before 2026-12-22
                QtWidgets.QMessageBox.warning(self, "Invalid PPM", error)
                return

        # check that the user has correct filter options
        for option in self.graph_header_options:
            if option == '' or any((x in option for x in ['Load Data Profile', 'Save'])):
                continue

            if 'Filter Type' in option:
                filter_type = option

            for option_value, (i, j) in self.graph_header_option_positions.items():
                if option == option_value and 'Cutoff' in option:
                    try:
                        value = float(self.graph_header_option_fields[i, j + 1].text())
                    except ValueError:
                        # couldn't convert to a float emit invalid cutoff error or the value N/A
                        value = self.graph_header_option_fields[i, j + 1].text()
                        if 'N/A' not in value:
                            self.mainWindow.choice = ''
                            self.mainWindow.ErrorDialogue.myGUI_signal.emit("InvalidCutoff")
                            deadline = QtCore.QDeadlineTimer(5000)
                            while self.mainWindow.choice == '' and not deadline.hasExpired():
                                QtWidgets.QApplication.processEvents()
                            return
                        else:
                            # don't need to subject to further validation since the cutoff is N/A
                            break

                    if value < 0:
                        self.mainWindow.choice = ''
                        self.mainWindow.ErrorDialogue.myGUI_signal.emit("NegativeCutoff")
                        deadline = QtCore.QDeadlineTimer(5000)
                        while self.mainWindow.choice == '' and not deadline.hasExpired():
                            QtWidgets.QApplication.processEvents()
                        return
                    if 'egf' not in source_filename:
                        if value > 125:
                            self.mainWindow.choice = ''
                            self.mainWindow.ErrorDialogue.myGUI_signal.emit("EGFNecessary")
                            deadline = QtCore.QDeadlineTimer(5000)
                            while self.mainWindow.choice == '' and not deadline.hasExpired():
                                QtWidgets.QApplication.processEvents()
                            return
                    else:
                        if value > 2400:
                            self.mainWindow.choice = ''
                            self.mainWindow.ErrorDialogue.myGUI_signal.emit("InvalidEGFCutoff")
                            deadline = QtCore.QDeadlineTimer(5000)
                            while self.mainWindow.choice == '' and not deadline.hasExpired():
                                QtWidgets.QApplication.processEvents()
                            return

                if 'Lower' in option:
                    lower_cutoff = value
                elif 'Upper' in option:
                    upper_cutoff = value

        if lower_cutoff == 0 or upper_cutoff == 0:
            self.mainWindow.choice = ''
            self.mainWindow.ErrorDialogue.myGUI_signal.emit("ZeroCutoffError")
            deadline = QtCore.QDeadlineTimer(5000)
            while self.mainWindow.choice == '' and not deadline.hasExpired():
                QtWidgets.QApplication.processEvents()
            return

        if 'add' in action:
            self.addSource()
        elif 'update' in action:
            self.updateSource()

    def addSource(self):
        option_index = 0
        new_item = QtWidgets.QTreeWidgetItem()

        # find source
        for option in self.graph_header_options:
            if option != 'Source:':
                continue
            for option_value, (i, j) in self.graph_header_option_positions.items():
                if option == option_value:
                    source = self.graph_header_option_fields[i, j + 1].currentText()
                    break

        for option in self.graph_header_options:
            if option == '' or any((x in option for x in ['Load Data Profile', 'Save'])):
                continue
            for option_value, (i, j) in self.graph_header_option_positions.items():
                if option == option_value:

                    if 'Speed' not in source:

                        if 'Arena:' not in option:
                            if 'Combo' in str(self.graph_header_option_fields[i, j + 1]):
                                # then the object is a combobox
                                value = self.graph_header_option_fields[i, j + 1].currentText()
                            elif 'LineEdit' in str(self.graph_header_option_fields[i, j + 1]):
                                # the object is a QTextEdit
                                value = self.graph_header_option_fields[i, j + 1].text()
                                # new_item.setText(option_index, value)
                            elif 'CheckBox' in str(self.graph_header_option_fields[i, j + 1]):
                                # the object is a checkbox
                                checked = self.graph_header_option_fields[i, j + 1].isChecked()
                                if checked:
                                    value = 'Yes'
                                else:
                                    value = 'No'
                        else:
                            value = 'N/A'
                    else:
                        speed_parameters = ['Source:', 'Arena:', 'PPM (pixels/meter):', 'Gain (V/V):', 'Hilbert']
                        if any(option in x for x in speed_parameters):
                            if 'Combo' in str(self.graph_header_option_fields[i, j + 1]):
                                # then the object is a combobox
                                value = self.graph_header_option_fields[i, j + 1].currentText()
                            elif 'LineEdit' in str(self.graph_header_option_fields[i, j + 1]):
                                # the object is a QTextEdit
                                value = self.graph_header_option_fields[i, j + 1].text()
                            elif 'CheckBox' in str(self.graph_header_option_fields[i, j + 1]):
                                # the object is a checkbox
                                checked = self.graph_header_option_fields[i, j + 1].isChecked()
                                if checked:
                                    value = 'Yes'
                                else:
                                    value = 'No'
                        else:
                            value = 'N/A'

                    new_item.setText(option_index, value)
                    option_index += 1
                    break

        self.graphs.addTopLevelItem(new_item)

        self.setDefaultOptions()

        self.ActiveSourceSignal.myGUI_signal.emit('update')
        # Plot synchronously to ensure immediate feedback
        self._plot_or_report()

    def sourceSelected(self):
        root = self.graphs.invisibleRootItem()
        for item in self.graphs.selectedItems():
            option_index = 0
            for option in self.graph_header_options:
                if option == '' or any((x in option for x in ['Load Data Profile', 'Save'])):
                    continue
                for option_value, (i, j) in self.graph_header_option_positions.items():
                    if option == option_value:
                        value = item.data(option_index, 0)
                        if option.startswith('PPM') and 'Speed' not in item.text(0):
                            option_index += 1      # only the Speed row has a PPM: keep the typed value
                            continue
                        if 'Combo' in str(self.graph_header_option_fields[i, j + 1]):
                            if value != 'N/A':
                                index = self.graph_header_option_fields[i, j + 1].findText(value)
                                self.graph_header_option_fields[i, j + 1].setCurrentIndex(index)
                            else:
                                self.graph_header_option_fields[i, j + 1].setCurrentIndex(0)

                        elif 'LineEdit' in str(self.graph_header_option_fields[i, j + 1]):
                            self.graph_header_option_fields[i, j + 1].setText(value)
                        elif 'CheckBox' in str(self.graph_header_option_fields[i, j + 1]):
                            if 'yes' in value.lower():
                                if self.graph_header_option_fields[i, j + 1].isChecked():
                                    pass
                                else:
                                    self.graph_header_option_fields[i, j + 1].toggle()
                            elif 'no' in value.lower():
                                if self.graph_header_option_fields[i, j + 1].isChecked():
                                    self.graph_header_option_fields[i, j + 1].toggle()
                                else:
                                    pass
                        option_index += 1

    def _plot_or_report(self):
        """Plot; an error is shown (it was swallowed, which left the graph empty without a word)."""
        try:
            self.Plot()
        except Exception as exc:
            import traceback
            traceback.print_exc()
            self.plotting = False
            if hasattr(self, 'progdialog'):
                self.progdialog.close()
            QtWidgets.QMessageBox.warning(self, "Plot Failed", f"The traces could not be drawn:\n{exc}")

    def Plot(self):

        if self.graphs.topLevelItemCount() == 0:
            if len(self.mark_source) > 0:
                self.mainWindow.Graph_axis.clear()

                self.newData.mouse_signal.emit('create')  # emits signal to create moving vertical line with the mouse

                self.newData.lr_signal.emit(
                    'create')  # this will create the linear region selector since we cleared it above
                # self.mainWindow.create_lr()  # this will create the linear region selector since we cleared it above

                self.mark_source = []
                self.source_values = []
                self.hilbert_sources = []
                self.gain_sources = []
            return

        self.mainWindow.get_parameters()

        # Create progress dialog directly on the main thread (avoids signal/slot deadlock)
        self.progress_value = 0
        self.progdialog = QtWidgets.QProgressDialog(
            "Plotting Sources...", "Cancel", 0, 100, self)
        self.progdialog.setWindowTitle("Plotting")
        self.progdialog.setWindowModality(QtCore.Qt.WindowModal)
        self.progdialog.show()
        self.progdialog.setValue(0)
        QtWidgets.QApplication.processEvents()

        graph_axis = self.mainWindow.Graph_axis

        # If already plotting, cancel the previous plot rather than deadlocking
        if self.plotting:
            self.plotting = False
            QtWidgets.QApplication.processEvents()

        self.plotting = True
        # clear the current graph
        graph_axis.clear()
        self.mainWindow.trace_labels = []

        self.newData.mouse_signal.emit('create')  # emits signal to create moving vertical line with the mouse

        self.newData.lr_signal.emit('create')  # this will create the linear region selector since we cleared it above
        # self.mainWindow.create_lr()  # this will create the linear region selector since we cleared it above

        self.mark_source = []
        self.source_values = []
        self.source_names = []  # Track source names for y-axis labels
        self.source_cutoffs = []  # Track filter cutoffs for .egf/.eeg labels
        self.hilbert_sources = []
        self.gain_sources = []

        if not hasattr(self.mainWindow, 'current_set_filename'):
            return

        session_path, set_filename = os.path.split(self.mainWindow.current_set_filename)
        session = os.path.splitext(set_filename)[0]

        iterator = QtWidgets.QTreeWidgetItemIterator(self.graphs)

        # define the location in the QTreeWidget where our variables are located
        option_index = 0
        option_tree_locations = {}

        for option in self.graph_header_options:
            if option == '' or any((x in option for x in ['Load Data Profile', 'Save'])):
                continue
            option_tree_locations[option] = option_index
            option_index += 1

        # iterate through each graph added
        self.progress_signal.mysignal.emit('setText', {'text': 'Collecting Source Information'})
        QtWidgets.QApplication.processEvents()

        while iterator.value():
            graph_item = iterator.value()  # define the current graph + data within the graph item

            # define each of the variables of the graph
            for option, option_index in option_tree_locations.items():
                if 'Source' in option:
                    graph_source = graph_item.data(option_index, 0)
                    
                    # Store source name for y-axis labeling
                    if 'Speed' in graph_source:
                        self.source_names.append('Speed')
                    else:
                        self.source_names.append(graph_source)

                    if 'Speed' not in graph_source:
                        source_filename = os.path.join(session_path, '%s%s' % (session, graph_source))
                    else:
                        source_filename = os.path.join(session_path, '%s.pos' % (session))

                elif 'Filter Method' in option:
                    filter_method = graph_item.data(option_index, 0)

                elif 'Filter Order' in option:
                    try:
                        order = int(graph_item.data(option_index, 0))
                    except (TypeError, ValueError):
                        order = 3          # 'N/A' (Speed row) or blank: the default

                elif 'Filter Type' in option:
                    filter_type = graph_item.data(option_index, 0)

                elif 'Arena' in option:
                    arena = graph_item.data(option_index, 0)
                elif 'PPM' in option:
                    custom_ppm, ppm_error = parse_ppm(graph_item.data(option_index, 0))
                    if ppm_error and 'Speed' in graph_source:      # e.g. from a hand-edited profile
                        print(f"[Speed] {ppm_error}")

                elif 'Lower' in option:
                    lower_cutoff = graph_item.data(option_index, 0)

                elif 'Upper' in option:
                    upper_cutoff = graph_item.data(option_index, 0)

                elif 'Notch' in option:
                    notch_filter = graph_item.data(option_index, 0)
                elif 'Mark' in option:
                    mark_peaks = graph_item.data(option_index, 0)
                    if 'yes' in mark_peaks.lower():
                        mark_peaks = True
                    else:
                        mark_peaks = False
                    self.mark_source.append(mark_peaks)

                elif 'Hilbert' in option:
                    hilbert_value = graph_item.data(option_index, 0)
                    if hilbert_value == '':
                        hilbert_value = 'No'
                    elif hilbert is None:
                        hilbert_value = 'No'
                    if 'yes' in hilbert_value.lower():
                        hilbert_value = True
                    else:
                        hilbert_value = False
                    self.hilbert_sources.append(hilbert_value)

                elif 'Gain' in option:
                    gain = graph_item.data(option_index, 0)
                    if gain == '':
                        gain = 1

                    if gain != 'N/A':
                        self.gain_sources.append(float(gain))

            # Store cutoff values for .egf/.eeg sources
            if graph_source and ('.egf' in graph_source.lower() or '.eeg' in graph_source.lower()):
                try:
                    cutoff_label = f"{float(lower_cutoff):.0f}-{float(upper_cutoff):.0f}"
                except (ValueError, TypeError):
                    cutoff_label = None
                self.source_cutoffs.append(cutoff_label)
            else:
                self.source_cutoffs.append(None)

            if not os.path.exists(source_filename):
                self.mainWindow.choice = ''
                self.mainWindow.ErrorDialogue.myGUI_signal.emit('InvalidSourceFname')
                deadline = QtCore.QDeadlineTimer(5000)
                while self.mainWindow.choice == '' and not deadline.hasExpired():
                    QtWidgets.QApplication.processEvents()
                return

            if self.mainWindow.source_duration is None:
                duration = get_setfile_parameter('duration', self.mainWindow.current_set_filename)
                self.mainWindow.source_duration = float(duration)

            if '.eeg' in source_filename or '.egf' in source_filename:
                if source_filename not in self.loaded_sources.keys():
                    EEG, Fs = ReadEEG(source_filename)
                    try:
                        EEGRaw, _ = bits2uV(EEG, source_filename)  # converting the EEG from bits to uV
                    except TintException:
                        # this means there was no set file
                        self.mainWindow.choice = ''
                        self.mainWindow.ErrorDialogue.myGUI_signal.emit('NoSetBits2uV')
                        deadline = QtCore.QDeadlineTimer(5000)
                        while self.mainWindow.choice == '' and not deadline.hasExpired():
                            QtWidgets.QApplication.processEvents()

                        if self.mainWindow.choice == QtWidgets.QMessageBox.Abort:
                            return
                        else:  # Try to find the .set File

                            search_directory = os.path.dirname(os.path.dirname(self.mainWindow.current_set_filename))
                            set_filepath = findfile(set_filename, search_directory, directory_search_max=3)

                            if set_filepath == '':
                                self.mainWindow.choice = ''
                                self.mainWindow.ErrorDialogue.myGUI_signal.emit("NoAutoSet")
                                deadline = QtCore.QDeadlineTimer(5000)
                                while self.mainWindow.choice == '' and not deadline.hasExpired():
                                    QtWidgets.QApplication.processEvents()

                                if self.mainWindow.choice == QtWidgets.QMessageBox.Ok:
                                    return

                            else:
                                EEGRaw, _ = bits2uV(EEG, source_filename,
                                                    set_fpath=set_filepath)  # converting the EEG from bits to uV

                    EEG = None  # don't need this variable anymore

                    # Interpolating the EEG to increase the array length by a factor of 10

                    self.loaded_sources[source_filename] = [EEGRaw, Fs]
                    EEG_times = None
                    EEGRaw = None

                EEGRaw = self.loaded_sources[source_filename][0]
                Fs = self.loaded_sources[source_filename][1]



                # ------- filter the EEG data for the ----------------

                if 'fft' not in filter_method:
                    if 'none' not in filter_type.lower():

                        if 'low pass' in filter_type.lower():

                            upper_cutoff = float(upper_cutoff)

                            EEG = filt.iirfilt(bandtype='low', data=EEGRaw, Fs=Fs, Wp=upper_cutoff, order=order,
                                                         automatic=0, Rp=0.1, As=60, filttype=filter_method, showresponse=0)

                        elif 'high pass' in filter_type.lower():
                            lower_cutoff = float(lower_cutoff)

                            EEG = filt.iirfilt(bandtype='high', data=EEGRaw, Fs=Fs, Wp=lower_cutoff, order=order,
                                                         automatic=0, Rp=0.1, As=60, filttype='butter', showresponse=0)

                        elif 'bandpass' in filter_type.lower():

                            lower_cutoff = float(lower_cutoff)
                            upper_cutoff = float(upper_cutoff)

                            EEG = filt.iirfilt(bandtype='band', data=EEGRaw, Fs=Fs, Wp=lower_cutoff, Ws=upper_cutoff,
                                                         order=order, automatic=0, Rp=0.1, As=60, filttype='butter',
                                                         showresponse=0)
                    else:
                        # then there is no filter, so leave the raw data
                        EEG = EEGRaw.copy()

                else:
                    pass

                EEGRaw = None

                if 'none' not in notch_filter.lower():
                    '''notch filter at whichever frequency the user chose'''
                    notch_filter_frequency = int(notch_filter[:notch_filter.find(' Hz')])
                    EEG = filt.notch_filt(EEG, Fs, freq=notch_filter_frequency, band=10,
                                              order=3)
                else:
                    '''Don't notch filter the data'''
                    pass

                self.source_values.append([EEG, Fs])

            elif '.pos' in source_filename:
                try:
                    self._load_speed_trace(source_filename, arena, custom_ppm)
                except ValueError as exc:      # no usable PPM: say so (the caller swallows exceptions)
                    self.plotting = False
                    self.progdialog.close()
                    QtWidgets.QMessageBox.warning(self, "Speed / PPM",
                                                  f"The speed trace could not be computed:\n{exc}")
                    return

                speed = self.loaded_sources[source_filename][0]
                Fs = self.loaded_sources[source_filename][1]

                self.source_values.append([speed, Fs])  # the filtered data

            self.progress_value += 25/self.graphs.topLevelItemCount()
            self.progress_signal.mysignal.emit('setValue', {'value': self.progress_value})
            # self.progdialog.setValue(self.progress_value)
            iterator += 1

        # ------------------ the rectangle selection option END-----------------------------------------

        # find the difference in amplitudes
        graph_y_range = 0
        for source in self.source_values:
            graph_y_range += (np.amax(source[0]) - np.amin(source[0]))

        previous_source_max = 0
        # plot the spikes

        self.progress_signal.mysignal.emit('setText', {'text': 'Plotting Spikes (if checked).'})

        if self.mainWindow.plot_spikes:
            # this will plot the spikes as a raster below the graph
            if len(self.mainWindow.active_tetrodes) > 0:
                if self.tetrode_spikes == {}:

                    # the spike colors below are in RGB format and were taken from an
                    # image color picker, they should match the colors in Tint,
                    # cell 0 is not there because that is the garbage cell
                    self.spike_colors = [(1, 8, 184), (93, 249, 75), (234, 8, 9),
                                         (229, 22, 239), (80, 205, 243), (27, 164, 0),
                                         (251, 188, 56), (27, 143, 167), (127, 41, 116),
                                         (191, 148, 23), (185, 9, 17), (231, 223, 67),
                                         (144, 132, 145), (34, 236, 228), (217, 20, 145),
                                         (172, 64, 80), (176, 106, 138), (199, 194, 167),
                                         (216, 204, 105), (160, 204, 61), (187, 81, 88),
                                         (45, 216, 122), (242, 136, 25), (50, 164, 161),
                                         (249, 67, 16), (252, 232, 147), (114, 156, 238),
                                         (241, 212, 179), (129, 62, 162), (235, 133, 126)]
                    self.spike_colors_index = 0
                    self.spike_color_list = []
                    # ------- getting the spike data -------------------
                    for tetrode_number in self.mainWindow.active_tetrodes:

                        tetrode_file = os.path.join(session_path, '%s.%d' % (session, tetrode_number))

                        if not os.path.exists(tetrode_file):
                            continue

                        cut_file = os.path.join(session_path, ''.join(
                            [os.path.splitext(os.path.basename(tetrode_file))[0], '_', str(tetrode_number), '.cut']))

                        if not os.path.exists(cut_file):
                            continue

                        units = find_unit([tetrode_file])

                        available_units = []
                        for list_ in units:
                            available_units.append(np.unique(list_))

                        available_units = available_units[0]
                        spike_times, _, _, _, _, _ = getspikes(tetrode_file)

                        # check if the user separated bad cells from good cells
                        plottable_units = find_consec(available_units)[0]

                        cell_spike_times_array = []
                        spike_color_list = []
                        for cell_num in plottable_units:
                            if cell_num == 0:
                                continue

                            cell_spike_times = 1000 * spike_times[np.where((units == cell_num))[1]]

                            cell_spike_times_array.append(cell_spike_times)
                            # Use modulo to wrap around if cell_num exceeds available colors
                            color_index = (cell_num - 1) % len(self.spike_colors)
                            spike_color_list.append(self.spike_colors[color_index])

                        self.tetrode_spikes[tetrode_number] = {'times': cell_spike_times_array,
                                                               'colors': spike_color_list}
                        # self.spike_colors_index += 1
                        units = None
                        available_units = None
                        spike_times = None
                        cell_spike_times = None
                        cell_spike_times_array = None
                        spike_color_list = None

                    # If no .cut files were found, uncheck and show popup
                    if self.tetrode_spikes == {}:
                        # Find and uncheck the Plot Spikes checkbox
                        for key, val in self.graph_header_option_positions.items():
                            if 'Plot' in key and 'Spike' in key:
                                i, j = val
                                checkbox = self.graph_header_option_fields.get((i, j + 1))
                                if checkbox:
                                    checkbox.blockSignals(True)
                                    checkbox.setChecked(False)
                                    checkbox.blockSignals(False)
                                break
                        
                        # Show popup message
                        QtWidgets.QMessageBox.information(
                            self.mainWindow,
                            "No Cut Files Available",
                            "No spike sorting (.cut) files were found in the data directory.\n"
                            "Plot Spikes has been unchecked."
                        )

                raster_spike_height = (0.30 / 4) * graph_y_range
                current_cell_raster_minimum = 0  # start at 0 amplitude

                # Get window boundaries in milliseconds for filtering spikes
                window_start_ms = self.mainWindow.current_time
                window_end_ms = self.mainWindow.current_time + self.mainWindow.windowsize

                for tetrode_key in sorted(self.tetrode_spikes.keys()):
                    spike_times = self.tetrode_spikes[tetrode_key]['times']
                    spike_colors = self.tetrode_spikes[tetrode_key]['colors']
                    for i in range(len(spike_times)):
                        cell_spike_times = spike_times[i]
                        
                        # Filter spikes to only those within the current window
                        if len(cell_spike_times) > 0:
                            window_mask = (cell_spike_times >= window_start_ms) & (cell_spike_times <= window_end_ms)
                            cell_spike_times = cell_spike_times[window_mask]

                        # Only plot if there are spikes in this window
                        if len(cell_spike_times) > 0:
                            # plots the vertical lines, the InfiniteLine does not plot an array like vlines,
                            # so we need to do a for loop, this method could be significantly slower
                            self.newData.mysignal.emit('PlotSpikes', cell_spike_times, np.array(
                                [current_cell_raster_minimum, current_cell_raster_minimum + raster_spike_height]),
                                                       {'colors': spike_colors[i]})

                    current_cell_raster_minimum += raster_spike_height  # increment the minimum height

                previous_source_max = current_cell_raster_minimum + raster_spike_height

                # Add Y-axis labels for each tetrode row (1-4)
                # Calculate the tick positions at the center of each tetrode band
                tetrode_count = len(sorted(self.tetrode_spikes.keys()))
                y_ticks = []
                y_tick_labels = []
                
                for row in range(1, tetrode_count + 1):
                    # Center of each band is at (row - 0.5) * raster_spike_height
                    tick_pos = (row - 0.5) * raster_spike_height
                    y_ticks.append((tick_pos, str(row)))
                
                if y_ticks:
                    # Set custom Y-axis ticks and labels
                    ax = self.mainWindow.Graph_axis
                    ax.getAxis('left').setTicks([y_ticks])

        self.progress_value += 25
        self.progress_signal.mysignal.emit('setValue', {'value': self.progress_value})

        self.progress_signal.mysignal.emit('setText', {'text': 'Plotting Sources.'})

        # plotting the data
        self.source_lengths = []
        source_positions = []  # Track (source_name, center_y_position) for y-axis labels
        
        for i, source in enumerate(self.source_values):
            data = np.multiply(source[0], self.gain_sources[i])
            self.source_lengths.append(len(data))
            Fs = source[1]
            data_times = np.arange(len(data)) * 1000 / Fs      # ms
            shift_amount = - np.nanmin(data) + previous_source_max  # calculating shift
            
            # Track the minimum position before plotting
            source_min = shift_amount

            envelope = None
            if self.hilbert_sources[i]:
                # plot the hilbert transformation
                # for the hilbert to work you need to shift the data signal after calculating the envelope
                analytic_signal = hilbert(data)
                envelope = np.abs(analytic_signal)
                envelope += shift_amount
                self.newData.mysignal.emit('Main', data_times, envelope, {'pen': (255, 0, 0)})

            data += shift_amount  # shifts the data so it is plotted above the previous one
            previous_source_max = np.nanmax(data)  # sets the new max value for the next plot
            if envelope is not None:
                if np.amax(envelope) > previous_source_max:
                    previous_source_max = np.amax(envelope)

            # Calculate center position for this source trace and get source name
            source_center = (source_min + previous_source_max) / 2
            # Get source name from tracked list, or use cutoff label if available
            source_name = self.source_names[i] if i < len(self.source_names) else f"Ch{i+1}"
            cutoff_label = self.source_cutoffs[i] if i < len(self.source_cutoffs) else None
            
            # For .egf/.eeg, use cutoff label; otherwise use source name
            display_label = cutoff_label if cutoff_label else source_name
            source_positions.append((source_center, display_label))

            self.mainWindow.graph_max = previous_source_max
            self.newData.mysignal.emit('Main', data_times, data.flatten(), {'pen': (0, 0, 255)})

            self.progress_value += 25 / len(self.source_values)
            self.progress_signal.mysignal.emit('setValue', {'value': self.progress_value})

        # Add text labels directly on the plot for each source
        if source_positions:
            for pos, name in source_positions:
                # Add text label at the right side of the plot
                text_item = pg.TextItem(text=name, anchor=(0, 0.5), color=(255, 255, 255), fill=(0, 0, 0, 150))
                self.newData.mysignal.emit('AddText', text_item, pos, {})

        # self.mainWindow.graph_max = previous_source_max

        self.progress_signal.mysignal.emit('setText', {'text': 'Mark Peaks (if checked).'})

        # if the user chose to mark peaks, mark each of the peaks
        for i in range(len(self.source_values)):
            if self.mark_source[i]:
                source = self.source_values[i]
                data = source[0]
                Fs = source[1]
                data_times = np.arange(len(data)) * 1000 / Fs      # ms
                peak_indices = detect_peaks(data, mpd=1, threshold=0)
                peak_times = data_times[peak_indices]

                self.newData.mysignal.emit('MarkPeaks', peak_times,
                                           np.array([0, previous_source_max]), {'pen': (0, 0, 0),
                                                                                'style': QtCore.Qt.DashLine,
                                                                               'width': 1})

            self.progress_value += 25 / len(self.source_values)
            self.progress_signal.mysignal.emit('setValue', {'value': self.progress_value})

        try:
            self.mainWindow.SourceLength = np.amax(self.source_lengths)
            self.source_index = np.where(self.source_lengths == self.mainWindow.SourceLength)[0][0]
        except UnboundLocalError:
            self.plotting = False
            try: self.progdialog.close()
            except Exception: pass
            return
        except ValueError:
            self.plotting = False
            try: self.progdialog.close()
            except Exception: pass
            return

        Fs = self.source_values[self.source_index][1]
        self.mainWindow.SourceFs = Fs
        self.mainWindow.source_duration = self.mainWindow.SourceLength / Fs  # Update source duration for mouse hover
        self.mainWindow.GraphLoaded = True

        # whole recording (it used the length of the last trace, the 50-Hz speed, with the LFP rate: 9 s of 15 min)
        self.mainWindow.update_scrollbar()
        self.mainWindow.apply_view()

        self.plotting = False
        # update the iterator to continue with the next graph

        self.progress_signal.mysignal.emit('setValue', {'value': 100})
        QtWidgets.QApplication.processEvents()

        # Close the progress dialog directly (avoids signal/slot deadlock)
        try:
            self.progdialog.close()
        except Exception:
            pass
        self.progress_signal.close_signal.emit('emit')

    def PlotSlice(self):
        pass

    def setDefaultOptions(self):

        # First pass: Set Filter Type to Bandpass (this will enable cutoff fields)
        for option, (i, j) in self.graph_header_option_positions.items():
            if 'Filter Type' in option:
                index_value = self.graph_header_option_fields[i, j + 1].findText('Bandpass')
                if index_value != -1:
                    self.graph_header_option_fields[i, j + 1].setCurrentIndex(index_value)
                break

        # Second pass: Set all other defaults including cutoffs
        for option, (i, j) in self.graph_header_option_positions.items():
            if option == '' or any((x in option for x in ['Load Data Profile', 'Save'])):
                continue

            if 'Combo' in str(self.graph_header_option_fields[i, j + 1]):

                if 'Notch' in option:
                    index_value = self.graph_header_option_fields[i, j + 1].findText('60 Hz')
                    self.graph_header_option_fields[i, j + 1].setCurrentIndex(index_value)
                elif 'Filter Type' in option:
                    # Already set in first pass
                    pass
                else:
                    self.graph_header_option_fields[i, j + 1].setCurrentIndex(0)

            elif 'LineEdit' in str(self.graph_header_option_fields[i, j + 1]):
                if 'Gain' in option:
                    self.graph_header_option_fields[i, j + 1].setText('1')
                elif 'Filter Order' in option:
                    # selecting the Speed row leaves 'N/A' here; the next .egf row then had no valid order and the
                    # trace was not drawn (e.g. after typing a PPM and importing another session)
                    self.graph_header_option_fields[i, j + 1].setText('3')
                elif 'Lower Cutoff' in option:
                    # Set default theta band lower cutoff: 4 Hz
                    self.graph_header_option_fields[i, j + 1].setEnabled(True)
                    self.graph_header_option_fields[i, j + 1].setText('4')
                elif 'Upper Cutoff' in option:
                    # Set default theta band upper cutoff: 12 Hz
                    self.graph_header_option_fields[i, j + 1].setEnabled(True)
                    self.graph_header_option_fields[i, j + 1].setText('12')

            elif 'CheckBox' in str(self.graph_header_option_fields[i, j + 1]):
                if 'Hilbert' in option:
                    if self.graph_header_option_fields[i, j + 1].isChecked():
                        self.graph_header_option_fields[i, j + 1].toggle()

            self.graphs.clearSelection()

    def removeSource(self):
        root = self.graphs.invisibleRootItem()
        for item in self.graphs.selectedItems():
            (item.parent() or root).removeChild(item)

        self.ActiveSourceSignal.myGUI_signal.emit('update')
        # Re-plot synchronously to keep the view updated
        self._plot_or_report()

    def updateSource(self):

        root = self.graphs.invisibleRootItem()

        for item in self.graphs.selectedItems():

            # find source
            for option in self.graph_header_options:
                if option != 'Source:':
                    continue
                for option_value, (i, j) in self.graph_header_option_positions.items():
                    if option == option_value:
                        source = self.graph_header_option_fields[i, j + 1].currentText()
                        break

            option_index = 0

            for option in self.graph_header_options:
                if option == '' or any((x in option for x in ['Load Data Profile', 'Save'])):
                    continue
                for option_value, (i, j) in self.graph_header_option_positions.items():
                    if option == option_value:

                        if 'Speed' not in source:

                            if 'Arena:' not in option:
                                if 'Combo' in str(self.graph_header_option_fields[i, j + 1]):
                                    # then the object is a combobox
                                    value = self.graph_header_option_fields[i, j + 1].currentText()
                                elif 'LineEdit' in str(self.graph_header_option_fields[i, j + 1]):
                                    # the object is a QTextEdit
                                    value = self.graph_header_option_fields[i, j + 1].text()
                                elif 'CheckBox' in str(self.graph_header_option_fields[i, j + 1]):
                                    # the object is a checkbox
                                    checked = self.graph_header_option_fields[i, j + 1].isChecked()
                                    if checked:
                                        value = 'Yes'
                                    else:
                                        value = 'No'
                            else:
                                value = 'N/A'
                        else:
                            speed_parameters = ['Source:', 'Arena:', 'PPM (pixels/meter):', 'Gain (V/V):', 'Hilbert']
                            if any(option in x for x in speed_parameters):
                                if 'Combo' in str(self.graph_header_option_fields[i, j + 1]):
                                    # then the object is a combobox
                                    value = self.graph_header_option_fields[i, j + 1].currentText()
                                elif 'LineEdit' in str(self.graph_header_option_fields[i, j + 1]):
                                    # the object is a QTextEdit
                                    value = self.graph_header_option_fields[i, j + 1].text()
                                elif 'CheckBox' in str(self.graph_header_option_fields[i, j + 1]):
                                    # the object is a checkbox
                                    checked = self.graph_header_option_fields[i, j + 1].isChecked()
                                    if checked:
                                        value = 'Yes'
                                    else:
                                        value = 'No'

                            else:
                                value = 'N/A'

                        item.setText(option_index, value)
                        option_index += 1
                        break

        self.ActiveSourceSignal.myGUI_signal.emit('update')

        self.setDefaultOptions()
        # Re-plot synchronously to keep the view updated
        self._plot_or_report()

    def getSources(self):
        sources = []
        for item_count in range(self.graphs.topLevelItemCount()):
            source_parameters = {}
            item = self.graphs.topLevelItem(item_count)
            option_index = 0

            for option in self.graph_header_options:
                if option == '' or any((x in option for x in ['Load Data Profile', 'Save'])):
                    continue

                value = item.data(option_index, 0)
                source_parameters[option] = value
                option_index += 1

            sources.append(source_parameters)

        return sources

    def saveProfile(self):
        # If there are any sources, produce a file dialog
        sources = []
        iterator = QtWidgets.QTreeWidgetItemIterator(self.graphs)
        while iterator.value():
            sources.append(iterator.value())
            iterator += 1
        if len(sources) > 0:
            current_profile = ProfileNameDialog.returnFilename()
        else:
            return

        if not (current_profile or '').strip():      # cancelled, or no name typed (was saved as 'null')
            return

        # get the source values
        sources = self.getSources()

        # load all profiles
        try:
            with open(self.profile_filename, 'r+') as f:
                profiles = json.load(f)
        except FileNotFoundError:
            profiles = {}

        # add the current profile data to the list of profile data
        profiles[current_profile] = sources

        # save the new profile data
        with open(self.profile_filename, 'w') as f:
            json.dump(profiles, f)

        # append the QComboBox
        for option, (i, j) in self.graph_header_option_positions.items():
            if 'Load Data' in option:
                break

        self.graph_header_option_fields[i, j+1].addItem(current_profile)

    def changeProfile(self):
        """This method is run when the load profile button is pressed"""
        for option, (i, j) in self.graph_header_option_positions.items():
            if 'Load Data' in option:
                break

        # Ensure that a valid .set file is present on the main window. If not, try to read
        # the Set Filename field and update mainWindow.current_set_filename. If still not
        # available, prompt the user to import a set and abort loading the profile.
        try:
            set_ok = hasattr(self.mainWindow, 'current_set_filename') and bool(self.mainWindow.current_set_filename)
            if not set_ok or not os.path.exists(self.mainWindow.current_set_filename):
                # Try to read Set Filename field from main window widgets
                for key, val in getattr(self.mainWindow, 'main_window_field_positions', {}).items():
                    if 'Set Filename' in key:
                        i_set_text, j_set_text = val
                        try:
                            text = self.mainWindow.main_window_fields[i_set_text, j_set_text + 1].text()
                        except Exception:
                            text = ''
                        if text and text != 'Import a Set file!':
                            # update mainWindow.current_set_filename and continue
                            self.mainWindow.current_set_filename = text
                            set_ok = os.path.exists(text)
                        break
            if not set_ok:
                # Inform user that a .set must be imported first
                self.mainWindow.ErrorDialogue.myGUI_signal.emit("ImportSetError")
                return
        except Exception:
            # If anything goes wrong here, abort loading profile and notify user
            self.mainWindow.ErrorDialogue.myGUI_signal.emit("ImportSetError")
            return

        new_profile = self.graph_header_option_fields[i, j+1].currentText()
        # If same profile selected, reload only if the set file changed or there are no sources
        current_set = getattr(self.mainWindow, 'current_set_filename', '')
        already_loaded_for_set = getattr(self, 'profile_loaded_set_filename', None)
        if new_profile == self.current_profile and already_loaded_for_set == current_set and self.graphs.topLevelItemCount() > 0:
            # nothing to do
            return
        else:

            self.graphs.clear()
            typed_ppm = self.ppm_field.text().strip()      # a profile with a blank PPM must not undo a typed one

            if new_profile == 'None':
                self.mainWindow.Graph_axis.clear()

                self.newData.mouse_signal.emit('create')

                self.newData.lr_signal.emit(
                    'create')  # this will create the linear region selector since we cleared it above

                self.current_profile = new_profile
                return

            with open(self.profile_filename, 'r+') as f:
                profiles = json.load(f)

            sources = profiles[new_profile]
            for source in sources:
                option_index = 0
                new_item = QtWidgets.QTreeWidgetItem()
                for option in self.graph_header_options:
                    if option == '' or any((x in option for x in ['Load Data Profile', 'Save'])):
                        continue
                    for source_option, source_value in source.items():
                        if option == source_option:
                            new_item.setText(option_index, source_value)
                            option_index += 1
                            break
                # If this source is 'Speed', ensure matching .pos exists for current set
                try:
                    session_path, set_filename = os.path.split(self.mainWindow.current_set_filename)
                    session = os.path.splitext(set_filename)[0]
                except Exception:
                    session_path = None
                    session = None

                src_val = source.get('Source:', '') if isinstance(source, dict) else ''
                if isinstance(src_val, str) and 'Speed' in src_val:
                    # require a .pos file matching session
                    if session_path and session:
                        pos_path = os.path.join(session_path, f"{session}.pos")
                        if not os.path.exists(pos_path):
                            QtWidgets.QMessageBox.information(
                                self.mainWindow,
                                "Missing .pos",
                                f"Profile contains Speed source but no matching .pos file found for set:\n{self.mainWindow.current_set_filename}\nSkipping Speed source."
                            )
                            # skip adding this Speed source
                            continue
                    else:
                        QtWidgets.QMessageBox.information(
                            self.mainWindow,
                            "Missing .set",
                            "A valid .set file is required to load Speed sources."
                        )
                        continue

                    if typed_ppm and parse_ppm(typed_ppm)[1] is None:
                        for column in range(new_item.columnCount()):
                            if self.graphs.headerItem().text(column).startswith('PPM') and not new_item.text(column):
                                new_item.setText(column, typed_ppm)

                self.graphs.addTopLevelItem(new_item)

            # setting the new current profile
            self.current_profile = new_profile
            # remember which set file this profile was applied to
            try:
                self.profile_loaded_set_filename = self.mainWindow.current_set_filename
            except Exception:
                self.profile_loaded_set_filename = None

            self.ActiveSourceSignal.myGUI_signal.emit('update')
            # Re-plot synchronously to keep the view updated
            try:
                self.Plot()
            except Exception:
                pass
            
            # Auto-add .pos file (Speed) if available and not already in profile
            try:
                session_path, set_filename = os.path.split(self.mainWindow.current_set_filename)
                session = os.path.splitext(set_filename)[0]
                pos_path = os.path.join(session_path, f"{session}.pos")
                
                if os.path.exists(pos_path):
                    # Check if Speed source already exists in loaded sources
                    speed_exists = False
                    for i in range(self.graphs.topLevelItemCount()):
                        item = self.graphs.topLevelItem(i)
                        if item:
                            for option, position in self.graph_header_option_positions.items():
                                if 'source' in option.lower():
                                    src_col = position[1]
                                    break
                            source_text = item.text(src_col) if src_col is not None else ''
                            if 'Speed' in source_text:
                                speed_exists = True
                                break
                    
                    # Add Speed if not already present
                    if not speed_exists:
                        # Find source combobox
                        for option, position in self.graph_header_option_positions.items():
                            if 'source' in option.lower():
                                source_combo = self.graph_header_option_fields[position[0], position[1] + 1]
                                # Set to Speed
                                for idx in range(source_combo.count()):
                                    if 'speed' == source_combo.itemText(idx).lower():
                                        source_combo.setCurrentIndex(idx)
                                        self.validateSource('add')
                                        break
                                break
            except Exception:
                pass

    def deleteProfile(self):
        for option, (i, j) in self.graph_header_option_positions.items():
            if 'Load Data' in option:
                break

        profile = self.current_profile
        if profile == 'None':
            return
        else:
            self.graph_header_option_fields[i, j + 1].removeItem(
                self.graph_header_option_fields[i, j + 1].currentIndex())

            with open(self.profile_filename, 'r+') as f:
                profiles = json.load(f)

            profiles.pop(self.current_profile)

            with open(self.profile_filename, 'w') as f:
                json.dump(profiles, f)

    def mousePress(self, event):

        event = event[0]
        if event.button() == QtCore.Qt.LeftButton:
            mousePoint = self.mainWindow.vb.mapSceneToView(event.scenePos())

            self.keydown_position = (mousePoint.x(), mousePoint.y())
            self.remove_lines()  # remove any existing lines

            if not hasattr(self.mainWindow, 'graph_max'):
                return

            # A click is for inspecting a time point for T-F analysis.
            # It should not clear the user's drag-selection (LinearRegionItem).
            # The drag-selection is cleared when a new drag is initiated.

            # create a black vertical line
            self.lines = pg.InfiniteLine(pos=mousePoint.x(), angle=90, movable=False, pen=(0, 0, 0))

            # add the line to the plot
            self.mainWindow.Graph_axis.addItem(self.lines)
            self.selected_time = mousePoint.x()
            self.RePlotTFSignal.myGUI_signal.emit('RePlot')

    def getActiveSources(self):

        activeSources = []
        for item_count in range(self.graphs.topLevelItemCount()):
            item = self.graphs.topLevelItem(item_count)
            option_index = 0
            for option in self.graph_header_options:
                if option == '' or any((x in option for x in ['Load Data Profile', 'Save'])):
                    continue

                if option == 'Source:':
                    value = item.data(option_index, 0)
                    if value not in activeSources:
                        activeSources.append(value)
                    option_index += 1
                    break
                else:
                    option_index += 1

        return activeSources


class ProfileNameDialog(QtWidgets.QDialog):

    def __init__(self, parent=None):
        super(ProfileNameDialog, self).__init__(parent)

        profileNameLabel = QtWidgets.QLabel("Profile Name:")
        self.profileNameEdit = QtWidgets.QLineEdit()

        self.setWindowTitle('Save Profile As:')

        profileDialogText = QtWidgets.QLabel('In the text field, please name the profile\n' +
                                         'that you want to save, or press Cancel.')

        buttonBox = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok |
                                           QtWidgets.QDialogButtonBox.Cancel)

        buttonBox.accepted.connect(self.accept)
        buttonBox.rejected.connect(self.reject)

        widget_layout = QtWidgets.QHBoxLayout()
        widget_layout.addWidget(profileNameLabel)
        widget_layout.addWidget(self.profileNameEdit)

        btn_layout = QtWidgets.QHBoxLayout()
        btn_layout.addWidget(buttonBox)

        layout = QtWidgets.QVBoxLayout()
        layout.addWidget(profileDialogText)
        layout.addLayout(widget_layout)
        layout.addLayout(btn_layout)

        self.setLayout(layout)

    def getFilename(self):
        return self.profileNameEdit.text()

    @staticmethod
    def returnFilename(parent=None):
        dialog = ProfileNameDialog(parent)
        result = dialog.exec_()
        if result == QtWidgets.QDialog.Accepted:
            return dialog.getFilename()
        else:
            return None


def findfile(filename, search_directory, directory_search_max=3):
    avoid_directories = ['IniFiles', 'LogFiles', 'SpikeData', 'EEGAnalysis', 'CorrelationImages',
                         'PhaseLock']
    directories_searched = 0
    searched_directories = []
    filename_fullpath = ''

    while directories_searched < directory_search_max and filename_fullpath == '':
        for root, _, files in os.walk(search_directory, topdown=False):
            if len(files) == 0:
                continue
            if any(avoid_directories[i] in root for i in range(len(avoid_directories))):
                continue
            if len([file for file in searched_directories if file == root]) > 0:
                continue
            else:
                searched_directories.append(root)

            filename_match = [file for file in files if filename in file]
            if len(filename_match) == 0:
                continue
            else:
                filename_fullpath = os.path.join(root, filename)
                break

    directories_searched += 1
    search_directory = os.path.dirname(search_directory)

    return filename_fullpath


class custom_vlines(pg.GraphicsObject):

    def __init__(self, x, min_y, max_y, pen=None, **kwargs):
        pg.GraphicsObject.__init__(self)

        self.x = x
        self.min_y = min_y
        self.max_y = max_y

        self.kwargs = kwargs

        self.maxRange = [None, None]
        self.moving = False
        self.movable = False
        self.mouseHovering = False

        if pen is None:
            self.pen = (200, 200, 100)

        self.setPen(pen, **kwargs)
        self.currentPen = self.pen

    def setPen(self, *args, **kwargs):
        self.pen = pg.mkPen(*args, **kwargs)
        if not self.mouseHovering:
            self.currentPen = self.pen
            self.update()

    def setHoverPen(self, *args, **kwargs):
        self.hoverPen = pg.mkPen(*args, **kwargs)

    def boundingRect(self):
        br = self.viewRect()
        return br.normalized()

    def paint(self, p, *args):
        p.setPen(self.currentPen)
        for value in self.x:
            p.drawLine(pg.Point(value, self.min_y), pg.Point(value, self.max_y))

    def dataBounds(self, axis, frac=1.0, orthoRange=None):
        if axis == 0:
            return None   # x axis should never be auto-scaled
        else:
            return (0, 0)


class ProgressWindow(QtWidgets.QWidget):

    def __init__(self):
        super(ProgressWindow, self).__init__()
