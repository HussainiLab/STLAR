from core.TFA_Functions import stran_psd
from scipy.signal import hilbert
from scipy.interpolate import RectBivariateSpline
from core.GUI_Utils import Worker, CustomViewBox, background, confirm_long_window, LONG_WINDOW_MS
import os
import numpy as np
import core.filtering as filt
from core.GUI_Utils import center
import pyqtgraph as pg
import matplotlib
from matplotlib.colors import ColorConverter
from pyqtgraph.Qt import QtCore, QtWidgets

# Import Signal and Slot from the Qt backend
try:
    from PyQt5.QtCore import pyqtSignal, pyqtSlot, QObject
except ImportError:
    try:
        from PyQt6.QtCore import pyqtSignal, pyqtSlot, QObject
    except ImportError:
        from PySide6.QtCore import Signal as pyqtSignal, Slot as pyqtSlot, QObject

from scipy import interpolate
import time


class update_plots_signal(QObject):
    """This is a custom plot signal class so we can replot from the main thread"""
    mysignal = pyqtSignal(str, object, object)


class PltWidget(pg.PlotWidget):
    """
    Subclass of PlotWidget created so that we can have a custom viewBox with our own menu on right click
    """
    def __init__(self, window, parent=None):
        """
        Constructor of the widget
        """
        super(PltWidget, self).__init__(parent, viewBox=CustomViewBox(window, self))


def jet_lut(n=10000):
    """(n, 3) uint8 lookup table of matplotlib's 'jet' colormap resampled to n colours.

    Same values as the former `cm.get_cmap('jet', n)`, which matplotlib 3.11 removed (the HFO GUI then crashed at
    start-up); `matplotlib.colormaps[...].resampled` exists since matplotlib 3.6.
    """
    cmap = matplotlib.colormaps['jet'].resampled(n)
    to_rgb = ColorConverter().to_rgb
    return np.array([[c * 255 for c in to_rgb(cmap(i))] for i in range(n)], dtype=np.uint8)


class TFPlotWindow(QtWidgets.QWidget):
    """This class provides the window for the Time Frequency Plots (Stockwell Transform)"""

    def __init__(self, main, settings):

        """This method will populate the window with the graphs, forms, buttons, widgets, etc, etc"""
        super(TFPlotWindow, self).__init__()
        background(self)

        # sets plots to white background and black foreground
        pg.setConfigOption('background', 'w')
        pg.setConfigOption('foreground', 'k')
        pg.setConfigOptions(antialias=True)

        self.jet_lut = jet_lut(10000)

        self.source_filename = None
        self.mainWindow = main
        self.settingsWindow = settings

        self.setWindowTitle("Time-Frequency Plots window")  # sets the title of the window

        self.newData = update_plots_signal()
        self.newData.mysignal.connect(self.update_plots)

        tabs = QtWidgets.QTabWidget()
        tfa_tab = QtWidgets.QWidget()
        psd_tab = QtWidgets.QWidget()
        # graphs - TFA Tab

        RawGraphLabel = QtWidgets.QLabel("Raw Graph:")
        self.RawGraphAxis = PltWidget(self)
        self.RawGraphAxis.hideButtons()
        self.RawGraphAxis.setMouseEnabled(x=False, y=False)  # disables the mouse interactions
        RawGraphLayout = QtWidgets.QVBoxLayout()
        RawGraphLayout.addWidget(RawGraphLabel)
        RawGraphLayout.addWidget(self.RawGraphAxis)

        FilteredGraphLabel = QtWidgets.QLabel("Filtered Graph:")
        self.FilteredGraphAxis = PltWidget(self)
        self.FilteredGraphAxis.hideButtons()
        self.FilteredGraphAxis.setMouseEnabled(x=False, y=False) # disables the mouse interactions

        FilteredGraphLayout = QtWidgets.QVBoxLayout()
        FilteredGraphLayout.addWidget(FilteredGraphLabel)

        FilteredGraphLayout.addWidget(self.FilteredGraphAxis)

        STransformGraph = QtWidgets.QLabel("Stockwell Transform:")

        self.STransformGraphAxis = PltWidget(self)
        self.STransformGraphAxis.hideButtons()
        self.STransformGraphAxis.setMouseEnabled(x=False, y=False) # disables the mouse interactions

        STransformGraphLayout = QtWidgets.QVBoxLayout()
        STransformGraphLayout.addWidget(STransformGraph)

        STransformGraphLayout.addWidget(self.STransformGraphAxis)

        # graphs - psd tab

        # self.PSDGraphAxis = pg.PlotWidget()
        self.PSDGraphAxis = PltWidget(self)
        self.PSDGraphAxis.hideButtons()
        self.PSDGraphAxis.setMouseEnabled(x=False, y=False)  # disables the mouse interactions

        # self.PSDLogGraphAxis = pg.PlotWidget()
        self.PSDLogGraphAxis = PltWidget(self)
        self.PSDLogGraphAxis.hideButtons()
        self.PSDLogGraphAxis.setMouseEnabled(x=False, y=False)  # disables the mouse interactions

        graph_layout = QtWidgets.QVBoxLayout()
        graph_layout.addWidget(self.PSDGraphAxis)
        graph_layout.addWidget(self.PSDLogGraphAxis)

        # Button Layout
        source_combo_label = QtWidgets.QLabel("Source:")

        active_sources = settings.getActiveSources()

        self.source_combo = QtWidgets.QComboBox()
        self.source_combo.setEditable(True)
        self.source_combo.lineEdit().setReadOnly(True)
        self.source_combo.lineEdit().setAlignment(QtCore.Qt.AlignHCenter)
        self.source_combo.currentIndexChanged.connect(self.changeSources)
        self.source_combo.setSizePolicy(QtWidgets.QSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed))
        self.source_combo.addItem("None")
        for item in active_sources:
            self.source_combo.addItem(item)

        # Auto-select first active source if available
        if len(active_sources) > 0:
            # Index 0 is "None", so select the first real source
            self.source_combo.setCurrentIndex(1)
            # Populate fields and plot synchronously
            self.changeSources()
        else:
            self.source_combo.setCurrentIndex(0)

        source_layout = QtWidgets.QHBoxLayout()
        source_layout.addWidget(source_combo_label)
        source_layout.addWidget(self.source_combo)

        self.hide_btn = QtWidgets.QPushButton("Hide")

        self.replot_btn = QtWidgets.QPushButton("Re-Plot")
        self.replot_btn.clicked.connect(self.replotClicked)

        button_layout = QtWidgets.QHBoxLayout()
        for btn in [self.replot_btn, self.hide_btn]:
            button_layout.addWidget(btn)

        filter_layout = QtWidgets.QHBoxLayout()

        filter_layout_label = QtWidgets.QLabel("<b>Filtered Signal Parameters:<b>")

        low_freq_layout = QtWidgets.QHBoxLayout()
        low_freq_label = QtWidgets.QLabel('Low Freq(Hz):')
        self.low_frequency = QtWidgets.QLineEdit()
        self.lower_cutoff = 0
        self.low_frequency.setText(str(self.lower_cutoff))

        self.low_frequency.setAlignment(QtCore.Qt.AlignHCenter)
        self.low_frequency.textChanged.connect(self.filterFrequencyChange)
        low_freq_layout.addWidget(low_freq_label)
        low_freq_layout.addWidget(self.low_frequency)

        high_freq_layout = QtWidgets.QHBoxLayout()
        high_freq_label = QtWidgets.QLabel('High Freq(Hz):')
        self.high_frequency = QtWidgets.QLineEdit()
        self.upper_cutoff = 500
        self.high_frequency.setText(str(self.upper_cutoff))
        self.high_frequency.setAlignment(QtCore.Qt.AlignHCenter)
        self.high_frequency.textChanged.connect(self.filterFrequencyChange)
        high_freq_layout.addWidget(high_freq_label)
        high_freq_layout.addWidget(self.high_frequency)

        filter_layout.addWidget(filter_layout_label)
        filter_layout.addLayout(low_freq_layout)
        filter_layout.addLayout(high_freq_layout)

        # stockwell parameters

        stockwell_layout = QtWidgets.QHBoxLayout()
        stockwell_layout_label = QtWidgets.QLabel("<b>Stockwell Parameters:<b>")

        stockwell_min_freq_label = QtWidgets.QLabel("Low Freq(Hz):")
        self.stockwell_min_freq = QtWidgets.QLineEdit()
        self.stockwell_min_freq.setAlignment(QtCore.Qt.AlignHCenter)
        self.stockwell_min_freq.setText('0')
        stockwell_min_freq_layout = QtWidgets.QHBoxLayout()
        stockwell_min_freq_layout.addWidget(stockwell_min_freq_label)
        stockwell_min_freq_layout.addWidget(self.stockwell_min_freq)

        stockwell_max_freq_label = QtWidgets.QLabel("High Freq(Hz):")
        self.stockwell_max_freq = QtWidgets.QLineEdit()
        self.stockwell_max_freq.setAlignment(QtCore.Qt.AlignHCenter)
        self.stockwell_max_freq.setText('500')
        stockwell_max_freq_layout = QtWidgets.QHBoxLayout()
        stockwell_max_freq_layout.addWidget(stockwell_max_freq_label)
        stockwell_max_freq_layout.addWidget(self.stockwell_max_freq)

        self.stockwell_window_size = QtWidgets.QLineEdit()
        self.stockwell_window_size.setText('250')
        self.stockwell_window_size.setAlignment(QtCore.Qt.AlignHCenter)
        stockwell_window_size_label = QtWidgets.QLabel("Window Size(ms):")
        stockwell_window_size_layout = QtWidgets.QHBoxLayout()
        stockwell_window_size_layout.addWidget(stockwell_window_size_label)
        stockwell_window_size_layout.addWidget(self.stockwell_window_size)

        stockwell_notch_filter_label = QtWidgets.QLabel("Notch Filter Frequency(Hz):")
        self.stockwell_notch_filter = QtWidgets.QComboBox()
        for item in ['None', '60', '50']:
            self.stockwell_notch_filter.addItem(item)

        # sets 60 Hz as the starting
        self.stockwell_notch_filter.setCurrentIndex(self.stockwell_notch_filter.findText("60"))
        stockwell_notch_filter_layout = QtWidgets.QHBoxLayout()
        stockwell_notch_filter_layout.addWidget(stockwell_notch_filter_label)
        stockwell_notch_filter_layout.addWidget(self.stockwell_notch_filter)

        stockwell_layout.addWidget(stockwell_layout_label)
        stockwell_layout.addLayout(stockwell_window_size_layout)
        stockwell_layout.addLayout(stockwell_min_freq_layout)
        stockwell_layout.addLayout(stockwell_max_freq_layout)
        stockwell_layout.addLayout(stockwell_notch_filter_layout)

        # ------------ tf settings layout -----------

        tf_settings_layout = QtWidgets.QVBoxLayout()
        tf_settings_layout.addLayout(source_layout)
        tf_settings_layout.addLayout(filter_layout)
        tf_settings_layout.addLayout(stockwell_layout)

        # ------------------ tfa tab layout ------------------------------

        layout_order = [tf_settings_layout, RawGraphLayout, FilteredGraphLayout, STransformGraphLayout]

        layout_tf = QtWidgets.QVBoxLayout()
        for order in layout_order:
            if 'Layout' in order.__str__():
                layout_tf.addLayout(order)
            else:
                layout_tf.addWidget(order)

        # ------------- psd tab layout------------

        layout_order = [graph_layout]

        layout_psd = QtWidgets.QVBoxLayout()
        for order in layout_order:
            if 'Layout' in order.__str__():
                layout_psd.addLayout(order)
            else:
                layout_psd.addWidget(order)

        # --------- window layout ----------

        tfa_tab.setLayout(layout_tf)
        psd_tab.setLayout(layout_psd)

        tabs.addTab(tfa_tab, 'TFA Tab')
        tabs.addTab(psd_tab, 'PSD Tab')

        window_layout = QtWidgets.QVBoxLayout()
        window_layout.addWidget(tabs)
        window_layout.addLayout(button_layout)

        self.setLayout(window_layout)

        self.replot_thread = QtCore.QThread()
        self.plot_thread = QtCore.QThread()

        center(self)

    def replotClicked(self, *args):
        """Re-Plot button: plot, or say why nothing can be plotted."""
        problem = None
        if not self.mainWindow.GraphLoaded:
            problem = "Import a .set file first."
        elif self.source_filename is None or self.source_filename not in self.settingsWindow.loaded_sources:
            problem = "Choose an LFP source (.egf or .eeg) in this window."
        if problem:
            QtWidgets.QMessageBox.information(self, "Nothing to Plot", problem)
            return
        self.Plot()

    def _time_to_plot(self):
        """Time (s) to analyse: the point clicked, region dragged or event selected if it is in view in the main window,
        else the middle of what the main window shows. (Without a click nothing was plotted before version 1.0.)"""
        x0, x1 = self.mainWindow.Graph_axis.vb.viewRange()[0]
        selected = self.settingsWindow.selected_time
        if selected is not None and x0 <= selected <= x1:
            return float(selected)
        duration = len(self.raw_data) / self.Fs
        return float(min(max((x0 + x1) / 2, 0), duration))

    def _window_accepted(self):
        """A Stockwell window above 10 s is used only after a warning (asked once per value)."""
        try:
            window_ms = float(self.stockwell_window_size.text())
        except ValueError:
            return True
        if window_ms <= LONG_WINDOW_MS or window_ms == getattr(self, '_confirmed_window', None):
            return True
        try:
            rows = max(float(self.stockwell_max_freq.text()) - float(self.stockwell_min_freq.text()), 1)
        except ValueError:
            rows = None
        if confirm_long_window(self, window_ms, self.settingsWindow.loaded_sources[self.source_filename][1], rows):
            self._confirmed_window = window_ms
            return True
        self.stockwell_window_size.setText('250')
        return False

    def Plot(self):

        if not self.mainWindow.GraphLoaded:
            return

        if self.source_filename is not None:

            if self.source_filename not in self.settingsWindow.loaded_sources:
                return

            if not self._window_accepted():
                return

            # raw_data: the source after the notch filter, computed once per source and notch frequency (it was
            # filtered again on every Re-Plot)
            notch_filter_frequency = self.stockwell_notch_filter.currentText()
            if len(self.raw_data) == 0 or self._notch_used != notch_filter_frequency:
                self.raw_data, self.Fs = self.settingsWindow.loaded_sources[self.source_filename]
                if notch_filter_frequency != 'None':
                    self.raw_data = filt.notch_filt(self.raw_data, self.Fs, freq=int(notch_filter_frequency), band=10,
                                                    order=3)
                self._notch_used = notch_filter_frequency
                self.filtered_data = []

            if self.upper_cutoff > self.Fs/2:
                self.upper_cutoff = self.Fs/2
                self.high_frequency.setText(str(self.upper_cutoff))

            if self.lower_cutoff < 0:
                self.lower_cutoff = 0
                self.low_frequency.setText(str(self.lower_cutoff))

            # filter the data if it is not already filtered
            if isinstance(self.filtered_data, list) or (hasattr(self.filtered_data, 'size') and self.filtered_data.size == 0):

                if self.lower_cutoff != 0 and self.upper_cutoff != self.Fs/2:
                    self.filtered_data = filt.iirfilt(bandtype='band', data=self.raw_data, Fs=self.Fs,
                                                                Wp=self.lower_cutoff, Ws=self.upper_cutoff,
                                                 order=3, automatic=0, Rp=3, As=60, filttype='butter',
                                                 showresponse=0)
                elif self.lower_cutoff == 0:
                    self.filtered_data = filt.iirfilt(bandtype='low', data=self.raw_data, Fs=self.Fs,
                                                                Wp=self.upper_cutoff,
                                                                order=3, automatic=0, Rp=3, As=60, filttype='butter',
                                                                showresponse=0)

                elif self.upper_cutoff == self.Fs/2:
                    self.filtered_data = filt.iirfilt(bandtype='high', data=self.raw_data, Fs=self.Fs,
                                                                Wp=self.lower_cutoff,
                                                                order=3, automatic=0, Rp=3, As=60, filttype='butter',
                                                                showresponse=0)

            self.plotted_time = self._time_to_plot()
            selected_time = np.rint(self.Fs * self.plotted_time)  # convert seconds to sample index

            # get the window_size
            try:
                if float(self.stockwell_window_size.text())/1000 < 1:
                    enforced_1s = True
                    windowsize_1s = 1*self.Fs  # make the minimum 1 second
                    windowsize = self.Fs * float(self.stockwell_window_size.text()) / 1000  # indices
                else:
                    enforced_1s = False
                    windowsize = self.Fs * float(self.stockwell_window_size.text())/1000  # indices

            except ValueError:
                return

            # center the plot around the selected point

            plot_window_min = np.rint(selected_time - windowsize/2)
            plot_window_max = np.rint(selected_time + windowsize/2)

            if enforced_1s:
                plot_window_min_1s = np.rint(selected_time - windowsize_1s/2)
                plot_window_max_1s = np.rint(selected_time + windowsize_1s/2)

                if plot_window_min_1s < 0:
                    plot_window_min_1s = 0
                    plot_window_max_1s = np.rint(windowsize_1s)

                elif plot_window_max_1s > len(self.raw_data) - 1:
                    plot_window_max_1s = len(self.raw_data) - 1
                    plot_window_min_1s = np.rint(plot_window_max_1s - windowsize_1s)

                else:
                    pass

            if plot_window_min < 0:
                plot_window_min = 0
                plot_window_max = np.rint(windowsize)

            elif plot_window_max > len(self.raw_data)-1:
                plot_window_max = len(self.raw_data)-1
                plot_window_min = np.rint(plot_window_max - windowsize)

            else:
                pass

            # sample numbers, used as slice limits below
            plot_window_min, plot_window_max = (int(v) for v in (plot_window_min, plot_window_max))

            if enforced_1s:
                plot_window_min_1s, plot_window_max_1s = (int(v) for v in (plot_window_min_1s, plot_window_max_1s))

            t = (1000 / self.Fs) * np.arange(plot_window_min, plot_window_max + 1)  # ms

            # timeseries = self.filtered_data[plot_window_min:plot_window_max + 1]
            timeseries = self.raw_data[plot_window_min:plot_window_max + 1]
            timeseries = timeseries - np.mean(timeseries)
            t_min = np.amin(t)
            t_max = np.amax(t)

            if enforced_1s:
                timeseries_1s = self.raw_data[plot_window_min_1s:plot_window_max_1s + 1]
                timeseries_1s = timeseries_1s - np.mean(timeseries_1s)

            filtered_data = self.filtered_data[plot_window_min:plot_window_max + 1]

            analytic_signal = hilbert(filtered_data)
            envelope = np.absolute(analytic_signal)

            self.newData.mysignal.emit('Raw', t, timeseries)
            self.newData.mysignal.emit('Filtered', t, np.vstack((filtered_data, envelope)))

            try:
                minfreq = int(self.stockwell_min_freq.text())
                maxfreq = int(self.stockwell_max_freq.text())
            except ValueError:
                return

            try:
                if not enforced_1s:
                    power, phase, f = stran_psd(timeseries, self.Fs, minfreq=minfreq, maxfreq=maxfreq, output_Fs=1)
                else:
                    power, phase, f = stran_psd(timeseries_1s, self.Fs, minfreq=minfreq, maxfreq=maxfreq, output_Fs=1)

                    window_diff = plot_window_max - plot_window_min
                    start = plot_window_min-plot_window_min_1s
                    stop = start + window_diff+1
                    power = power[:, start:stop]

            except MemoryError:
                self.mainWindow.choice = ''
                self.mainWindow.ErrorDialogue.myGUI_signal.emit('MemoryError')

                while self.mainWindow.choice == '':
                    time.sleep(0.1)

                return

            self.newData.mysignal.emit('T-F', t, np.hstack((power, f.reshape((-1, 1)))))

            PSD = power[:, int(np.trunc(power.shape[1] / 2))]
            PSD = np.absolute(PSD)**2  # need to square the magnitude to get power spectral density
            # Add small epsilon to avoid log10(0) and handle invalid values
            epsilon = np.finfo(float).eps
            PSDlog10 = np.multiply(np.log10(PSD + epsilon), 10)

            self.newData.mysignal.emit('PSD', f, PSD)
            self.newData.mysignal.emit('PSDLog', f, PSDlog10)

    def updateActiveSources(self):
        """This method updates the source combobox depending on the sources that are within the QTreeWidget within
        the GraphSettingsWindow object"""

        active_sources = self.settingsWindow.getActiveSources()  # get the list of source names within the QTreeWidget

        # get the list of current sources that are listed in the QCombobox
        current_sources = [self.source_combo.itemText(i) for i in range(self.source_combo.count())]

        # add items that are in active_sources but not in current_sources

        add_items = []
        [add_items.append(item) for item in active_sources if item not in current_sources]

        for item in add_items:
            current_sources.append(item)
            self.source_combo.addItem(item)

        # remove items that are in current_sources that are not in active_sources

        remove_items = []
        [remove_items.append(item) for item in current_sources if item not in active_sources]

        for item in remove_items:
            self.source_combo.removeItem(self.source_combo.findText(item))

        # Ensure selection remains valid; auto-select first active source if needed
        current_text = self.source_combo.currentText()
        if current_text not in active_sources:
            if len(active_sources) > 0:
                idx = self.source_combo.findText(active_sources[0])
                if idx >= 0:
                    self.source_combo.setCurrentIndex(idx)
                    self.changeSources()
            else:
                none_idx = self.source_combo.findText("None")
                if none_idx >= 0:
                    self.source_combo.setCurrentIndex(none_idx)
                self.source_filename = None
                self.clearPlots()

    def changeSources(self):
        """This method will populate the appropriate values in the T-F window forms and runs whenever
        the user changes sources (mainly for if it changes between .egf and .eeg value files)"""
        graph_source = self.source_combo.currentText()

        if not hasattr(self.mainWindow, 'current_set_filename'):
            return

        session_path, set_filename = os.path.split(self.mainWindow.current_set_filename)
        session = os.path.splitext(set_filename)[0]
        source_filename = os.path.join(session_path, '%s%s' % (session, graph_source))

        if not os.path.exists(source_filename):
            self.source_filename = None
            return

        else:
            self.source_filename = source_filename
            if '.egf' in source_filename:
                self.low_frequency.setText('80')
                self.high_frequency.setText('500')
                self.stockwell_max_freq.setText('500')
                self.stockwell_min_freq.setText('80')
            elif '.eeg' in source_filename:
                self.low_frequency.setText('4')
                self.high_frequency.setText('12')
                self.stockwell_max_freq.setText('125')
                self.stockwell_min_freq.setText('0')

            self.raw_data = []
            self.filtered_data = []
            # Synchronous plot for reliability across Qt backends
            self.Plot()

    def RePlot(self):
        """This method will start a thread which will replot the data"""
        # Re-plot synchronously to avoid backend type mismatches
        self.Plot()

    def filterFrequencyChange(self):
        """This method will update the attribute relating to the upper and lower cutoff values"""
        try:
            self.lower_cutoff = int(self.low_frequency.text())
            self.upper_cutoff = int(self.high_frequency.text())

            self.filtered_data = []
        except ValueError:
            return

    def clearPlots(self):
        """This method will clear the plots and data associated with it so that when a user selects a new
        .set file, nothing remainds from the previous graph"""
        self.raw_data = []
        self.filtered_data = []

        self.FilteredGraphAxis.clear()
        self.RawGraphAxis.clear()
        self.STransformGraphAxis.clear()

        self.PSDGraphAxis.clear()
        self.PSDLogGraphAxis.clear()

    def update_plots(self, source, x, y):
        """A method used to update the plots, a custom signal will initiate this to avoid updating the main
        thread from an alternate thread"""

        if source == 'PSD':
            # update the PSD graph
            self.PSDGraphAxis.plot(x, y, clear=True, pen=(0, 0, 255), width=3)
            self.PSDGraphAxis.setXRange(np.amin(x), np.amax(x), padding=0)
            self.PSDGraphAxis.setLabel('left', "PSD", units='uV**2/Hz')
            self.PSDGraphAxis.setLabel('bottom', "Frequency", units='Hz')

        elif source == 'PSDLog':
            # update the 10Log10 PSD graph
            self.PSDLogGraphAxis.plot(x, y, clear=True, pen=(0, 0, 255), width=3)
            self.PSDLogGraphAxis.setXRange(np.amin(x), np.amax(x), padding=0)
            self.PSDLogGraphAxis.setLabel('left', "PSD", units='10log10(uV**2/Hz)')
            self.PSDLogGraphAxis.setLabel('bottom', "Frequency", units='Hz')

        elif source == 'Raw':
            # update the raw graph (top graph)
            self.RawGraphAxis.plot(x/1000, y, clear=True, pen=(0, 0, 255), width=3)
            vLine = pg.InfiniteLine(pos=self.plotted_time, angle=90, movable=False, pen=(0, 0, 0))
            self.RawGraphAxis.addItem(vLine,  ignoreBounds=True)
            self.RawGraphAxis.setXRange(np.amin(x)/1000, np.amax(x)/1000, padding=0)
            self.RawGraphAxis.setLabel('left', "Amplitude", units='uV')
            self.RawGraphAxis.setLabel('bottom', "Time", units='s')

        elif source == 'Filtered':
            # update the filtered graph (middle graph)
            self.FilteredGraphAxis.plot(x/1000, y[0, :], clear=True, pen=(0, 0, 255), width=3)  # plotting filtered data
            self.FilteredGraphAxis.plot(x/1000, y[1, :], pen=(255, 0, 0), width=3)  # plotting the hilbert transform
            vLine = pg.InfiniteLine(pos=self.plotted_time, angle=90, movable=False, pen=(0, 0, 0))
            self.FilteredGraphAxis.addItem(vLine, ignoreBounds=True)
            self.FilteredGraphAxis.setXRange(np.amin(x)/1000, np.amax(x)/1000, padding=0)
            self.FilteredGraphAxis.setLabel('left', "Amplitude", units='uV')
            self.FilteredGraphAxis.setLabel('bottom', "Time", units='s')

        elif source == 'T-F':
            # update the time frequency graph (bottom graph)
            power = y[:, :-1]
            freq = y[:, -1]

            # The following interpolation step was removed to significantly improve plotting speed.
            # pyqtgraph's ImageItem handles rendering efficiently without it.

            # colormap._init()
            # lut = (colormap._lut * 255).view(np.ndarray)  # Convert matplotlib colormap from 0-1 to 0 -255 for Qt
            self.STransformGraphAxis.clear()
            hm = pg.ImageItem()
            hm.setImage(power.T, lut=self.jet_lut)
            # hm.setLookupTable(lut)
            self.STransformGraphAxis.addItem(hm)

            vLine = pg.InfiniteLine(pos=self.plotted_time, angle=90, movable=False, pen=(255, 255, 255))
            vLine.setPen(style=QtCore.Qt.DashLine)
            hm.setRect(QtCore.QRectF(np.amin(x)/1000, np.amin(freq), (np.amax(x)-np.amin(x))/1000, np.amax(freq)-np.amin(freq)))

            self.STransformGraphAxis.addItem(vLine)
            self.STransformGraphAxis.setXRange(np.amin(x)/1000, np.amax(x)/1000, padding=0)
            self.STransformGraphAxis.setYRange(np.amin(freq), np.amax(freq), padding=0)
            self.STransformGraphAxis.setLabel('left', "Frequency", units='Hz')
            self.STransformGraphAxis.setLabel('bottom', "Time", units='s')


def plot(self):
    graph_source = self.source_combo.currentText()

    if not hasattr(self.mainWindow, 'current_set_filename'):
        return

    session_path, set_filename = os.path.split(self.mainWindow.current_set_filename)
    session = os.path.splitext(set_filename)[0]
    source_filename = os.path.join(session_path, '%s%s' % (session, graph_source))

    if not os.path.exists(source_filename):
        self.source_filename = None
        return

    else:
        self.source_filename = source_filename
        self.Plot()
