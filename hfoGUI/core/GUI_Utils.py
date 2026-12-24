import pyqtgraph as pg
from pyqtgraph.Qt import QtGui, QtCore, QtWidgets

# Import Signal, Slot, and QObject from the Qt backend
try:
    from PyQt5.QtCore import pyqtSignal, pyqtSlot, QObject
    from PyQt5.QtWidgets import QAction
except ImportError:
    try:
        from PyQt6.QtCore import pyqtSignal, pyqtSlot, QObject
        from PyQt6.QtGui import QAction
    except ImportError:
        from PySide6.QtCore import Signal as pyqtSignal, Slot as pyqtSlot, QObject
        from PySide6.QtGui import QAction

from pyqtgraph import exporters
import os
import time
import sys

project_name = 'STLAR'

# Folder of the hfoGUI package (this file is hfoGUI/core/GUI_Utils.py).
PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SETTINGS_DIR_ENV = 'STLAR_SETTINGS_DIR'

# Graph Settings profiles shipped with STLAR (were <repo>/settings/profiles.json until 2026-12-21). Written to the
# per-user settings folder when it has no profiles.json yet; they hold display filters only, no detection parameters.
DEFAULT_GRAPH_PROFILES = {'hfo+speed': [{'Source:': '.egf',
                'Filter Method:': 'butter',
                'Filter Type:': 'Bandpass',
                'Filter Order': '3',
                'Lower Cutoff (Hz):': '80',
                'Upper Cutoff (Hz):': '250',
                'Notch Filter (Hz):': '60 Hz',
                'Mark Peaks': 'No',
                'Gain (V/V):': '1',
                'Arena:': 'N/A',
                'PPM (pixels/meter):': '',
                'Hilbert:': 'No'},
               {'Source:': '.egf',
                'Filter Method:': 'butter',
                'Filter Type:': 'Bandpass',
                'Filter Order': '3',
                'Lower Cutoff (Hz):': '250',
                'Upper Cutoff (Hz):': '500',
                'Notch Filter (Hz):': '60 Hz',
                'Mark Peaks': 'No',
                'Gain (V/V):': '1',
                'Arena:': 'N/A',
                'PPM (pixels/meter):': '',
                'Hilbert:': 'No'},
               {'Source:': 'Speed',
                'Filter Method:': 'N/A',
                'Filter Type:': 'N/A',
                'Filter Order': 'N/A',
                'Lower Cutoff (Hz):': 'N/A',
                'Upper Cutoff (Hz):': 'N/A',
                'Notch Filter (Hz):': 'N/A',
                'Mark Peaks': 'N/A',
                'Gain (V/V):': '10',
                'Arena:': 'DarkRoom',
                'PPM (pixels/meter):': '',
                'Hilbert:': 'N/A'}],
 'hfo': [{'Source:': '.egf',
          'Filter Method:': 'butter',
          'Filter Type:': 'Bandpass',
          'Filter Order': '3',
          'Lower Cutoff (Hz):': '80',
          'Upper Cutoff (Hz):': '250',
          'Notch Filter (Hz):': '60 Hz',
          'Mark Peaks': 'No',
          'Gain (V/V):': '1',
          'Arena:': 'N/A',
          'PPM (pixels/meter):': '',
          'Hilbert:': 'No'},
         {'Source:': '.egf',
          'Filter Method:': 'butter',
          'Filter Type:': 'Bandpass',
          'Filter Order': '3',
          'Lower Cutoff (Hz):': '250',
          'Upper Cutoff (Hz):': '500',
          'Notch Filter (Hz):': '60 Hz',
          'Mark Peaks': 'No',
          'Gain (V/V):': '1',
          'Arena:': 'N/A',
          'PPM (pixels/meter):': '',
          'Hilbert:': 'No'}]}

# User-made files (not detection defaults) copied once from the pre-2026-12-21 settings folders, if present.
_MIGRATED_FILES = ('profiles.json', 'last_session.json')


def _legacy_settings_dirs():
    return [os.path.join(os.path.dirname(PACKAGE_DIR), 'settings'), os.path.join(os.getcwd(), 'settings')]


def _seed_settings_dir(path):
    """Fill a settings folder that lacks profiles.json / last_session.json: copy the user's own files from the old
    locations, else write the shipped Graph Settings profiles. The old *_params.json files are NOT copied: they held
    stale September 2026 detection values."""
    import json
    import shutil
    for name in _MIGRATED_FILES:
        target = os.path.join(path, name)
        if os.path.exists(target):
            continue
        for legacy in _legacy_settings_dirs():
            src = os.path.join(legacy, name)
            if os.path.isfile(src) and os.path.abspath(legacy) != os.path.abspath(path):
                try:
                    shutil.copy2(src, target)
                except OSError:
                    pass
                break
    target = os.path.join(path, 'profiles.json')
    if not os.path.exists(target):
        try:
            with open(target, 'w') as f:
                json.dump(DEFAULT_GRAPH_PROFILES, f)
        except OSError:
            pass


def user_settings_dir(create=True):
    """Folder holding the remembered GUI parameters (hilbert_params.json, ste_params.json, profiles.json, ...).

    One fixed per-user location, independent of the folder STLAR is launched from: ``%APPDATA%\\STLAR\\settings``
    on Windows, ``~/Library/Application Support/STLAR/settings`` on macOS, ``$XDG_CONFIG_HOME/STLAR/settings`` (or
    ``~/.config/STLAR/settings``) elsewhere. The environment variable STLAR_SETTINGS_DIR overrides it.

    Before 2026-12-21 the folder was ``<current working directory>/settings`` when STLAR was started from a folder
    named STLAR, else ``<folder of the launch script>/settings``. Starting the GUI from the repository root therefore
    picked up the repository's committed settings/*.json, which held September 2026 values (Hilbert 3.5 SD and
    4 peaks > 5 SD, STE 2.5, consensus 25 ms) and silently overrode the current defaults.
    """
    path = os.environ.get(SETTINGS_DIR_ENV, '').strip()
    if not path:
        if sys.platform.startswith('win'):
            base = os.environ.get('APPDATA') or os.path.join(os.path.expanduser('~'), 'AppData', 'Roaming')
        elif sys.platform == 'darwin':
            base = os.path.join(os.path.expanduser('~'), 'Library', 'Application Support')
        else:
            base = os.environ.get('XDG_CONFIG_HOME') or os.path.join(os.path.expanduser('~'), '.config')
        path = os.path.join(base, project_name, 'settings')
    if create:
        os.makedirs(path, exist_ok=True)
        _seed_settings_dir(path)
    return path


def ms_text(ms):
    """A time in ms as shown in the windows: at most 4 decimals, no trailing zeros (790.2083, 500)."""
    text = f'{float(ms):.4f}'
    return text.rstrip('0').rstrip('.')


def screen_share(window, wide, high):
    """(width, height) in whole pixels of a share of the screen, e.g. screen_share(self, 1 / 3, 1 / 3)."""
    return round(window.deskW * wide), round(window.deskH * high)


def background(self):  # defines the background for each window
    """providing the background info for each window"""
    # defining the directory filepaths (independent of the current working directory)
    self.PROJECT_DIR = PACKAGE_DIR  # hfoGUI package directory

    self.IMG_DIR = os.path.join(self.PROJECT_DIR, 'img')  # image directory
    self.CORE_DIR = os.path.join(self.PROJECT_DIR, 'core')  # core directory
    self.SETTINGS_DIR = user_settings_dir()  # per-user settings directory

    # Window icon disabled (image assets removed)
    screen = QtWidgets.QApplication.primaryScreen().availableGeometry()
    self.deskW, self.deskH = screen.width(), screen.height() #gets the window resolution
    self.setGeometry(0, 0, *screen_share(self, 1 / 2, 2 / 3))

    QtWidgets.QApplication.setStyle(QtWidgets.QStyleFactory.create('Fusion'))

    app = QtWidgets.QApplication.instance()
    if app and not getattr(app, "_custom_palette_applied", False):
        palette = QtGui.QPalette()
        palette.setColor(QtGui.QPalette.Window, QtGui.QColor(240, 240, 240))
        palette.setColor(QtGui.QPalette.WindowText, QtGui.QColor(25, 25, 25))
        palette.setColor(QtGui.QPalette.Base, QtGui.QColor(255, 255, 255))
        palette.setColor(QtGui.QPalette.AlternateBase, QtGui.QColor(230, 230, 230))
        palette.setColor(QtGui.QPalette.ToolTipBase, QtGui.QColor(245, 245, 245))
        palette.setColor(QtGui.QPalette.ToolTipText, QtGui.QColor(30, 30, 30))
        palette.setColor(QtGui.QPalette.Text, QtGui.QColor(25, 25, 25))
        palette.setColor(QtGui.QPalette.Button, QtGui.QColor(245, 245, 245))
        palette.setColor(QtGui.QPalette.ButtonText, QtGui.QColor(20, 20, 20))
        palette.setColor(QtGui.QPalette.BrightText, QtCore.Qt.red)
        palette.setColor(QtGui.QPalette.Link, QtGui.QColor(0, 122, 204))
        palette.setColor(QtGui.QPalette.Highlight, QtGui.QColor(0, 120, 215))
        palette.setColor(QtGui.QPalette.HighlightedText, QtCore.Qt.white)
        app.setPalette(palette)
        app.setStyleSheet("QToolTip { color: #202020; background-color: #f5f5f5; border: 1px solid #cccccc; }")
        app._custom_palette_applied = True


class Worker(QObject):
    # def __init__(self, main_window, thread):
    def __init__(self, function, *args, **kwargs):
        super(Worker, self).__init__()
        self.function = function
        self.args = args
        self.kwargs = kwargs
        self.start.connect(self.run)

    start = pyqtSignal(str)

    @pyqtSlot()
    def run(self):

        self.function(*self.args, **self.kwargs)


LONG_WINDOW_MS = 10000.0      # windows longer than this (10 s) are shown only after a warning


def confirm_long_window(parent, window_ms, fs=None, stockwell_rows_hz=None):
    """Ask before showing / analysing a window longer than LONG_WINDOW_MS; True to go on (default button: No).

    fs: sampling rate, to say how much data that is. stockwell_rows_hz: width of the Stockwell frequency range; its
    result is a complex frequency x time matrix, so the memory grows with the SQUARE of the window length."""
    seconds = float(window_ms) / 1000
    text = f"A window of {seconds:g} s is longer than {LONG_WINDOW_MS / 1000:g} s and can use a lot of memory"
    if fs and stockwell_rows_hz:
        gb = seconds * float(fs) * seconds * float(stockwell_rows_hz) * 16 / 1e9
        text += f": the Stockwell transform alone needs about {gb:,.1f} GB"
    elif fs:
        text += f": {seconds * float(fs):,.0f} samples per trace are drawn at once"
    text += ". STLAR may become slow or run out of memory.\n\nUse this window size anyway?"
    choice = QtWidgets.QMessageBox.question(parent, "Long Window", text,
                                            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                                            QtWidgets.QMessageBox.No)
    return choice == QtWidgets.QMessageBox.Yes


def center(self):
    """centers the window on the screen"""
    frameGm = self.frameGeometry()
    screen = QtWidgets.QApplication.primaryScreen().availableGeometry()
    centerPoint = screen.center()
    frameGm.moveCenter(centerPoint)
    self.move(frameGm.topLeft())


class Communicate(QObject):
    """A custom pyqtsignal so that errors and popups can be called from the threads
    to the main window"""
    myGUI_signal = pyqtSignal(str)
    
    def __init__(self, parent=None):
        super(Communicate, self).__init__(parent)


def find_consec(data):
    '''finds the consecutive numbers and outputs as a list'''
    consecutive_values = []  # a list for the output
    current_consecutive = [data[0]]

    if len(data) == 1:
        return [[data[0]]]

    for index in range(1, len(data)):

        if data[index] == data[index - 1] + 1:
            current_consecutive.append(data[index])

            if index == len(data) - 1:
                consecutive_values.append(current_consecutive)

        else:
            consecutive_values.append(current_consecutive)
            current_consecutive = [data[index]]

            if index == len(data) - 1:
                consecutive_values.append(current_consecutive)
    return consecutive_values


class CustomViewBox(pg.ViewBox):
    """
    Subclass of ViewBox
    """

    def __init__(self, window, item, parent=None):
        """
        Constructor of the CustomViewBox
        """
        super(CustomViewBox, self).__init__(parent)
        # self.plot = plot
        self.window = window
        self.item = item
        self.menu = None  # Override pyqtgraph ViewBoxMenu
        self.menu = self.getMenu()  # Create the menu

    def raiseContextMenu(self, ev):
        """
        Raise the context menu
        """
        if not self.menuEnabled():
            return
        menu = self.getMenu()
        pos  = ev.screenPos()
        menu.popup(QtCore.QPoint(pos.x(), pos.y()))

    def getMenu(self):
        """
        Create the menu
        """
        if self.menu is None:
            self.menu = QtWidgets.QMenu()
            self.save_plot = self.menu.addAction("Save Figure", self.export)
        return self.menu

    def export(self):
        # choose filename to save as
        save_filename, filename_ext = QtWidgets.QFileDialog.getSaveFileName(QtWidgets.QWidget(), 'Save Figure', '',
                                                          'PNG (*.png);;JPG (*.jpg);;TIF (*.tif);;GIF (*.gif)')

        if save_filename == '':
            return

        # create an exporter instance, as an argument give it
        # the item you wish to export

        if isinstance(self.item, pg.GraphicsLayoutWidget):
            # get the main plot which occurs at row=1, and column=0
            plotitem = self.item.getItem(1, 0)
            # turn off the infinite line marking where the cursor is
            self.window.mouse_vLine.hide()

            exporter = exporters.ImageExporter(plotitem)

            # set export parameters if needed
            # exporter.parameters()['width'] = 100  # (note this also affects height parameter)

            # save to file
            exporter.export(save_filename)

            self.window.mouse_vLine.show()

        elif isinstance(self.item, pg.PlotWidget):
            plotitem = self.item.getPlotItem()

            exporter = exporters.ImageExporter(plotitem)

            # set export parameters if needed
            # exporter.parameters()['width'] = 100  # (note this also affects height parameter)

            # save to file
            exporter.export(save_filename)


class PltWidget(pg.PlotWidget):
    """
    Subclass of PlotWidget
    """
    def __init__(self, parent=None):
        """
        Constructor of the widget
        """
        super(PltWidget, self).__init__(parent, viewBox=CustomViewBox())


@pyqtSlot()
def raise_w(new_window, old_window, source=''):
    """ raise the current window"""
    if 'ChooseFile' in str(new_window):

        if 'lfp' in source.lower():
            for key, val in old_window.main_window_field_positions.items():
                if 'LFP Filename' in key:
                    i, j = val
                    break
        elif 'eeg' in source.lower():
            for key, val in old_window.main_window_field_positions.items():
                if 'EEG Filename' in key:
                    i, j = val
                    break
        elif 'set' in source.lower():
            for key, val in old_window.main_window_field_positions.items():
                if 'Set Filename' in key:
                    i, j = val
                    break

        new_window.cur_file_e.setText(old_window.main_window_fields[i, j + 1].text())  # setting the current text field
        new_window.raise_()
        new_window.setWindowFlags(QtCore.Qt.WindowStaysOnTopHint)
        new_window.show()
        time.sleep(0.1)

    elif any(x in str(new_window) for x in ['Score',
                                            'GraphSettings',
                                            'TFPlot',
                                            'PSDPlot']):
        new_window.raise_()

        new_window.show()
        time.sleep(0.1)
    elif "Choose" in str(old_window):
        time.sleep(0.1)
        old_window.hide()
        return
    else:
        new_window.raise_()
        new_window.show()
        time.sleep(0.1)
        old_window.hide()


@pyqtSlot()
def raise_detection_window(new_window, old_window):
    """ raise the current window"""
    if any(analysis in str(new_window) for analysis in ['Hilbert', ]):
        new_window.raise_()
        new_window.setWindowFlags(QtCore.Qt.WindowStaysOnTopHint)
        new_window.show()
        time.sleep(0.1)
    else:
        new_window.raise_()
        new_window.show()
        time.sleep(0.1)
        old_window.hide()


Large_Font = ("Arial", 11)  # defines two fonts for different purposes (might not be used
Small_Font = ("Arial", 8)
