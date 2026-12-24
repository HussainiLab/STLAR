"""Shared pytest setup.

GUI settings live in a per-user folder (hfoGUI.core.GUI_Utils.user_settings_dir). Point it at a temporary
folder for the whole test session so tests never read or write the developer's real STLAR settings, and so
results do not depend on settings saved by earlier GUI use. Subprocesses inherit the variable.
"""
import os
import tempfile

_SETTINGS_TMP = tempfile.mkdtemp(prefix='stlar_test_settings_')
os.environ.setdefault('STLAR_SETTINGS_DIR', _SETTINGS_TMP)
