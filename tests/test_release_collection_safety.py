"""Collecting the CLI debug module must never launch a recording job."""
import runpy
from pathlib import Path


def test_cli_debug_has_no_import_time_batch_job(monkeypatch):
    import hfoGUI.cli as cli
    calls = []
    monkeypatch.setattr(cli, '_run_batch_job', lambda *args, **kwargs: calls.append(args))
    runpy.run_path(str(Path(__file__).with_name('test_cli_debug.py')), run_name='collection_probe')
    assert not calls, 'importing the debug script launched a batch job'
