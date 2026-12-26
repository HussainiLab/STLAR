"""Exit codes and end-of-run reporting for STLAR's command-line batches -- the single place they are defined.

Documented in README.md (Working with many recordings -> exit codes) and docs/CLI_ADVANCED.md; tests/test_batch_exit_codes.py
checks both tables against the constants below. Standard library only: spatial_mapper/src/batch_ssm.py loads this
file by path (importing the hfoGUI/stlar packages there would rebind the top-level `core` package).

Before 2026-12 a folder batch with failed files printed 'Failed: N' and still exited 0, an empty folder exited 0,
recordings without a .set file were skipped silently, and dl-batch without PyTorch exited 0.
"""
import csv
import os
import sys

EXIT_OK = 0                   # every input was processed
EXIT_ERROR = 1                # fatal error: bad input/arguments found by STLAR, single-file failure, unexpected error
EXIT_USAGE = 2                # command-line syntax error (argparse's own exit status)
EXIT_PARTIAL = 3              # folder batch finished, but >= 1 recording failed or was skipped; other outputs kept
EXIT_NOTHING_PROCESSED = 4    # folder batch: no matching recordings found, or every one failed / was skipped
EXIT_MISSING_DEPENDENCY = 5   # an optional dependency (PyTorch, for the deep-learning commands) is not installed

EXIT_CODE_MEANINGS = {
    EXIT_OK: 'all inputs processed',
    EXIT_ERROR: 'fatal error (invalid input or arguments, single-file failure, unexpected error)',
    EXIT_USAGE: 'command-line usage error (argparse)',
    EXIT_PARTIAL: 'completed with failures or skipped recordings; outputs of the processed files were kept',
    EXIT_NOTHING_PROCESSED: 'nothing processed: no matching recordings found, or all failed or were skipped',
    EXIT_MISSING_DEPENDENCY: 'missing optional dependency (PyTorch; onnxruntime for .onnx models; onnx/onnxscript for export-dl --onnx; the import packages)',
}

ERRORS_CSV = 'batch_errors.csv'
_CSV_FIELDS = ['file', 'status', 'reason']


def batch_exit_code(n_processed, n_failed, n_skipped):
    """Exit status of a folder batch from its counts (see the EXIT_* constants)."""
    if n_processed == 0:
        return EXIT_NOTHING_PROCESSED
    if n_failed or n_skipped:
        return EXIT_PARTIAL
    return EXIT_OK


class BatchExit(RuntimeError):
    """Raised by batch commands that historically raised RuntimeError; carries the process exit status.

    `stlar` (stlar/__main__.py) turns it into that exit status; in-process callers still get a RuntimeError.
    """

    def __init__(self, message, exit_code=EXIT_ERROR):
        super().__init__(message)
        self.exit_code = int(exit_code)


class MissingDependencyError(ImportError):
    """An optional dependency (PyTorch) is required by the requested command."""
    exit_code = EXIT_MISSING_DEPENDENCY


class InputError(ValueError):
    """Invalid input found by STLAR (e.g. unlabelled EOIs for training). `stlar` prints one line and exits 1."""
    exit_code = EXIT_ERROR


class UsageError(InputError):
    """Incompatible command-line options (e.g. --use-cwt with a 1-D model type). `stlar` exits 2, like argparse."""
    exit_code = EXIT_USAGE


class BatchReport:
    """Collects per-file outcomes of a folder batch, prints the final summary and writes batch_errors.csv."""

    def __init__(self, command, unit='file'):
        self.command = command
        self.unit = unit
        self.processed, self.failed, self.skipped = [], [], []
        self.note = None            # e.g. 'no .eeg/.egf recordings found in <dir>'

    def ok(self, path):
        self.processed.append(str(path))

    def fail(self, path, reason):
        self.failed.append((str(path), _one_line(reason)))

    def skip(self, path, reason):
        self.skipped.append((str(path), _one_line(reason)))

    @property
    def exit_code(self):
        return batch_exit_code(len(self.processed), len(self.failed), len(self.skipped))

    def write_errors_csv(self, folder):
        """Write failed and skipped files to <folder>/batch_errors.csv (only when there are any).

        A batch_errors.csv left by an earlier run of a batch in the same folder is removed when this run had no
        problems, so the file never describes a different run.
        """
        if folder is None:
            return None
        path = os.path.join(str(folder), ERRORS_CSV)
        rows = [(f, 'failed', r) for f, r in self.failed] + [(f, 'skipped', r) for f, r in self.skipped]
        if not rows:
            if os.path.isfile(path) and _is_our_csv(path):
                os.remove(path)
            return None
        os.makedirs(str(folder), exist_ok=True)
        with open(path, 'w', newline='', encoding='utf-8') as fh:
            w = csv.writer(fh)
            w.writerow(_CSV_FIELDS)
            w.writerows(rows)
        return path

    def finish(self, errors_folder=None, stream=None):
        """Write batch_errors.csv, print the summary (stderr by default) and return the exit status."""
        try:
            csv_path = self.write_errors_csv(errors_folder)
        except OSError as exc:
            csv_path = None
            self.note = (self.note + '; ' if self.note else '') + f'could not write {ERRORS_CSV}: {exc}'
        code = self.exit_code
        out = stream or sys.stderr
        lines = ['', '=' * 60, f'{self.command}: batch result', '=' * 60]
        if self.note:
            lines.append(self.note)
        lines.append(f'Processed: {len(self.processed)}')
        lines.append(f'Failed: {len(self.failed)}')
        lines += [f'  - {f}: {r}' for f, r in self.failed]
        lines.append(f'Skipped: {len(self.skipped)}')
        lines += [f'  - {f}: {r}' for f, r in self.skipped]
        if csv_path:
            lines.append(f'Failed/skipped list -> {csv_path}')
        lines.append(f'Exit code {code}: {EXIT_CODE_MEANINGS[code]}')
        lines.append('=' * 60)
        print('\n'.join(lines), file=out, flush=True)
        return code


def _one_line(reason):
    text = str(reason) if not isinstance(reason, BaseException) else (str(reason) or type(reason).__name__)
    return ' '.join(text.split()) or 'unknown error'


def _is_our_csv(path):
    try:
        with open(path, newline='', encoding='utf-8') as fh:
            return next(csv.reader(fh), None) == _CSV_FIELDS
    except (OSError, UnicodeDecodeError):
        return False
