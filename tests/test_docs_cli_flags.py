"""Every `stlar <command>` line in README.md and docs/*.md uses only flags the command accepts.

2026-12 review: DETECTION_TUNING.md documented `hilbert-batch --hilbert-threshold-sd` (real flag:
--threshold-sd) and `consensus-batch --required-peak-threshold-sd` (real: --required-peak-sd);
CWT_DEBUG_GUIDE.md documented `train-dl --debug-cwt`, which the CLI did not expose.
"""
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
COMMANDS = ["hilbert-batch", "ste-batch", "mni-batch", "consensus-batch", "dl-batch", "prepare-dl",
            "train-dl", "export-dl", "metrics-batch", "filter-scores", "batch-ssm", "import", "standout-batch", "label-events", "scoring-page", "train-events", "events-batch", "study"]


def _hfogui_flags():
    from hfoGUI.cli import build_parser
    sub = next(a for a in build_parser()._actions if a.__class__.__name__ == "_SubParsersAction")
    return {name: {o for act in p._actions for o in act.option_strings} for name, p in sub.choices.items()}


@pytest.fixture(scope="module")
def flags():
    f = _hfogui_flags()
    # batch-ssm is parsed by spatial_mapper/src/batch_ssm.py (run as a subprocess)
    out = subprocess.run([sys.executable, "-m", "stlar", "batch-ssm", "--help"], capture_output=True,
                         text=True, cwd=ROOT, timeout=300).stdout
    f["batch-ssm"] = set(re.findall(r"(?<![\w-])(--?[a-zA-Z][a-zA-Z0-9-]*)", out))
    return f


def _doc_command_lines():
    for p in [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]:
        text = p.read_text(encoding="utf-8", errors="replace")
        text = re.sub(r"[\\^`]\s*\r?\n", " ", text)              # bash / cmd / PowerShell continuations
        for line in text.splitlines():
            for m in re.finditer(r"(?:python -m stlar|\bstlar)\s+([a-z-]+)([^`\n]*)", line):
                if m.group(1) in COMMANDS:
                    yield p.relative_to(ROOT).as_posix(), m.group(1), m.group(2)


def test_documented_flags_exist(flags):
    bad, n = [], 0
    for doc, cmd, rest in _doc_command_lines():
        n += 1
        for f in re.findall(r"(?<![\w/.\\-])(--?[a-zA-Z][a-zA-Z0-9-]*)", rest):
            if f in flags[cmd] or f in ("-h", "--help"):
                continue
            if f.startswith("--") and len([x for x in flags[cmd] if x.startswith(f)]) == 1:
                continue                                          # unique prefix: argparse accepts it
            bad.append(f"{doc}: stlar {cmd} {f}")
    assert n > 50
    assert not bad, "\n".join(sorted(set(bad)))


def test_train_dl_exposes_debug_cwt(flags):
    assert "--debug-cwt" in flags["train-dl"]
