import os
import sys
import argparse
from pathlib import Path

EPILOG = """
Examples:
  # Recordings of other systems: Intan, Neuropixels (SpikeGLX), Open Ephys, NWB
  python -m stlar import my_intan_session -o imported --channels A-000,A-004 --position tracking.csv

  # HFO Detection
  python -m stlar hilbert-batch -f data/recording.egf
  python -m stlar consensus-batch -f data/recording.egf --voting-strategy majority

  # Deep Learning Training Pipeline (optional; needs: pip install -r requirements-dl.txt)
  # prepare-dl needs LABELLED events (CSV with start_ms, stop_ms, label = 1 HFO / 0 not HFO, or scored GUI output)
  python -m stlar prepare-dl --eoi-file scored_eois.csv --egf-file data.egf -o ./prepared --split-train-val --allow-event-split
  python -m stlar train-dl --train prepared/manifest_train.csv --val prepared/manifest_val.csv --epochs 15 --out-dir models
  python -m stlar export-dl --ckpt models/best.pt --ts models/model.pt
  python -m stlar dl-batch -f data/recording.egf --model-path models/model.pt

  # Spatial Mapping
  python -m stlar batch-ssm data/recording.eeg --ppm 485 --chunk-size 180
  python -m stlar batch-ssm data/recordings/ --export-binned-jpgs --export-binned-csvs

  # GUI
  python -m stlar gui
  python -m stlar spatial-gui
"""


def _prog_name():
    """'stlar' when run as the console script, 'python -m stlar' when run as a module (usage lines used to read
    '__main__.py hilbert-batch')."""
    argv0 = os.path.basename(sys.argv[0] if sys.argv and sys.argv[0] else '')
    stem = os.path.splitext(argv0)[0].lower()
    return 'stlar' if stem in ('stlar', '-c', '') else 'python -m stlar'


def main_cli():
    """Unified STLAR CLI entry point."""
    prog = _prog_name()
    parser = argparse.ArgumentParser(
        prog=prog,
        description='STLAR: High-Frequency Oscillation Detection & Spatial Mapping',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=EPILOG,
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # GUI commands
    gui_parser = subparsers.add_parser('gui', help='Launch STLAR HFO GUI')
    spatial_gui_parser = subparsers.add_parser('spatial-gui', help='Launch Spatial Spectral Mapper GUI')
    
    # HFO detection commands (delegate to hfoGUI.cli)
    hfo_parser = subparsers.add_parser('hilbert-batch', help='Hilbert HFO detection', add_help=False)
    ste_parser = subparsers.add_parser('ste-batch', help='STE/RMS HFO detection', add_help=False)
    mni_parser = subparsers.add_parser('mni-batch', help='MNI HFO detection', add_help=False)
    consensus_parser = subparsers.add_parser('consensus-batch', help='Consensus HFO detection (voting)', add_help=False)
    dl_parser = subparsers.add_parser('dl-batch', help='Deep learning HFO detection', add_help=False)
    prepare_dl_parser = subparsers.add_parser('prepare-dl', help='Prepare EOIs for DL training', add_help=False)
    train_dl_parser = subparsers.add_parser('train-dl', help='Train DL model on prepared data', add_help=False)
    export_dl_parser = subparsers.add_parser('export-dl', help='Export trained DL model to .pt/.onnx', add_help=False)
    standout_parser = subparsers.add_parser('standout-batch', help='Events that stand out, without broadband artifacts '
                                            '(experimental)', add_help=False)
    label_parser = subparsers.add_parser('label-events', help='Label events as ripple, fast ripple, both or broadband '
                                         '(experimental)', add_help=False)
    study_parser = subparsers.add_parser('study', help='Ripples and fast ripples in a whole study, with fixed settings',
                                         add_help=False)
    scoring_page_parser = subparsers.add_parser('scoring-page', help='Make a blind scoring page from recordings', add_help=False)
    train_events_parser = subparsers.add_parser('train-events', help='Train the event network and compare it (experimental)',
                                                add_help=False)
    events_parser = subparsers.add_parser('events-batch', help='Event network detection (experimental)', add_help=False)
    metrics_parser = subparsers.add_parser('metrics-batch', help='Compute HFO metrics from scores files', add_help=False)
    filter_parser = subparsers.add_parser('filter-scores', help='Filter scores by duration', add_help=False)
    
    # Spatial mapping command (delegate to batch_ssm)
    ssm_parser = subparsers.add_parser('batch-ssm', help='Batch spatial spectral mapper', add_help=False)
    
    # Recordings of other systems -> Axona sessions (delegate to hfoGUI.cli)
    import_parser = subparsers.add_parser('import', help='Import Intan, Neuropixels (SpikeGLX), Open Ephys or NWB '
                                          'recordings', add_help=False)
    
    # Parse only the command, let submodules handle their own args
    args, remaining = parser.parse_known_args()
    
    if not args.command:
        parser.print_help()
        return 0
    
    if args.command == 'gui':
        from hfoGUI.__main__ import main as gui_main
        return gui_main([])
    
    if args.command == 'spatial-gui':
        import subprocess
        # Run main.py as a subprocess to ensure proper module paths
        spatial_main_script = Path(__file__).parent.parent / 'spatial_mapper' / 'src' / 'main.py'
        cmd = [sys.executable, str(spatial_main_script)]
        result = subprocess.run(cmd)
        return result.returncode
    
    # HFO detection commands
    if args.command in ['hilbert-batch', 'ste-batch', 'mni-batch', 'consensus-batch', 'dl-batch', 'prepare-dl', 'train-dl', 'export-dl', 'metrics-batch', 'filter-scores',
                        'import', 'standout-batch', 'label-events', 'study', 'scoring-page', 'train-events', 'events-batch']:
        from hfoGUI.cli import build_parser, cli_exit_status
        hfo_parser_full = build_parser(prog=prog)
        hfo_args = hfo_parser_full.parse_args([args.command] + remaining)
        # exit status scheme: hfoGUI/batch_status.py (0 ok, 1 fatal, 2 usage, 3 partial, 4 nothing, 5 no PyTorch)
        return cli_exit_status(hfo_args)
    
    # Spatial mapping command
    if args.command == 'batch-ssm':
        import subprocess
        # Run batch_ssm.py as a subprocess to ensure proper module paths
        ssm_script = Path(__file__).parent.parent / 'spatial_mapper' / 'src' / 'batch_ssm.py'
        cmd = [sys.executable, str(ssm_script)] + remaining
        env = dict(os.environ, STLAR_BATCH_SSM_PROG=prog + ' batch-ssm')
        result = subprocess.run(cmd, env=env)
        return result.returncode
    
    parser.print_help()
    return 1

# Alias for console_scripts entry point in pyproject.toml (points to :main)
main = main_cli

if __name__ == '__main__':
    sys.exit(main_cli())
