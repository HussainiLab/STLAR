import sys
import os

# Force pyqtgraph to use PyQt5 backend before importing main
os.environ.setdefault('PYQTGRAPH_QT_LIB', 'PyQt5')

from .cli import build_parser, run_hilbert_batch, run_ste_batch, run_mni_batch, run_consensus_batch, run_dl_batch
from .main import run

from .core.version import version  # noqa: E402,F401


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == 'hilbert-batch':
        return run_hilbert_batch(args)
    elif args.command == 'ste-batch':
        return run_ste_batch(args)
    elif args.command == 'mni-batch':
        return run_mni_batch(args)
    elif args.command == 'consensus-batch':
        return run_consensus_batch(args)
    elif args.command == 'dl-batch':
        return run_dl_batch(args)
    else:
        run()


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
