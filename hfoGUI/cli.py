import argparse
import filecmp
import json
import os
import re
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from .core.Score import hilbert_detect_events
from .core.Detector import (ste_detect_events, ste_default_max_freq, mni_detect_events, dl_detect_events, consensus_detect_events,
                            dl_peak_validate, dl_classify_segments, check_mni_parameters)
from .core.Tint_Matlab import ReadEEG, bits2uV, TintException
from .core.version import version
from .core.importer import import_info
from .core.detection_defaults import HILBERT, MERGE_GAP_MS, merge_events, region_presets, DL as DL_DEF, \
    PEAK_VALIDATION, STE as STE_DEF, MNI as MNI_DEF, RMS_PERCENTILE as RMS_PCT_DEF
from .batch_status import (BatchReport, BatchExit, MissingDependencyError, InputError, UsageError, EXIT_OK, EXIT_PARTIAL,
                           EXIT_NOTHING_PROCESSED, EXIT_MISSING_DEPENDENCY, EXIT_CODE_MEANINGS, EXIT_ERROR, ERRORS_CSV)
from .dl_training.model_types import MODEL_TYPE_HELP, resolve_model_type


def _merge_events_25ms(events):
    """Merge events closer than 25 ms (shared with the GUI: core.detection_defaults.merge_events)."""
    return merge_events(events, MERGE_GAP_MS)


def _print_prob_summary(probs):
    probs = np.asarray(probs, dtype=float)
    if probs.size == 0:
        print("[DL Detection] No probability windows to summarize (empty signal or model fallback).")
        return

    pcts = np.percentile(probs, [1, 5, 25, 50, 75, 95, 99])
    spread = probs.max() - probs.min()
    std = probs.std()

    print(f"[DL Detection] Probability stats: windows={len(probs)}, min={probs.min():.4f}, max={probs.max():.4f}, mean={probs.mean():.4f}")
    print("[DL Detection] Percentiles 1,5,25,50,75,95,99:", " ".join(f"{p:.4f}" for p in pcts))

    if spread < 0.10 or std < 0.03:
        verdict = "Very narrow probability spread; model likely undertrained. Retrain with more epochs and ensure good labels."
    elif spread < 0.25:
        verdict = "Moderately narrow spread; add more epochs or harder negatives to improve separation."
    else:
        verdict = "Healthy spread; tweak detection threshold or continue training if quality is still low."
    print(f"[DL Detection] Assessment: {verdict}")

def _default_freqs(data_path: Path, max_freq: Optional[float]) -> Tuple[float, float]:
    """Choose sensible defaults based on file extension."""
    # Defaults mirror the GUI: 80 Hz min, 125 Hz max for EEG, 500 Hz max for EGF
    min_freq = 80.0
    if max_freq is not None:
        return min_freq, max_freq

    if data_path.suffix.lower().startswith('.egf'):
        return min_freq, 500.0

    return min_freq, 125.0


def _output_session_base(data_path, set_path):
    base = set_path.stem if set_path else data_path.stem
    suffix = data_path.suffix.lower()
    return base + '_' + suffix[1:] if suffix.startswith(('.egf', '.eeg')) and suffix[4:].isdigit() else base


def _output_is_dir(output: Path, folder_mode: bool) -> bool:
    """Whether -o names a folder. One recording: a name with a suffix is a score file (unless that folder exists).
    Folder batch: a folder, also with a dot in its name (out_v1.2); only .txt/.tsv/.csv names are a score file."""
    if output.is_dir():
        return True
    return output.suffix.lower() not in ('.txt', '.tsv', '.csv') if folder_mode else not output.suffix


def _build_output_paths(data_path: Path, set_path: Optional[Path], output: Optional[Path], method_tag: str = 'HIL',
                        args: Optional[argparse.Namespace] = None):
    session_base = _output_session_base(data_path, set_path)

    if output:
        output_path = Path(output)
        if not _output_is_dir(output_path, getattr(args, '_folder_mode', False)):
            scores_path = output_path
            settings_path = output_path.parent / "{}_settings.json".format(output_path.stem)
        else:
            # Treat as directory
            output_dir = output_path
            scores_path = output_dir / "{}_{}.txt".format(session_base, method_tag)
            settings_path = output_dir / "{}_{}_settings.json".format(session_base, method_tag)
    else:
        # with -s <folder> the results still go beside the recording, not into the folder of .set files
        base_dir = set_path.parent if set_path and not getattr(args, '_set_dir', False) else data_path.parent
        scores_dir = base_dir / 'HFOScores' / session_base
        scores_path = scores_dir / ("{}_{}.txt".format(session_base, method_tag))
        settings_path = scores_dir / ("{}_{}_settings.json".format(session_base, method_tag))

    scores_path.parent.mkdir(parents=True, exist_ok=True)
    return scores_path, settings_path


def _find_data_files(directory: Path):
    """Find all .eeg and .egf files recursively in a directory.
    
    If both .eeg and .egf exist for the same basename, only return .egf
    since .eeg files typically don't contain HFOs.
    """
    import re
    files = [p for p in directory.rglob('*') if p.is_file() and
             re.fullmatch(r'\.(?:eeg|egf)\d*', p.suffix.lower())]
    egf_keys = {(f.parent, f.stem, f.suffix.lower()[4:])
                for f in files if f.suffix.lower().startswith('.egf')}
    return sorted(f for f in files if f.suffix.lower().startswith('.egf') or
                  (f.parent, f.stem, f.suffix.lower()[4:]) not in egf_keys)


def _find_set_file(data_path: Path):
    """Find corresponding .set file for a data file."""
    set_path = data_path.with_suffix('.set')
    if set_path.exists():
        return set_path
    # Try in parent directory with same stem
    parent_set = data_path.parent / '{}.set'.format(data_path.stem)
    if parent_set.exists():
        return parent_set
    return None


def _find_set_in_dir(data_path: Path, set_dir: Path, root: Optional[Path] = None, data_files=()):
    """<stem>.set for a recording in the -s folder: at the recording's relative place (below `root`) or directly in
    the folder. The latter is refused if recordings in different folders share the stem (it could be another
    animal's gain). None if there is no match."""
    name = data_path.stem + '.set'
    if root is not None:
        nested = set_dir / data_path.parent.relative_to(root) / name
        if nested.exists():
            return nested
        if len({p.parent for p in data_files if p.stem == data_path.stem}) > 1:
            return None
    flat = set_dir / name
    return flat if flat.exists() else None


def _warn_import_limit(data_path, args):
    """An imported recording may hold less than its .egf rate suggests (e.g. an NWB file with 625 Hz LFP)."""
    limit = (import_info(data_path) or {}).get('max_frequency_hz')
    wanted = getattr(args, 'max_freq', None)
    if limit is not None and limit < 500 and (wanted is None or wanted > limit):
        print('  Warning: {} was imported from a recording without content above {:g} Hz; events above that are not '
              'real. Set --max-freq {:g} or lower.'.format(data_path.name, limit, limit), file=sys.stderr)


def _load_and_scale_data(data_path: Path, set_path: Optional[Path], args: argparse.Namespace):
    """Helper to load EEG data and convert to uV if possible."""
    raw_data, Fs = ReadEEG(str(data_path))
    _warn_import_limit(data_path, args)

    if set_path and set_path.exists() and not args.skip_bits2uv:
        try:
            raw_data, _ = bits2uV(raw_data, str(data_path), str(set_path))
        except TintException as exc:
            if not args.skip_bits2uv:
                raise
            if args.verbose:
                print('  Warning: Proceeding without bits->uV conversion: {}'.format(exc))
    
    return np.asarray(raw_data, dtype=float), Fs


def _process_single_file(data_path: Path, set_path: Optional[Path], args: argparse.Namespace):
    """Process a single data file with Hilbert detection.
    
    Returns:
        int: Number of events detected (for summary reporting).
    """
    if args.verbose:
        print('\nProcessing: {}'.format(data_path))

    raw_data, Fs = _load_and_scale_data(data_path, set_path, args)

    min_freq_default, max_freq_default = _default_freqs(data_path, args.max_freq)
    min_freq = args.min_freq if args.min_freq is not None else min_freq_default
    max_freq = args.max_freq if args.max_freq is not None else max_freq_default

    peak_sd = None if args.no_required_peak_threshold else float(args.required_peak_threshold_sd)

    params = {
        'epoch': float(args.epoch_sec),
        'sd_num': float(args.threshold_sd),
        'min_duration': float(args.min_duration_ms),
        'min_freq': float(min_freq),
        'max_freq': float(max_freq),
        'required_peak_number': int(args.required_peaks),
        'required_peak_sd': peak_sd,
        'boundary_fraction': float(args.boundary_percent) / 100.0,
        'verbose': args.verbose,
    }

    events = hilbert_detect_events(raw_data, Fs, **params)

    return _save_results(events, params, data_path, set_path, args, method_tag='HIL')


def _process_ste_file(data_path: Path, set_path: Optional[Path], args: argparse.Namespace):
    """Process a single data file with STE (RMS) detection."""

    if args.verbose:
        print('\nProcessing (STE): {}'.format(data_path))

    raw_data, Fs = _load_and_scale_data(data_path, set_path, args)

    params = {
        'threshold': float(args.threshold),
        'window_size': float(args.window_size),
        'overlap': float(args.overlap),
        'min_freq': float(args.min_freq) if args.min_freq is not None else 80.0,
        'max_freq': float(args.max_freq) if args.max_freq is not None else ste_default_max_freq(Fs),
    }

    events = ste_detect_events(raw_data, Fs, **params)

    return _save_results(events, params, data_path, set_path, args, method_tag='STE')


def _mni_params_from_args(args: argparse.Namespace, min_freq: float, max_freq, prefix: str = ''):
    """mni_detect_events kwargs for --mni-method (published MNI detector or STLAR's RMS-percentile detector)."""
    method = getattr(args, 'mni_method', MNI_DEF['method'])
    pct = getattr(args, 'mni_percentile' if prefix else 'threshold_percentile', None)
    params = {'method': method, 'min_freq': float(min_freq), 'max_freq': None if max_freq is None else float(max_freq)}
    if method == 'percentile':
        params['threshold_percentile'] = float(pct) if pct is not None else RMS_PCT_DEF['threshold_percentile']
        return params
    if pct is not None:
        raise UsageError('the RMS percentile (--threshold-percentile / --mni-percentile) applies to '
                         '--mni-method percentile; the published MNI detector uses --baseline-percentile and '
                         '--chf-percentile')
    params.update(baseline_percentile=float(args.baseline_percentile), chf_percentile=float(args.chf_percentile),
                  wavelet_entropy_threshold=float(args.wavelet_entropy_threshold),
                  min_baseline_s_per_min=float(args.min_baseline_s_per_min))
    if getattr(args, 'peak_validation', False):
        params.update(required_peaks=PEAK_VALIDATION['required_peaks'],
                      peak_threshold_sd=PEAK_VALIDATION['peak_threshold_sd'])
    return params


def _check_mni_args(args: argparse.Namespace, prefix: str = ''):
    """Usage error (exit 2) for incompatible or out-of-range MNI options, before any recording is read."""
    params = _mni_params_from_args(args, 80.0, None, prefix)
    check_mni_parameters(**{k: params.get(k) for k in ('baseline_percentile', 'chf_percentile', 'threshold_percentile',
                                                       'wavelet_entropy_threshold', 'min_baseline_s_per_min')})
    if params['method'] == 'percentile':
        changed = ['--' + k.replace('_', '-') for k in ('baseline_percentile', 'chf_percentile',
                                                        'wavelet_entropy_threshold', 'min_baseline_s_per_min')
                   if getattr(args, k, MNI_DEF[k]) != MNI_DEF[k]]
        if getattr(args, 'peak_validation', False):
            changed.append('--peak-validation')
        if changed:
            raise UsageError(f"{', '.join(changed)} applies to --mni-method published, not percentile")
    lo, hi = getattr(args, 'min_freq', None), getattr(args, 'max_freq', None)
    if lo and hi and lo >= hi:
        raise UsageError(f'--min-freq ({lo:g}) must be below --max-freq ({hi:g})')


def _warn_ignored_baseline_window(args: argparse.Namespace):
    if getattr(args, 'baseline_window', None) is not None:
        print('  Warning: --baseline-window was never used by any STLAR MNI detector and is ignored')


def _process_mni_file(data_path: Path, set_path: Optional[Path], args: argparse.Namespace):
    """Process a single data file with MNI detection (published MNI detector by default; see docs/MNI_DETECTOR.md)."""

    if args.verbose:
        print('\nProcessing (MNI): {}'.format(data_path))
    _warn_ignored_baseline_window(args)

    raw_data, Fs = _load_and_scale_data(data_path, set_path, args)

    # Upper band edge (2026-12 fix: was not exposed, so MNI 'ripple' runs were high-pass from min_freq). Without
    # --max-freq the published detector uses min(500 Hz, 99% of Nyquist); the percentile detector stays high-pass.
    params = _mni_params_from_args(args, float(args.min_freq) if args.min_freq else 80.0,
                                   float(args.max_freq) if getattr(args, 'max_freq', None) else None)

    events, info = mni_detect_events(raw_data, Fs, return_info=True, **params)
    if params['method'] == 'published':
        params['max_freq'] = info['band_hz'][1]          # effective upper edge
        params['mni_info'] = info
        if args.verbose:
            print('  [MNI] mode={} baseline={:.1f} s/min, {} epoch threshold(s)'.format(
                info['mode'], info['baseline_s_per_min'], len(info['epochs'])))

    return _save_results(events, params, data_path, set_path, args, method_tag='MNI')


def _score_source(scores_path: Path):
    """Recording a score file was made from ('source_file' in its settings JSON), or None."""
    try:
        with open(scores_path.with_name(scores_path.stem + '_settings.json'), encoding='utf-8') as fh:
            src = json.load(fh).get('source_file')
        return Path(src).resolve() if src else None
    except (OSError, ValueError, AttributeError, TypeError):
        return None


def _candidate_claim(data_path: Path, scores_path: Path, base: str, root: Optional[Path], eoi_dir: Path):
    """How well a score file fits a recording, as a sortable tuple: made from it (settings JSON); same relative
    folder (`root` = scanned folder); number of matching trailing folder names."""
    folder = scores_path.resolve().parent
    if [os.path.normcase(p) for p in folder.parts[-2:]] == [os.path.normcase('HFOScores'), os.path.normcase(base)]:
        folder = folder.parent.parent                       # default output layout <folder>/HFOScores/<session>/
    home = data_path.resolve().parent
    same_rel = False
    if root is not None:
        rel = home.relative_to(root.resolve())
        same_rel = os.path.normcase(folder) == os.path.normcase(eoi_dir.resolve() / rel)
    common = 0
    for a, b in zip(reversed(folder.parts), reversed(home.parts)):
        if os.path.normcase(a) != os.path.normcase(b):
            break
        common += 1
    src = _score_source(scores_path)
    return (src is not None and os.path.normcase(src) == os.path.normcase(data_path.resolve()), same_rel, common)


def _made_from_other_recording(data_path: Path, scores_path: Path):
    """True if the settings JSON names an existing file whose content differs from this recording."""
    src = _score_source(scores_path)
    try:
        return src is not None and src.is_file() and not filecmp.cmp(str(src), str(data_path), shallow=False)
    except OSError:
        return False


def _find_candidate_file(eoi_dir: Path, data_path: Path, set_path=None, args=None):
    """The `_HIL.txt` file hilbert-batch wrote for this recording, below `eoi_dir`.

    The name is hilbert-batch's own (`s_HIL.txt` for s.egf, `s_egf2_HIL.txt` for s.egf2). Several files with that
    name, or several scanned recordings that would use the same file, are told apart by _candidate_claim; if that
    does not settle it, an error is raised rather than using another recording's events.
    """
    bases = {_output_session_base(data_path, s) for s in (set_path, None)}
    names = {os.path.normcase(b + '_HIL.txt'): b for b in bases}
    wanted = ' or '.join(sorted(b + '_HIL.txt' for b in bases))
    files = getattr(args, '_candidate_files', None)
    if files is None:                                       # one walk per batch, not one per recording
        files = sorted(p for p in eoi_dir.rglob('*_HIL.txt') if p.is_file())
        if args is not None:
            args._candidate_files = files
    found = [p for p in files if os.path.normcase(p.name) in names]
    if not found:
        raise FileNotFoundError(f'no candidate file {wanted} under {eoi_dir}')
    matches = [p for p in found if not _made_from_other_recording(data_path, p)]
    if not matches:
        raise InputError(f'{found[0]} was made from another recording ({_score_source(found[0])}), not {data_path}')
    root = Path(args.file).expanduser() if getattr(args, '_folder_mode', False) else None

    def claim(rec, p):
        return _candidate_claim(rec, p, names[os.path.normcase(p.name)], root, eoi_dir)

    claims = {p: claim(data_path, p) for p in matches}
    best = max(claims.values())
    top = [p for p in matches if claims[p] == best]
    if len(top) > 1:
        raise InputError(f"ambiguous candidate files for {data_path}: {', '.join(map(str, top))}; point --eoi-file at "
                         f"one run, laid out in the same subfolders as the recordings")
    base = _output_session_base(data_path, None)
    for other in getattr(args, '_recordings', None) or ():
        if other != data_path and _output_session_base(other, None) == base and claim(other, top[0]) >= best:
            raise InputError(f'ambiguous candidate file {top[0]}: it could belong to {data_path} or {other}; keep '
                             f'the candidate files in the same subfolders as the recordings')
    return top[0]


def _read_candidate_eois(eoi_arg, data_path: Path, set_path=None, args=None):
    """Candidate events (ms) for `dl-batch --eoi-file`: a score/CSV file, or a directory searched recursively for the
    recording's hilbert-batch output (see _find_candidate_file)."""
    try:
        from spatial_mapper.src.eoi_parsing import parse_eoi_file
    except ImportError:  # running from a source tree without the package on sys.path
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            'eoi_parsing', Path(__file__).resolve().parents[1] / 'spatial_mapper' / 'src' / 'eoi_parsing.py')
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        parse_eoi_file = mod.parse_eoi_file
    p = Path(eoi_arg).expanduser()
    if p.is_dir():
        p = _find_candidate_file(p, data_path, set_path, args)
    ev = np.asarray(parse_eoi_file(str(p)), dtype=float).reshape(-1, 2)
    return ev, p


def _process_dl_file(data_path: Path, set_path: Optional[Path], args: argparse.Namespace):
    """Process a single data file with Deep Learning detection.

    Two modes, matching the GUI's Deep Learning window:
    - default: sliding-window detection over the whole recording, then the peak check on the band-passed signal
      (on by default, as in the GUI; --no-peak-validation to skip);
    - --eoi-file: classify candidate events (e.g. hilbert-batch output); events with p >= --threshold are kept and
      every candidate's probability is written to <scores>_probs.csv. No peak check (candidates already had one).
    """

    if args.verbose:
        print('\nProcessing (DL): {}'.format(data_path))

    raw_data, Fs = _load_and_scale_data(data_path, set_path, args)

    params = {
        'model_path': args.model_path,
        'threshold': float(args.threshold),
        'batch_size': int(args.batch_size),
        'window_size': float(args.window_size),
        'overlap': float(args.overlap),
        'use_cwt': getattr(args, 'use_cwt', False),
        'debug_cwt_dir': getattr(args, 'debug_cwt', None),
        'gap_threshold': float(getattr(args, 'gap_threshold', DL_DEF['gap_threshold_s'])),
    }

    if getattr(args, 'eoi_file', None):
        if getattr(args, 'use_cwt', False):
            raise UsageError('dl-batch: --use-cwt (model type 6) is not supported with --eoi-file: candidate '
                             'classification takes 1-D segments; scan the recording instead (omit --eoi-file)')
        cands, cand_path = _read_candidate_eois(args.eoi_file, data_path, set_path, args)
        probs, labels = dl_classify_segments(raw_data, Fs, cands, model_path=args.model_path,
                                             threshold=float(args.threshold), batch_size=int(args.batch_size))
        probs = np.asarray(probs, dtype=float).reshape(-1)
        keep = probs >= float(args.threshold) if len(probs) else np.zeros(0, bool)
        events = cands[keep] if len(cands) else np.empty((0, 2))
        run_params = {k: params[k] for k in ('model_path', 'threshold', 'batch_size')}
        run_params.update(mode='classify_candidates', candidates_file=str(cand_path), n_candidates=int(len(cands)),
                          n_accepted=int(keep.sum()))
        out_dir = Path(args.output).expanduser() if args.output else None
        scores_path, settings_path = _build_output_paths(data_path, set_path if set_path and set_path.exists() else None,
                                                          out_dir, method_tag='DL', args=args)
        probs_path = scores_path.with_name(scores_path.stem + '_probs.csv')
        if probs_path.exists():
            raise FileExistsError(f'Output already exists: {probs_path}')
        n = _save_results(events, run_params, data_path, set_path, args, method_tag='DL')
        try:
            pd.DataFrame({'start_ms': cands[:, 0] if len(cands) else [], 'stop_ms': cands[:, 1] if len(cands) else [],
                          'dl_prob': probs, 'accepted': keep}).to_csv(probs_path, index=False, mode='x')
        except Exception:
            scores_path.unlink(missing_ok=True)
            settings_path.unlink(missing_ok=True)
            raise
        if args.verbose:
            print(f'  [DL] classified {len(cands)} candidates from {cand_path.name}: {int(keep.sum())} accepted')
        return n

    dump_probs = getattr(args, 'dump_probs', False)
    dl_result = dl_detect_events(raw_data, Fs, dump_probs=dump_probs, return_info=True, **params)
    # (eois[, probs], info); tolerate a plain array / (eois, probs) from stand-ins of dl_detect_events
    info = None
    if isinstance(dl_result, tuple) and len(dl_result) and isinstance(dl_result[-1], dict):
        info = dl_result[-1]
        dl_result = dl_result[0] if len(dl_result) == 2 else dl_result[:-1]

    prob_values = None
    if dump_probs:
        events, prob_values = dl_result
        _print_prob_summary(prob_values)
    else:
        events = dl_result
    events = np.asarray(events, dtype=float).reshape(-1, 2) if len(events) else np.empty((0, 2))
    meta = list((info or {}).get('events') or [])
    if len(meta) != len(events):
        meta = [{} for _ in range(len(events))]
    bursts = list((info or {}).get('bursts') or [])

    params['peak_validation'] = not getattr(args, 'no_peak_validation', False)
    if params['peak_validation'] and len(events):
        n_before = len(events)
        lo, hi = float(args.peak_min_freq), float(args.peak_max_freq)
        kept = dl_peak_validate(raw_data, Fs, events, int(args.required_peaks), float(args.peak_threshold_sd),
                                lo, hi)
        kept_keys = {(round(float(a), 6), round(float(b), 6)) for a, b in np.asarray(kept).reshape(-1, 2)}
        keep = [(round(float(a), 6), round(float(b), 6)) in kept_keys for a, b in events]
        events = events[np.asarray(keep, dtype=bool)] if len(events) else events
        meta = [m for m, k in zip(meta, keep) if k]
        params.update(required_peaks=int(args.required_peaks), peak_threshold_sd=float(args.peak_threshold_sd),
                      peak_band_hz=[lo, hi])
        if args.verbose:
            print(f'  [DL] peak validation ({lo:g}-{hi:g} Hz): {n_before} -> {len(events)} events')

    if info is None:   # stand-in detector without burst information: previous output format
        return _save_results(events, params, data_path, set_path, args, method_tag='DL')

    # Ordinary events: the usual 25-ms merge (per-event details combined); DL bursts (> 2 s merged positive
    # stretches) are written as their own records with 'Is Burst: True', skip the peak check (they are reported,
    # not claimed as HFOs) and are not counted as events.
    events, meta = _merge_dl_events(events, meta)
    # Merging can push an event past the burst limit: apply the rule again to the merged events.
    max_ms = info.get('max_event_duration_s')
    if max_ms and len(events):
        too_long = (events[:, 1] - events[:, 0]) > float(max_ms) * 1000.0 + 1e-6
        bursts += [dict(m, start_ms=float(s), stop_ms=float(e)) for (s, e), m, b in zip(events, meta, too_long) if b]
        meta = [m for m, b in zip(meta, too_long) if not b]
        events = events[~too_long]
    params.update(max_event_duration_s=info.get('max_event_duration_s'), n_bursts=len(bursts),
                  burst_rule='merged positive runs longer than max_event_duration_s are reported as one record '
                             'with Is Burst: True (not counted as events; not peak-validated)')
    rows = [dict(m, start_ms=float(s), stop_ms=float(e), is_burst=False) for (s, e), m in zip(events, meta)]
    rows += [dict(b, is_burst=True) for b in bursts]
    rows.sort(key=lambda r: (r['start_ms'], r['stop_ms']))
    ids, n_ev, n_b = [], 0, 0
    for r in rows:
        if r['is_burst']:
            n_b += 1
            ids.append(f'DLB{n_b}')
        else:
            n_ev += 1
            ids.append(f'DL{n_ev}')
    all_events = np.asarray([[r['start_ms'], r['stop_ms']] for r in rows], dtype=float).reshape(-1, 2)
    extra = {
        'Duration(ms):': [r['stop_ms'] - r['start_ms'] for r in rows],
        'Is Burst:': [bool(r['is_burst']) for r in rows],
        'N Positive Windows:': [r.get('n_positive_windows', '') for r in rows],
        'Mean Prob:': [r.get('mean_prob', '') for r in rows],
        'Max Prob:': [r.get('max_prob', '') for r in rows],
    }
    _save_results(all_events, params, data_path, set_path, args, method_tag='DL', merge=False, ids=ids,
                  extra_columns=extra, n_events=len(events))
    print('  {} DL burst(s) (merged positive stretch > {:g} s) reported with Is Burst: True; '
          'not counted as events'.format(len(bursts), info.get('max_event_duration_s', 2.0)))
    return len(events)


def _merge_dl_events(events, meta, gap_ms=MERGE_GAP_MS):
    """The CLI's 25-ms event merge for DL scan events, combining their per-event details."""
    if not len(events):
        return np.empty((0, 2)), []
    order = np.argsort(events[:, 0], kind='stable')
    out_ev, out_meta = [], []
    for k in order:
        s, e = events[k]
        m = dict(meta[k]) if k < len(meta) else {}
        if out_ev and s - out_ev[-1][1] <= gap_ms:
            out_ev[-1][1] = max(out_ev[-1][1], e)
            prev = out_meta[-1]
            n0, n1 = prev.get('n_positive_windows'), m.get('n_positive_windows')
            if isinstance(n0, int) and isinstance(n1, int):
                prev['mean_prob'] = (prev['mean_prob'] * n0 + m['mean_prob'] * n1) / float(n0 + n1)
                prev['max_prob'] = max(prev['max_prob'], m['max_prob'])
                prev['n_positive_windows'] = n0 + n1
        else:
            out_ev.append([float(s), float(e)])
            out_meta.append(m)
    return np.asarray(out_ev, dtype=float), out_meta


def _process_consensus_file(data_path: Path, set_path: Optional[Path], args: argparse.Namespace):
    """Process a single data file with Consensus detection (Hilbert + STE + MNI)."""

    if args.verbose:
        print('\nProcessing (Consensus): {}'.format(data_path))

    raw_data, Fs = _load_and_scale_data(data_path, set_path, args)

    min_freq_default, _ = _default_freqs(data_path, args.max_freq)
    max_freq_default = ste_default_max_freq(Fs)

    hilbert_params = {
        'epoch': float(args.epoch_sec),
        'sd_num': float(args.hilbert_threshold_sd),
        'min_duration': float(args.min_duration_ms),
        'min_freq': float(args.min_freq) if args.min_freq is not None else min_freq_default,
        'max_freq': float(args.max_freq) if args.max_freq is not None else max_freq_default,
        'required_peak_number': int(args.required_peaks),
        'required_peak_sd': float(args.required_peak_sd),
        'boundary_fraction': 0.3,
    }

    ste_params = {
        'threshold': float(args.ste_threshold),
        'window_size': STE_DEF['window_size_s'],
        'overlap': STE_DEF['overlap'],
        'min_freq': float(args.min_freq) if args.min_freq is not None else min_freq_default,
        'max_freq': float(args.max_freq) if args.max_freq is not None else max_freq_default,
    }

    _warn_ignored_baseline_window(args)
    mni_params = _mni_params_from_args(args, float(args.min_freq) if args.min_freq is not None else min_freq_default,
                                       float(args.max_freq) if args.max_freq is not None else max_freq_default,
                                       prefix='mni_')

    params = {
        'voting_strategy': args.voting_strategy,
        'overlap_threshold_ms': float(args.overlap_threshold_ms),
        'hilbert': hilbert_params,
        'ste': ste_params,
        'mni': mni_params,
    }

    result = consensus_detect_events(
        raw_data, Fs,
        hilbert_params=hilbert_params,
        ste_params=ste_params,
        mni_params=mni_params,
        voting_strategy=args.voting_strategy,
        overlap_threshold_ms=float(args.overlap_threshold_ms),
        return_info=True,
    )
    events, info = result if isinstance(result, tuple) else (result, {})
    params['failed_detectors'] = dict(info.get('failed_detectors') or {})
    for name, reason in params['failed_detectors'].items():
        print(f'  Warning: {data_path}: consensus without the {name} detector, which failed ({reason})',
              file=sys.stderr)

    return _save_results(events, params, data_path, set_path, args, method_tag='CON')



def _compute_speed_at_events(events_ms, pos_file, custom_ppm, fs_eeg=None, verbose=False):
    """
    Animal speed (cm/s) at each event's midpoint, from the .pos file.

    Uses animal_tracking.load_speed: positions in cm (custom_ppm; the .pos header value only if
    custom_ppm is None), bad tracking removed, 0.4-s smoothing, speed2D, then interpolation at the
    event time. (Before 2026-12 this used raw pixels per frame, ignored custom_ppm and indexed the
    speed trace as if no frames had been dropped.)  fs_eeg is unused and kept for compatibility.

    Returns np.ndarray (N,) (NaN where tracking is missing) or None if the .pos file is unusable.
    """
    try:
        from .core.animal_tracking import load_speed, speed_at_times
        pos_file = Path(pos_file)
        if not pos_file.exists():
            if verbose:
                print(f"    Position file not found: {pos_file}")
            return None
        if custom_ppm is None:
            print(f"    Warning: no --ppm given; using pixels_per_metre from {pos_file.name} "
                  f"(check it: some rigs/eras store a wrong value)")
        t, v = load_speed(pos_file, custom_ppm)
        ev = np.asarray(events_ms, dtype=float).reshape(-1, 2)
        speeds = speed_at_times(t, v, ev.mean(axis=1) / 1000.0)
        if verbose:
            print(f"    Speed at {len(speeds)} events from {pos_file.name} "
                  f"(median {np.nanmedian(speeds) if len(speeds) else float('nan'):.2f} cm/s)")
        return speeds
    except Exception as e:
        if verbose:
            import traceback
            print(f"    Error computing speed: {e}")
            traceback.print_exc()
        return None


def _json_safe(value):
    """Plain JSON types; infinity and NaN become null (json.dump would write Infinity/NaN, which is not JSON)."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return str(value) if isinstance(value, Path) else value


def _save_results(events, params, data_path, set_path, args, method_tag, merge=True, ids=None, extra_columns=None,
                  n_events=None):
    """Helper to save events and settings to disk.

    merge=False skips the 25-ms merge (the caller already merged); ids / extra_columns (dict of per-row lists,
    e.g. the DL scan's 'Is Burst:' column) override the generated IDs and add columns; n_events is the count
    reported and returned (default: all rows).
    """
    # Ensure events is a numpy array
    events = np.asarray(events)
    if events.ndim == 1 and len(events) == 0:
        events = np.empty((0, 2))

    # Apply 25ms merge standard per literature definition
    if merge and method_tag != 'CON' and len(events) > 0:
        events_before_merge = len(events)
        events = _merge_events_25ms(events)
        if args.verbose and len(events) < events_before_merge:
            print(f'  [Post-processing] Merged {events_before_merge} → {len(events)} events (25ms threshold)')

    out_path = Path(args.output).expanduser() if args.output else None
    scores_path, settings_path = _build_output_paths(
        data_path,
        set_path if set_path and set_path.exists() else None,
        out_path,
        method_tag=method_tag,
        args=args
    )

    for target in (scores_path, settings_path):
        if target.exists():
            raise FileExistsError(f'Output already exists: {target}')
    with open(str(settings_path), 'x', encoding='utf-8') as f:
        serializable_params = _json_safe(params)
        # the analysed recording, so metrics-batch can find its duration without --data
        serializable_params.setdefault('source_file', Path(data_path).resolve().as_posix())
        serializable_params['stlar_version'] = version
        json.dump(serializable_params, f, indent=2, allow_nan=False)

    # Generate IDs
    if len(events) > 0:
        if ids is None:
            ids = ['{}{}'.format(method_tag, idx + 1) for idx in range(len(events))]
        start_times = events[:, 0]
        stop_times = events[:, 1]
    else:
        ids = []
        start_times = []
        stop_times = []

    # Build dataframe
    df_dict = {
        'ID#:': ids,
        'Start Time(ms):': start_times,
        'Stop Time(ms):': stop_times,
        'Settings File:': settings_path.as_posix(),
    }
    for col, values in (extra_columns or {}).items():
        df_dict[col] = list(values) if len(events) > 0 else []
    
    df = pd.DataFrame(df_dict)
    try:
        df.to_csv(str(scores_path), sep='\t', index=False, mode='x')
    except Exception:
        settings_path.unlink(missing_ok=True)
        raise

    if args.verbose:
        print('  Saved settings -> {}'.format(settings_path))

    n_reported = len(events) if n_events is None else int(n_events)
    print('  Detected {} events; saved scores -> {}'.format(n_reported, scores_path))

    return n_reported


def _add_mni_method_args(p):
    """MNI detector choice and published-MNI parameters (docs/MNI_DETECTOR.md), shared by mni- and consensus-batch."""
    p.add_argument('--mni-method', choices=['published', 'percentile'], default=MNI_DEF['method'],
                   help='published = MNI detector of Zelmann et al. 2012 (default); percentile = STLAR\'s '
                        'RMS-percentile detector that STLAR called "MNI" before 2026-12 (reproduces earlier outputs)')
    p.add_argument('--baseline-percentile', type=float, default=MNI_DEF['baseline_percentile'],
                   help='Published MNI: gamma-CDF percentile of baseline energy (default: %(default)g)')
    p.add_argument('--chf-percentile', type=float, default=MNI_DEF['chf_percentile'],
                   help='Published MNI: percentile used without enough baseline (default: %(default)g)')
    p.add_argument('--wavelet-entropy-threshold', type=float, default=MNI_DEF['wavelet_entropy_threshold'],
                   help='Published MNI: baseline if min wavelet entropy > this x WE_max (default: %(default)g)')
    p.add_argument('--min-baseline-s-per-min', type=float, default=MNI_DEF['min_baseline_s_per_min'],
                   help='Published MNI: baseline needed for baseline mode, s per min (default: %(default)g)')
    p.add_argument('--baseline-window', type=float, default=None, help=argparse.SUPPRESS)   # never used; ignored


def build_parser(prog=None) -> argparse.ArgumentParser:
    """Parser of the hfoGUI commands; `prog` is the name shown in usage lines ('stlar' / 'python -m stlar')."""
    parser = argparse.ArgumentParser(prog=prog, description='STLAR command-line utilities')
    sub = parser.add_subparsers(dest='command')

    # --- Import ---
    imp = sub.add_parser('import', help='Import Intan, SpikeGLX (Neuropixels), Open Ephys or NWB recordings',
                         description='Writes recordings of other systems as Axona sessions (.egf, .eeg, .set and, with '
                         'positions, .pos). The recordings are only read. See docs/IMPORT_GUIDE.md.')
    imp.add_argument('inputs', nargs='+', help='Recording(s): a file, or the folder of a recording (a folder of Intan .rhd '
                     'files is one session)')
    imp.add_argument('-o', '--output', help='Folder for the imported sessions (required, except with --list)')
    imp.add_argument('--list', action='store_true', help='Only show what is in the recording: streams, channels, length')
    imp.add_argument('--name', help='Session name (one input only; default: name of the file or folder)')
    imp.add_argument('--stream', help='Which stream / series to import (see --list; default: the LFP)')
    imp.add_argument('--channels', help='Channels: names, numbers from 0, ranges or a port / shank, e.g. A-000,A-004 or '
                     '0-7 or "Port A" (default: all)')
    imp.add_argument('--split-ports', action='store_true', help='One session per port / shank (two animals recorded together)')
    imp.add_argument('--start', type=float, default=0.0, metavar='S', help='Import from this second (default: 0)')
    imp.add_argument('--stop', type=float, metavar='S', help='Import up to this second (default: the end)')
    imp.add_argument('--notch', type=float, choices=[50, 60], help='Remove mains hum (default: no; the spatial mapper '
                     'and the graphs filter it themselves)')
    imp.add_argument('--position', help='Text file with three columns: timestamp (s), x, y (cm). Default: '
                     '<recording>_position.csv or .txt next to the recording, or the position in an NWB file')
    imp.add_argument('--position-unit', choices=['cm', 'm', 'mm', 'px'], help='Unit of x and y (default: from the header, '
                     'else cm)')
    imp.add_argument('--position-time', choices=['s', 'ms'], help='Unit of the timestamps (default: from the header, else s)')
    imp.add_argument('--ppm', type=float, help='Pixels per metre, for positions in px')
    y_axis = imp.add_mutually_exclusive_group()
    y_axis.add_argument('--y-down', dest='y_down', action='store_true', default=None,
                        help='y increases downwards, as in camera images (default for px)')
    y_axis.add_argument('--y-up', dest='y_down', action='store_false', help='y increases upwards (default for cm, m, mm)')
    imp.add_argument('-v', '--verbose', action='store_true', help='Show progress and full errors')

    # --- Hilbert Parser ---
    hilbert = sub.add_parser('hilbert-batch', help='Run Hilbert-based automatic detection headlessly')
    hilbert.add_argument('-f', '--file', required=True, help='Path to .eeg/.egf file or directory to process recursively')
    hilbert.add_argument('-s', '--set-file', help='Optional .set file or directory; defaults to sibling of the data file')
    hilbert.add_argument('-o', '--output', help='Output directory; scores saved as <session>.txt, defaults to HFOScores/<session>/<session>_HIL.txt')
    hilbert.add_argument('--epoch-sec', type=float, default=HILBERT['epoch_s'],
                         help='Epoch length in seconds (default: %(default)g)')
    hilbert.add_argument('--threshold-sd', type=float, default=HILBERT['threshold_sd'],
                         help='Envelope threshold in SD above mean (default: %(default)g)')
    hilbert.add_argument('--min-duration-ms', type=float, default=HILBERT['min_duration_ms'],
                         help='Minimum event duration in ms (default: %(default)g)')
    hilbert.add_argument('--min-freq', type=float, help='Minimum bandpass frequency (Hz). Default 80 Hz')
    hilbert.add_argument('--max-freq', type=float, help='Maximum bandpass frequency (Hz). Default 125 Hz for EEG, 500 Hz for EGF')
    hilbert.add_argument('--required-peaks', type=int, default=HILBERT['required_peaks'],
                         help='Minimum peak count inside rectified signal (default: %(default)d)')
    hilbert.add_argument('--required-peak-threshold-sd', type=float, default=HILBERT['required_peak_sd'],
                         help='Peak threshold in SD above mean (default: %(default)g). '
                              'Use --no-required-peak-threshold to disable')
    hilbert.add_argument('--no-required-peak-threshold', action='store_true',
                         help='Disable the peak-threshold SD check')
    hilbert.add_argument('--boundary-percent', type=float, default=HILBERT['boundary_percent'],
                         help='Percent of threshold to find boundaries (default: %(default)g)')
    hilbert.add_argument('--skip-bits2uv', action='store_true',
                         help='Skip bits-to-uV conversion if the .set file is missing')
    hilbert.add_argument('-v', '--verbose', action='store_true', help='Verbose progress logging')
    
    # --- STE Parser ---
    ste = sub.add_parser('ste-batch', help='Run Short-Term Energy (RMS) detection')
    ste.add_argument('-f', '--file', required=True, help='Path to .eeg/.egf file or directory')
    ste.add_argument('-s', '--set-file', help='Optional .set file')
    ste.add_argument('-o', '--output', help='Output directory')
    ste.add_argument('--threshold', type=float, default=STE_DEF['threshold'],
                     help='RMS threshold, SD above the mean windowed RMS (default: %(default)g)')
    ste.add_argument('--window-size', type=float, default=STE_DEF['window_size_s'], help='Window size in seconds (default: %(default)g)')
    ste.add_argument('--overlap', type=float, default=STE_DEF['overlap'], help='Window overlap fraction (default: %(default)g)')
    ste.add_argument('--min-freq', type=float, help='Min frequency (Hz)')
    ste.add_argument('--max-freq', type=float, help='Max frequency (Hz); default min(500 Hz, 99%% of Nyquist); effective value is saved')
    ste.add_argument('--skip-bits2uv', action='store_true', help='Skip bits-to-uV conversion')
    ste.add_argument('-v', '--verbose', action='store_true', help='Verbose logging')

    # --- MNI Parser ---
    mni = sub.add_parser('mni-batch', help='Run MNI detection')
    mni.add_argument('-f', '--file', required=True, help='Path to .eeg/.egf file or directory')
    mni.add_argument('-s', '--set-file', help='Optional .set file')
    mni.add_argument('-o', '--output', help='Output directory')
    _add_mni_method_args(mni)
    mni.add_argument('--threshold-percentile', type=float, default=None,
                     help='--mni-method percentile only: percentile of the 20-ms RMS (default: %g)'
                          % RMS_PCT_DEF['threshold_percentile'])
    mni.add_argument('--peak-validation', action='store_true',
                     help='Published MNI only: add STLAR\'s peak check (>= %d peaks > %g SD of the band-passed '
                          'signal); not part of the published method' % (PEAK_VALIDATION['required_peaks'],
                                                                          PEAK_VALIDATION['peak_threshold_sd']))
    mni.add_argument('--min-freq', type=float, help='Min frequency (Hz)')
    mni.add_argument('--max-freq', type=float, help='Max frequency (Hz); default for the published detector: '
                     'min(500 Hz, 99%% of Nyquist) (effective value is saved); for --mni-method percentile: '
                     'no upper edge (high-pass at --min-freq), as before')
    mni.add_argument('--skip-bits2uv', action='store_true', help='Skip bits-to-uV conversion')
    mni.add_argument('-v', '--verbose', action='store_true', help='Verbose logging')

    # --- Consensus Parser ---
    consensus = sub.add_parser('consensus-batch', help='Run Consensus detection (Hilbert + STE + MNI voting)')
    consensus.add_argument('-f', '--file', required=True, help='Path to .eeg/.egf file or directory to process recursively')
    consensus.add_argument('-s', '--set-file', help='Optional .set file or directory')
    consensus.add_argument('-o', '--output', help='Output directory')
    consensus.add_argument('--epoch-sec', type=float, default=HILBERT['epoch_s'],
                           help='Hilbert epoch length in seconds (default: %(default)g)')
    consensus.add_argument('--hilbert-threshold-sd', type=float, default=HILBERT['threshold_sd'],
                           help='Hilbert threshold in SD (default: %(default)g)')
    consensus.add_argument('--ste-threshold', type=float, default=STE_DEF['threshold'], help='STE threshold in RMS SD (default: %(default)g)')
    _add_mni_method_args(consensus)
    consensus.add_argument('--mni-percentile', type=float, default=None,
                           help='--mni-method percentile only: RMS percentile (default: %g)'
                                % RMS_PCT_DEF['threshold_percentile'])
    consensus.add_argument('--min-duration-ms', type=float, default=HILBERT['min_duration_ms'],
                           help='Minimum event duration in ms (default: %(default)g)')
    consensus.add_argument('--min-freq', type=float, help='Minimum bandpass frequency (Hz). Default 80 Hz')
    consensus.add_argument('--max-freq', type=float, help='Maximum bandpass frequency (Hz). Default min(500 Hz, 99%% of Nyquist); effective value is saved')
    consensus.add_argument('--required-peaks', type=int, default=HILBERT['required_peaks'],
                           help='Hilbert minimum peak count (default: %(default)d)')
    consensus.add_argument('--required-peak-sd', type=float, default=HILBERT['required_peak_sd'],
                           help='Hilbert peak threshold in SD (default: %(default)g)')
    consensus.add_argument('--voting-strategy', choices=['strict', 'majority', 'any'], default='majority', 
                          help='Voting rule: strict=3/3, majority=2/3, any=1/3 (default: majority)')
    consensus.add_argument('--overlap-threshold-ms', type=float, default=20.0, help='Overlap window in ms (default: 20)')
    consensus.add_argument('--skip-bits2uv', action='store_true', help='Skip bits-to-uV conversion')
    consensus.add_argument('-v', '--verbose', action='store_true', help='Verbose logging')

    # --- Deep Learning Parser ---
    dl = sub.add_parser('dl-batch', help='Run Deep Learning detection')
    dl.add_argument('-f', '--file', required=True, help='Path to .eeg/.egf file or directory')
    dl.add_argument('-s', '--set-file', help='Optional .set file')
    dl.add_argument('-o', '--output', help='Output directory')
    dl.add_argument('--model-path', required=True, help='Path to trained model file')
    dl.add_argument('--eoi-file', help='Classify candidate events instead of scanning the recording: a score/CSV '
                                       'file (e.g. hilbert-batch _HIL.txt) or a directory searched for the '
                                       'recording\'s hilbert-batch output (<recording>_HIL.txt, '
                                       '<recording>_egf2_HIL.txt for .egf2; same-named recordings are matched by '
                                       'subfolder). Writes accepted events plus <scores>_probs.csv')
    dl.add_argument('--threshold', type=float, default=DL_DEF['threshold'],
                    help='Probability threshold (default: %(default)g)')
    dl.add_argument('--batch-size', type=int, default=DL_DEF['batch_size'], help='Inference batch size (default: %(default)d)')
    dl.add_argument('--window-size', type=float, default=DL_DEF['window_size_s'],
                    help='Window size in seconds (default: %(default)g)')
    dl.add_argument('--overlap', type=float, default=DL_DEF['overlap'], help='Window overlap fraction (default: %(default)g)')
    dl.add_argument('--no-peak-validation', action='store_true',
                    help='Skip the peak check on detections (on by default, as in the GUI)')
    dl.add_argument('--required-peaks', type=int, default=PEAK_VALIDATION['required_peaks'],
                    help='Peak check: minimum peaks (default: %(default)d)')
    dl.add_argument('--peak-threshold-sd', type=float, default=PEAK_VALIDATION['peak_threshold_sd'],
                    help='Peak check: threshold in SD of the band-passed signal (default: %(default)g)')
    dl.add_argument('--peak-min-freq', type=float, default=DL_DEF['peak_band_hz'][0],
                    help='Peak check band, low edge in Hz (default: %(default)g)')
    dl.add_argument('--peak-max-freq', type=float, default=DL_DEF['peak_band_hz'][1],
                    help='Peak check band, high edge in Hz (default: %(default)g; capped at Nyquist)')
    dl.add_argument('--use-cwt', action='store_true', help='Use CWT scalogram preprocessing (required for models trained with --use-cwt)')
    dl.add_argument('--fs', type=float, default=4800, help='Sampling frequency in Hz (required when --use-cwt is enabled; default: 4800)')
    dl.add_argument('--debug-cwt', type=str, help='Save CWT scalogram images to directory for debugging')
    dl.add_argument('--gap-threshold', type=float, default=DL_DEF['gap_threshold_s'], help='Gap in seconds for merging nearby detections (default: 0.05 = 50ms for ripples; use 0.5 for longer epileptic events)')
    dl.add_argument('--dump-probs', action='store_true', help='Print per-window probability stats')
    dl.add_argument('--skip-bits2uv', action='store_true', help='Skip bits-to-uV conversion')
    dl.add_argument('-v', '--verbose', action='store_true', help='Verbose logging')

    # --- Prepare DL Training Data Parser ---
    prepare_dl = sub.add_parser('prepare-dl', help='Read EOIs from file and prepare for DL training with region presets')
    prepare_dl.add_argument('--eoi-file', help='Path to EOI file (.txt, .csv with start_ms,stop_ms columns). Required for single-session mode.')
    prepare_dl.add_argument('--egf-file', help='Path to .egf data file for signal. Required for single-session mode.')
    prepare_dl.add_argument('--batch-dir', help='Directory containing subdirectories with .egf and EOI files. Enables batch mode.')
    prepare_dl.add_argument('--set-file', help='Optional .set file for bits-to-uV conversion')
    prepare_dl.add_argument('-o', '--output', help='Output directory for segments and manifest.csv. Required for single-session mode.')
    prepare_dl.add_argument('--region', choices=['None', 'LEC', 'Hippocampus', 'MEC'], default='None',
                           help='Brain region preset (None, LEC, Hippocampus, MEC; default: None)')
    prepare_dl.add_argument('--pos-file', help='Optional .pos file for behavior gating with speed data')
    prepare_dl.add_argument('--ppm', type=float, help='Pixels per metre for .pos file (e.g., 485)')
    prepare_dl.add_argument('--prefix', default='seg', help='Prefix for segment filenames (default: seg)')
    prepare_dl.add_argument('--skip-bits2uv', action='store_true', help='Skip bits-to-uV conversion')
    prepare_dl.add_argument('--split-train-val', action='store_true', help='Split events into train/val (requires --allow-event-split; previously implicit)')
    prepare_dl.add_argument('--allow-event-split', action='store_true', help='Opt in to unsafe event-wise splitting: subjects/sessions may overlap and inflate validation; prefer subject-wise splits')
    prepare_dl.add_argument('--val-fraction', type=float, default=0.2, help='Fraction of data for validation (default: 0.2)')
    prepare_dl.add_argument('--random-seed', type=int, default=42, help='Random seed for reproducible splits (default: 42)')
    prepare_dl.add_argument('--allow-unlabelled', action='store_true',
                            help='Write segments/manifest even if the EOI file has no label/score column (inference '
                                 'manifests; empty labels). Without it, unlabelled EOIs are an error: train-dl needs '
                                 'labels 1 (HFO) / 0 (not HFO) from scored or curated events')
    prepare_dl.add_argument('-v', '--verbose', action='store_true', help='Verbose logging')

    # --- Train DL Model Parser ---
    train_dl = sub.add_parser('train-dl', help='Train DL model on prepared data')
    train_dl.add_argument('--train', help='Path to train manifest CSV (single-session mode)')
    train_dl.add_argument('--val', help='Path to val manifest CSV (single-session mode)')
    train_dl.add_argument('--batch-dir', help='Directory with subdirectories containing manifest_train.csv and manifest_val.csv (batch mode)')
    train_dl.add_argument('--epochs', type=int, default=15, help='Number of training epochs (default: 15)')
    train_dl.add_argument('--batch-size', type=int, default=64, help='Training batch size (default: 64)')
    train_dl.add_argument('--lr', type=float, default=1e-3, help='Learning rate (default: 1e-3)')
    train_dl.add_argument('--weight-decay', type=float, default=1e-4, help='L2 regularization (default: 1e-4)')
    train_dl.add_argument('--out-dir', type=str, default='models', help='Output directory for checkpoints (default: models)')
    train_dl.add_argument('--num-workers', type=int, default=2, help='DataLoader workers (default: 2)')
    train_dl.add_argument('--model-type', type=int, default=None, help=MODEL_TYPE_HELP)
    train_dl.add_argument('--use-cwt', action='store_true', help='CWT scalogram preprocessing; model type 6 (HFO_2D_CNN) only, selected automatically when --model-type is omitted')
    train_dl.add_argument('--fs', type=float, default=4800.0, help='Sampling frequency in Hz (required for --use-cwt, default: 4800.0)')
    train_dl.add_argument('--debug-cwt', type=str, default=None, help='With --use-cwt: save CWT scalogram images to this directory for inspection')
    train_dl.add_argument('--no-plot', action='store_true', help='Disable saving training curve plots')
    train_dl.add_argument('--gui', action='store_true', help='Show real-time training GUI with live plots')
    train_dl.add_argument('-v', '--verbose', action='store_true', help='Verbose logging')

    # --- Export DL Model Parser ---
    export_dl = sub.add_parser('export-dl', help='Export trained model to TorchScript (and optionally ONNX)')
    export_dl.add_argument('--ckpt', help='Path to best.pt checkpoint file (single-session mode)')
    export_dl.add_argument('--batch-dir', help='Directory with subdirectories containing best.pt checkpoints (batch mode)')
    export_dl.add_argument('--onnx', help='Optional ONNX output (needs onnx + onnxscript: pip install -r requirements-onnx.txt): '
                                         'path in single-session mode, file name in each session\'s model folder in batch mode. '
                                         'Omit for TorchScript only')
    export_dl.add_argument('--ts', help='TorchScript output path (single-session mode, required), or file name in batch mode '
                                       '(default <session>_model.pt)')
    export_dl.add_argument('--example-len', type=int, default=2000, help='Example segment length for tracing (default: 2000)')
    export_dl.add_argument('--model-type', type=int, default=None, help=MODEL_TYPE_HELP + ' (read from the checkpoint; '
                           'an explicit value must match it)')
    export_dl.add_argument('--use-cwt', action='store_true', help='Model takes CWT scalograms (type 6); optional, the checkpoint records the type')
    export_dl.add_argument('-v', '--verbose', action='store_true', help='Verbose logging')

    # --- Stand-out detector (experimental) ---
    so = sub.add_parser('standout-batch', help='Detect events that stand out from their surroundings, without broadband '
                                               'artifacts (experimental)',
                        description='See docs/STANDOUT_DETECTOR.md.')
    so.add_argument('-f', '--file', required=True, help='Path to .egf file or directory')
    so.add_argument('-s', '--set-file', help='Optional .set file')
    so.add_argument('-o', '--output', help='Output directory')
    so.add_argument('--preset', required=True, choices=['lec-ripple', 'ca1-ripple', 'fast-ripple'],
                    help='100-160, 100-250 or 250-500 Hz, each with its tested limits')
    so.add_argument('--standout', type=float, help='Peak over the median around it (default: 3.7, 4.5 and 2.2)')
    so.add_argument('--keep-broadband', action='store_true', help='Also save events that look like muscle, spikes or movement; '
                                                                  'the column Broadband: marks them')
    so.add_argument('--no-shape-check', action='store_true', help='Do not check the shape (artifacts are then counted as events)')
    so.add_argument('--no-noise-check', action='store_true', help='Do not measure how many events noise alone would give')
    so.add_argument('--skip-bits2uv', action='store_true', help='Skip bits-to-uV conversion')
    so.add_argument('-v', '--verbose', action='store_true', help='Verbose logging')

    # --- Labels for detected events (experimental) ---
    lab = sub.add_parser('label-events', help='Label detected events as ripple, fast ripple, both or broadband (experimental)',
                         description='Learns the labels from known events that it adds to quiet moments of the same recording; no '
                                     'scoring is needed. See docs/EVENT_LABELS.md.')
    lab.add_argument('-f', '--file', help='One recording (.egf)')
    lab.add_argument('--events', help='Its events: a STLAR score file (.txt) or a CSV with start_ms and stop_ms')
    lab.add_argument('--list', help='Many recordings: CSV with the columns recording and events (optional: animal, set_file)')
    lab.add_argument('--band', choices=['ripple', 'fast_ripple'], required=True, help='Band in which the events were detected')
    lab.add_argument('-o', '--output', required=True, help='Folder for the tables')
    lab.add_argument('--seed', type=int, default=0, help='Random seed (default: %(default)d)')
    lab.add_argument('--skip-bits2uv', action='store_true', help='Skip bits-to-uV conversion')
    lab.add_argument('-v', '--verbose', action='store_true', help='Verbose logging')
    lab.add_argument('--min-freq', type=float, help='Low edge of that band in Hz (default: 100 for ripples, 250 for fast ripples)')
    lab.add_argument('--max-freq', type=float, help='High edge in Hz (default: 250 for ripples, e.g. 160 in LEC; 500 for fast '
                                                    'ripples)')

    # --- A whole study with fixed settings ---
    study = sub.add_parser('study', help='Ripples and fast ripples in all recordings of a study, with settings kept in one file',
                           description='See docs/STUDY.md.')
    study.add_argument('--settings', required=True, help='Built-in settings (lec-paper) or a .json file')
    study.add_argument('--list', required=True, help='CSV with the columns recording (or lfp_file) and animal; optional: group, '
                                                     'set_file, pos_file')
    study.add_argument('--root', help='Folder the paths in the list start from (default: the folder of the list)')
    study.add_argument('-o', '--output', required=True, help='Folder for the results; a stopped run continues there')
    study.add_argument('--jobs', type=int, default=1, help='Recordings analysed at the same time (about 1.5 GB of memory each; '
                                                           'default: %(default)d)')

    # --- Event network (experimental) ---
    page = sub.add_parser('scoring-page', help='Make a blind scoring page (one HTML file) from recordings',
                          description='Draws events of all sizes at random and writes a page to score them as Real, Not real or '
                          'Unsure, on a computer or phone. See docs/EVENT_NETWORK.md.')
    page.add_argument('--list', required=True, help='CSV with the columns recording and animal (optional: set_file)')
    page.add_argument('--band', choices=['ripple', 'fast_ripple'], required=True, help='What to score')
    page.add_argument('-o', '--output', required=True, help='Folder for scoring_page.html and scoring_key.csv')
    page.add_argument('-n', '--events', type=int, default=150, help='Number of different events (default: %(default)d)')
    page.add_argument('--repeats', type=int, default=15, help='Events shown twice, to measure consistency (default: %(default)d)')
    page.add_argument('--noise', type=int, default=20, help='Noise bursts hidden among the events, to measure how often noise '
                                                           'is called real (default: %(default)d)')
    page.add_argument('--seed', type=int, default=0, help='Random seed (default: %(default)d)')
    train_ev = sub.add_parser('train-events', help='Train the event network (experimental) and compare it with the other detectors',
                              description='Trains on scored events and tests on animals left out of the training. '
                              'See docs/EVENT_NETWORK.md.')
    train_ev.add_argument('--list', help='Completely scored recordings: CSV with the columns recording, animal, events '
                                         '(a score file); optional: set_file, start_s and stop_s of the scored stretch')
    train_ev.add_argument('--scored', help='Judged events: scoring_key.csv of a scoring page')
    train_ev.add_argument('--answers', help='answers.csv saved from the scoring page')
    train_ev.add_argument('--band', choices=['ripple', 'fast_ripple'], required=True, help='Kind of event')
    train_ev.add_argument('-o', '--output', required=True, help='Folder for the model and the comparison')
    train_ev.add_argument('--pretrained', help='Start from this event network (it may be of the other band)')
    train_ev.add_argument('--steps', type=int, help='Training steps (default: 6 per real event, 300 to 1200)')
    train_ev.add_argument('--folds', type=int, default=5, help='Number of tests on left-out animals (default: %(default)d; '
                                                               'at most the number of animals)')
    train_ev.add_argument('--no-comparison', action='store_true', help='Do not run Hilbert, STE, MNI and consensus')
    train_ev.add_argument('--seed', type=int, default=0, help='Random seed (default: %(default)d)')
    events = sub.add_parser('events-batch', help='Detect events with an event network (experimental)')
    events.add_argument('-f', '--file', required=True, help='Path to .egf file or directory')
    events.add_argument('-s', '--set-file', help='Optional .set file')
    events.add_argument('-o', '--output', help='Output directory')
    events.add_argument('--model', required=True, help='event_network.pt made by train-events, or ca1-ripple (comes with STLAR)')
    events.add_argument('--threshold', type=float, help='Probability threshold (default: the one stored in the model)')
    for q in (page, train_ev, events):
        q.add_argument('--skip-bits2uv', action='store_true', help='Skip bits-to-uV conversion')
        q.add_argument('-v', '--verbose', action='store_true', help='Verbose logging')
    for q in (page, train_ev):
        q.add_argument('--min-freq', type=float, help='Band of the size measure and the other detectors, low edge in Hz '
                                                      '(default: 100 for ripples, 250 for fast ripples)')
        q.add_argument('--max-freq', type=float, help='High edge in Hz (default: 250 for ripples, e.g. 160 in LEC; 500 for '
                                                      'fast ripples)')

    # --- HFO Metrics Parser ---
    metrics_parser = sub.add_parser('metrics-batch', help='Compute HFO metrics from scores files')
    metrics_parser.add_argument('-f', '--scores', required=True, help='Path to scores file or directory with scores files')
    metrics_parser.add_argument('--data', help='Path to directory with data files (.eeg/.egf) for duration inference')
    metrics_parser.add_argument('--duration-min', type=float, help='Fallback recording duration in minutes')
    metrics_parser.add_argument('--preset', help='Region preset name (e.g., LEC, Hippocampus, MEC)')
    metrics_parser.add_argument('--preset-file', help='Optional JSON file with region presets to override/extend defaults')
    metrics_parser.add_argument('--band', help='Comma-separated band/label filters (matches label/score column)')
    metrics_parser.add_argument('--behavior-gating', action='store_true', help='Apply behavior gating (speed thresholds) if speed column exists or can be computed from .pos file')
    metrics_parser.add_argument('--speed-min', type=float, help='Override min speed for behavior gating (cm/s)')
    metrics_parser.add_argument('--speed-max', type=float, help='Override max speed for behavior gating (cm/s)')
    metrics_parser.add_argument('--pos-file', help='Optional .pos file for computing speed during behavior gating')
    metrics_parser.add_argument('--ppm', type=float, help='Pixels per meter for .pos file conversion (e.g., 500, 600)')
    metrics_parser.add_argument('--save-filtered', action='store_true', help='Save preset-annotated filtered scores to filtered_scores/ subdirectory')
    metrics_parser.add_argument('--include-dl-bursts', action='store_true',
                                help='Count DL bursts (merged DL positive stretches > 2 s, "Is Burst: True" rows of '
                                     'dl-batch output) as events. Default: excluded from counts and rates, and '
                                     'reported as dl_bursts_excluded')
    metrics_parser.add_argument('-o', '--output', help='Output directory for metrics (default: scores parent dir)')
    metrics_parser.add_argument('-v', '--verbose', action='store_true', help='Verbose logging')

    # --- Filter Scores Parser ---
    filter_parser = sub.add_parser('filter-scores', help='Filter scores by duration or criteria')
    filter_parser.add_argument('-f', '--scores', required=True, help='Path to scores file to filter')
    filter_parser.add_argument('--min-duration-ms', type=float, help='Minimum event duration in milliseconds')
    filter_parser.add_argument('--max-duration-ms', type=float, help='Maximum event duration in milliseconds')
    filter_parser.add_argument('--preset', help='Region preset name (e.g., LEC, Hippocampus, MEC)')
    filter_parser.add_argument('--preset-file', help='Optional JSON file with region presets to override/extend defaults')
    filter_parser.add_argument('--band', help='Comma-separated band/label filters (matches label/score column)')
    filter_parser.add_argument('--behavior-gating', action='store_true', help='Apply behavior gating (speed thresholds) if speed column exists or can be computed from .pos file')
    filter_parser.add_argument('--speed-min', type=float, help='Override min speed for behavior gating (cm/s)')
    filter_parser.add_argument('--speed-max', type=float, help='Override max speed for behavior gating (cm/s)')
    filter_parser.add_argument('--pos-file', help='Optional .pos file for computing speed during behavior gating')
    filter_parser.add_argument('--ppm', type=float, help='Pixels per meter for .pos file conversion (e.g., 500, 600)')
    filter_parser.add_argument('-o', '--output', help='Output directory for filtered scores (default: scores parent dir)')
    filter_parser.add_argument('-v', '--verbose', action='store_true', help='Verbose logging')

    return parser


def _batch_errors_folder(args: argparse.Namespace, input_path: Path) -> Path:
    """Folder that receives batch_errors.csv: the -o directory (or the -o file's folder), else the scanned folder."""
    if getattr(args, 'output', None):
        out = Path(args.output).expanduser()
        return out if _output_is_dir(out, True) else out.parent
    return input_path


def _run_batch_job(args: argparse.Namespace, process_func):
    """Generic batch runner that iterates files and calls process_func.

    Returns the process exit status (hfoGUI.batch_status): single-file mode returns 0 or raises; folder mode always
    prints a final summary to stderr, lists failed/skipped recordings in <output>/batch_errors.csv and returns
    0 (all processed), 3 (some failed or skipped) or 4 (nothing processed).
    """
    input_path = Path(args.file).expanduser()
    
    # Check if input is a directory
    if input_path.is_dir():
        set_dir = Path(args.set_file).expanduser() if getattr(args, 'set_file', None) else None
        if set_dir is not None and not set_dir.is_dir():
            raise UsageError(f'-s must be an existing folder of .set files when -f is a folder: {set_dir}')
        print('Scanning directory: {}'.format(input_path))
        data_files = _find_data_files(input_path)
        args._folder_mode, args._recordings, args._set_dir = True, data_files, set_dir is not None

        def find_set(data_path):
            return (_find_set_file(data_path) if set_dir is None else
                    _find_set_in_dir(data_path, set_dir, input_path, data_files))
        report = BatchReport(args.command if getattr(args, 'command', None) else 'batch')

        if not data_files:
            print('No .eeg or .egf files found in directory')
            report.note = 'No .eeg/.egf recordings found in {}'.format(input_path)
            return report.finish(None)
        
        print('Found {} data file(s)'.format(len(data_files)))

        # A shared output directory (or file) can map distinct inputs to the
        # same score name. Reject the whole batch before the first write.
        if args.output:
            output = Path(args.output).expanduser()
            names = []
            for data_path in data_files:
                set_path = find_set(data_path)
                if not set_path and not args.skip_bits2uv:
                    continue
                names.append(str(output if not _output_is_dir(output, True) else output / _output_session_base(data_path, set_path)).casefold())
            if len(names) != len(set(names)):
                raise ValueError('Batch output paths collide; use separate output directories')

        # Track summary statistics
        successful = 0
        failed = 0
        total_events = 0
        file_results = []
        
        # Process each data file
        for data_path in data_files:
            set_path = find_set(data_path)
            if not set_path and not args.skip_bits2uv:
                # Reported and counted (used to be silent without --verbose, and the batch still exited 0)
                where = ' in {}'.format(set_dir) if set_dir is not None else ''
                print('  Skipping {} (no .set file found{}, use --skip-bits2uv to process anyway)'.format(data_path, where))
                report.skip(data_path, 'no .set file found{} (use --skip-bits2uv to process without bits->uV '
                                       'scaling)'.format(where))
                continue
            
            try:
                event_count = process_func(data_path, set_path, args)
                successful += 1
                total_events += event_count
                file_results.append((data_path.name, event_count))
                report.ok(data_path)
            except Exception as e:
                print('  Error processing {}: {}'.format(data_path, e))
                failed += 1
                report.fail(data_path, '{}: {}'.format(type(e).__name__, e))
                if args.verbose:
                    import traceback
                    traceback.print_exc()
                continue
        
        # Print summary
        print('\n' + '='*60)
        print('BATCH PROCESSING SUMMARY')
        print('='*60)
        print('Total files found:     {}'.format(len(data_files)))
        print('Successfully processed: {}'.format(successful))
        print('Failed:                 {}'.format(failed))
        print('Skipped:                {}'.format(len(report.skipped)))
        print('Total HFOs detected:    {}'.format(total_events))
        if successful > 0:
            print('Average per file:       {:.1f}'.format(total_events / float(successful)))
        print('='*60)
        
        if args.verbose and file_results:
            print('\nPer-file event counts:')
            for fname, count in file_results:
                print('  {}: {} events'.format(fname, count))

        return report.finish(_batch_errors_folder(args, input_path))
    
    else:
        # Single file mode
        if not input_path.exists():
            raise FileNotFoundError('Data file not found: {}'.format(input_path))
        
        set_input = Path(args.set_file).expanduser() if args.set_file else None
        
        # If set_file is a directory, try to find the matching set file
        if set_input and set_input.is_dir():
            set_path = _find_set_in_dir(input_path, set_input)
            args._set_dir = True
            if set_path is None and not args.skip_bits2uv:
                raise FileNotFoundError('No {}.set in {} (pass --skip-bits2uv to continue without scaling)'.format(
                    input_path.stem, set_input))
        else:
            set_path = set_input if set_input else input_path.with_suffix('.set')
        
        if set_path and not set_path.exists() and not args.skip_bits2uv:
            raise FileNotFoundError('Set file not found: {} (pass --skip-bits2uv to continue without scaling)'.format(set_path))
        
        process_func(input_path, set_path, args)
        return EXIT_OK


def run_hilbert_batch(args: argparse.Namespace):
    return _run_batch_job(args, _process_single_file)


def run_ste_batch(args: argparse.Namespace):
    return _run_batch_job(args, _process_ste_file)


def run_mni_batch(args: argparse.Namespace):
    _check_mni_args(args)
    return _run_batch_job(args, _process_mni_file)


def run_consensus_batch(args: argparse.Namespace):
    _check_mni_args(args, prefix='mni_')
    return _run_batch_job(args, _process_consensus_file)


def run_dl_batch(args: argparse.Namespace):
    # Optional dependency check: Torch required for DL detection
    try:
        import torch  # noqa: F401
    except Exception:
        print("\nDeep Learning detection requires PyTorch.\n", file=sys.stderr)
        print("Install with: pip install torch", file=sys.stderr)
        print("Optional (for ONNX models): pip install onnxruntime", file=sys.stderr)
        print("\nTip: Activate your environment first (e.g., 'conda activate stlar').", file=sys.stderr)
        print("Exit code {}: {}".format(EXIT_MISSING_DEPENDENCY, EXIT_CODE_MEANINGS[EXIT_MISSING_DEPENDENCY]),
              file=sys.stderr)
        return EXIT_MISSING_DEPENDENCY
    if str(args.model_path).lower().endswith('.onnx'):
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            raise MissingDependencyError('dl-batch: an .onnx model needs onnxruntime, which is not installed: pip '
                                         'install onnxruntime, or use the TorchScript (.pt) model from export-dl') from None
    if getattr(args, 'use_cwt', False) and getattr(args, 'eoi_file', None):
        raise UsageError('dl-batch: --use-cwt (model type 6) is not supported with --eoi-file: candidate '
                         'classification takes 1-D segments; scan the recording instead (omit --eoi-file)')
    return _run_batch_job(args, _process_dl_file)


def _split_train_val(manifest_df, val_fraction=0.2, random_seed=42, verbose=False):
    """
    Split manifest dataframe into train and validation sets.
    Uses random event-wise split (stratified if label column exists).
    
    Args:
        manifest_df: DataFrame with manifest data
        val_fraction: Fraction of events for validation (0.0-1.0)
        random_seed: Random seed for reproducibility
        verbose: Print verbose output
    
    Returns:
        train_df, val_df: Split dataframes
    """
    if not 0 < val_fraction < 1:
        raise ValueError('validation fraction must be strictly between 0 and 1')
    if len(manifest_df) < 2:
        raise ValueError('event split requires at least two segments')
    if 'segment_path' not in manifest_df or manifest_df['segment_path'].isna().any():
        raise ValueError('event split requires segment paths')
    import os
    paths = manifest_df['segment_path'].astype(str).map(lambda p: os.path.normcase(os.path.abspath(p)))
    if paths.duplicated().any():
        raise ValueError('duplicate segment paths cannot be split safely')
    np.random.seed(random_seed)
    
    n_total = len(manifest_df)
    n_val = max(1, int(n_total * val_fraction))
    n_train = n_total - n_val
    
    # Try to do stratified split by label if label column exists
    if 'label' in manifest_df.columns and manifest_df['label'].notna().sum() > 0:
        # Stratified split to preserve label distribution
        from sklearn.model_selection import train_test_split
        try:
            train_df, val_df = train_test_split(
                manifest_df,
                test_size=val_fraction,
                random_state=random_seed,
                stratify=manifest_df['label'].fillna('unknown')
            )
            if verbose:
                print(f"\nUsing stratified split (preserving label distribution)")
        except Exception as e:
            # Fall back to random split if stratification fails
            if verbose:
                print(f"\nWarning: Stratified split failed ({e}), using random split")
            indices = np.random.permutation(n_total)
            val_indices = indices[:n_val]
            train_indices = indices[n_val:]
            train_df = manifest_df.iloc[train_indices].copy()
            val_df = manifest_df.iloc[val_indices].copy()
    else:
        # Random event-wise split
        indices = np.random.permutation(n_total)
        val_indices = indices[:n_val]
        train_indices = indices[n_val:]
        train_df = manifest_df.iloc[train_indices].copy()
        val_df = manifest_df.iloc[val_indices].copy()
        if verbose:
            print(f"\nUsing random event-wise split")
    
    # Reset indices
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    
    return train_df, val_df


def _find_eoi_file(session_dir):
    """Find an EOI file (.txt or .csv) in a session directory (never the batch_errors.csv of an earlier batch)."""
    session_path = Path(session_dir)
    for pattern in ['*.txt', '*.csv']:
        matches = [p for p in session_path.glob(pattern) if p.name.lower() != ERRORS_CSV]
        if matches:
            return matches[0]
    return None


def _find_egf_file(session_dir):
    """Find an EGF file in a session directory."""
    session_path = Path(session_dir)
    matches = list(session_path.glob('*.egf'))
    if matches:
        return matches[0]
    return None


def _process_single_session(eoi_path, egf_path, output_dir, args, region_preset):
    """Process a single session: load EOIs, extract segments, create manifest.
    
    Args:
        eoi_path: Path object to EOI file
        egf_path: Path object to EGF file
        output_dir: Path object for output directory
        args: argparse Namespace with common settings
        region_preset: dict with region-specific parameters
    
    Returns:
        tuple: (manifest_df, num_rows)
    """
    from pathlib import Path
    from .core.eoi_exporter import _safe_write_csv
    
    # Load EOI file
    eoi_path = Path(eoi_path)
    if not eoi_path.exists():
        raise FileNotFoundError(f"EOI file not found: {eoi_path}")
    
    # Determine format and load EOIs
    if eoi_path.suffix.lower() == '.csv':
        eoi_df = pd.read_csv(eoi_path)
        if 'start_ms' not in eoi_df.columns or 'stop_ms' not in eoi_df.columns:
            raise ValueError("CSV must have 'start_ms' and 'stop_ms' columns")
        eois_ms = eoi_df[['start_ms', 'stop_ms']].values
        labels = eoi_df['label'].tolist() if 'label' in eoi_df.columns else None
    else:
        # Try to detect format: STLAR output (tab-separated) or generic txt
        eois_ms = []
        labels = []
        
        with open(eoi_path) as f:
            first_line = f.readline().strip()
            f.seek(0)
            
            # Check if it's STLAR format (tab-separated with headers)
            if '\t' in first_line and ('Start Time' in first_line or 'start_ms' in first_line):
                # STLAR format: tab-separated with "Start Time(ms):" and "Stop Time(ms):" columns
                eoi_df = pd.read_csv(eoi_path, sep='\t')
                
                # Handle different column name formats
                start_col = None
                stop_col = None
                
                for col in eoi_df.columns:
                    if 'start' in col.lower() and 'time' in col.lower():
                        start_col = col
                    if 'stop' in col.lower() and 'time' in col.lower():
                        stop_col = col
                
                if start_col is None or stop_col is None:
                    raise ValueError(f"Could not find start/stop time columns. Found: {eoi_df.columns.tolist()}")
                
                eois_ms = eoi_df[[start_col, stop_col]].values
                # IDs are identifiers, not labels. Preserve explicitly supplied scores.
                label_col = next((col for name in ('label', 'score') for col in eoi_df.columns
                                  if col.strip().lower().rstrip(':').strip() == name), None)
                labels = eoi_df[label_col].tolist() if label_col else None
            else:
                # Generic txt format: whitespace-separated start_ms stop_ms [label]
                for line in f:
                    line = line.strip()
                    if not line or line.startswith('#'):
                        continue
                    parts = line.split()
                    if len(parts) >= 2:
                        try:
                            start_ms = float(parts[0])
                            stop_ms = float(parts[1])
                            eois_ms.append([start_ms, stop_ms])
                            labels.append(int(parts[2]) if len(parts) > 2 else None)
                        except ValueError:
                            continue
        
        eois_ms = np.array(eois_ms)
        labels = labels if (labels and any(l is not None for l in labels)) else None
    
    if len(eois_ms) == 0:
        raise ValueError("No EOIs found in file")

    if labels is not None:
        numeric = pd.to_numeric(pd.Series(labels), errors='coerce')
        present = pd.Series(labels).notna()
        if (present & (~numeric.isin([0, 1]))).any():
            raise ValueError('training labels must be numeric 0 or 1; map textual scores explicitly')
        labels = [None if pd.isna(v) else int(v) for v in numeric]

    n_labelled = 0 if labels is None else sum(v is not None for v in labels)
    if n_labelled == 0 and not getattr(args, 'allow_unlabelled', False):
        # Detector output (_HIL.txt etc.) has no labels; the manifests used to be written with an empty label
        # column and train-dl then failed with 'No valid samples ... all had invalid/missing labels'.
        raise InputError(f"{eoi_path.name} has no labels (no label/score column with 0/1 values): train-dl needs "
                         f"labelled events, 1 = HFO, 0 = not HFO, from scored or curated EOIs (score them in the "
                         f"GUI Score window, or use a CSV with start_ms, stop_ms, label). Pass --allow-unlabelled "
                         f"to prepare an unlabelled (inference-only) manifest")
    if labels is not None and 0 < n_labelled < len(labels):
        print(f"Warning: {len(labels) - n_labelled} of {len(labels)} EOIs in {eoi_path.name} have no label; "
              f"train-dl drops them")

    if args.verbose:
        print(f"Loaded {len(eois_ms)} EOIs from {eoi_path}")
    
    # Load .egf signal file using ReadEEG
    egf_path = Path(egf_path)
    if not egf_path.exists():
        raise FileNotFoundError(f"EGF file not found: {egf_path}")
    
    try:
        signal, fs = ReadEEG(str(egf_path))
        signal = np.asarray(signal, dtype=np.float32).flatten()
        
        # Apply bits-to-uV conversion if set file provided
        if args.set_file and not args.skip_bits2uv:
            set_path = Path(args.set_file).expanduser()
            if set_path.exists():
                try:
                    # bits2uV(data, data_path, set_path); it used to be called with the .set path only,
                    # which always raised, so segments (and min_hfo_amplitude_uv) stayed in raw bits
                    signal, conversion_factor = bits2uV(signal, str(egf_path), str(set_path))
                    signal = np.asarray(signal, dtype=np.float32)
                    if args.verbose:
                        print(f"Applied bits-to-uV conversion: factor={conversion_factor}")
                except Exception as e:
                    print(f"Warning: Could not apply bits-to-uV conversion: {e}")
        
        if args.verbose:
            print(f"Loaded EGF signal: {signal.shape} samples at {fs} Hz")
    except Exception as e:
        raise RuntimeError(f"Failed to load EGF file: {e}")
    
    # Get region presets (hardcoded to avoid GUI initialization)
    region_presets = _get_region_presets()
    
    # Handle 'None' option - skip preset filtering
    if args.region == 'None':
        region_preset = {}
        if args.verbose:
            print("No region preset applied (--region None)")
    else:
        region_preset = region_presets.get(args.region, {})
        
        if not region_preset:
            raise ValueError(f"Unknown region: {args.region}")
        
        if args.verbose:
            print(f"Applied region preset: {args.region}")
            print(f"  Frequency bands: {region_preset.get('bands', {})}")
            print(f"  Durations: {region_preset.get('durations', {})}")
            print(f"  Speed range: {region_preset.get('speed_threshold_min_cm_s', 0)}-{region_preset.get('speed_threshold_max_cm_s', 5)} cm/s")
    
    # Load optional .pos file for behavior gating
    speed_signal = None
    pos_file_path = None
    
    # Try to auto-discover .pos file if not provided
    if args.pos_file:
        pos_file_path = Path(args.pos_file).expanduser()
    else:
        # Look for .pos file in same directory as EGF, with same base name
        egf_base = egf_path.stem  # e.g., "recording-1" from "recording-1.egf"
        possible_pos = egf_path.parent / f"{egf_base}.pos"
        if possible_pos.exists():
            pos_file_path = possible_pos
            if args.verbose:
                print(f"Auto-discovered POS file: {pos_file_path}")
    
    if pos_file_path:
        try:
            from .core.animal_tracking import uniform_speed
            if args.ppm is None:
                print(f"Warning: no --ppm given; using pixels_per_metre from {Path(pos_file_path).name}")
            speed_signal = uniform_speed(str(pos_file_path), args.ppm, fs=50.0)   # cm/s on t = k/50 s
            if args.verbose:
                print(f"Loaded POS speed data: {speed_signal[0].shape} samples at {speed_signal[1]} Hz")
        except Exception as e:
            if args.verbose:
                import traceback
                traceback.print_exc()
            print(f"Warning: Could not load POS file: {e}, behavior gating disabled")
    
    # Filter and annotate EOIs with region preset logic
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    rows = []
    speed_min = region_preset.get('speed_threshold_min_cm_s', 0.0)
    speed_max = region_preset.get('speed_threshold_max_cm_s', 5.0)
    bands = region_preset.get('bands', {})
    durations = region_preset.get('durations', {})
    
    for idx, (s_ms, e_ms) in enumerate(eois_ms):
        s_ms = float(s_ms)
        e_ms = float(e_ms)
        duration = e_ms - s_ms
        
        # Extract segment
        s_idx = int(max(0, np.floor(s_ms / 1000.0 * fs)))
        e_idx = int(min(len(signal), np.ceil(e_ms / 1000.0 * fs)))
        
        if e_idx <= s_idx:
            continue
        
        seg = signal[s_idx:e_idx].astype(np.float32)
        seg_path = output_dir / f"{args.prefix}_{idx:05d}.npy"
        np.save(seg_path, seg)
        
        # Determine band label (simple heuristic: check duration)
        band_label = 'ripple_fast_ripple'
        r_min = durations.get('ripple_min_ms', 15)
        r_max = durations.get('ripple_max_ms', 120)
        fr_min = durations.get('fast_min_ms', 10)
        fr_max = durations.get('fast_max_ms', 80)
        
        if r_min <= duration <= r_max:
            band_label = 'ripple'
        elif fr_min <= duration <= fr_max:
            band_label = 'fast_ripple'
        
        # Determine behavioral state if speed signal available
        state = 'unknown'
        mean_speed = None
        if speed_signal is not None:
            speed_trace, fs_speed = speed_signal
            s_idx_speed = int(max(0, np.floor(s_ms / 1000.0 * fs_speed)))
            e_idx_speed = int(min(len(speed_trace), np.ceil(e_ms / 1000.0 * fs_speed)))
            if e_idx_speed > s_idx_speed:
                seg_speed = speed_trace[s_idx_speed:e_idx_speed]
                if seg_speed.size > 0:
                    mean_speed = float(np.nanmean(seg_speed))
                    state = 'rest' if (speed_min <= mean_speed <= speed_max) else 'active'
        
        label = int(labels[idx]) if labels and labels[idx] is not None else None
        
        rows.append({
            'segment_path': str(seg_path),
            'label': label,
            'band_label': band_label,
            'duration_ms': duration,
            'state': state,
            'mean_speed_cm_s': mean_speed,
        })
    
    # Write manifest
    manifest_path = output_dir / 'manifest.csv'
    manifest_df = pd.DataFrame(rows)
    _safe_write_csv(manifest_df, manifest_path)
    
    # Return manifest dataframe and number of rows
    return manifest_df, len(rows), manifest_path


def _prepare_split_session(eoi_path, egf_path, output_dir, args, region_preset):
    """Stage the entire split before publishing it; never overwrite existing data."""
    import tempfile
    output_dir = Path(output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise FileExistsError(f'Split output directory must be empty: {output_dir}')
    with tempfile.TemporaryDirectory(prefix='.prepare-dl-', dir=output_dir.parent) as temp:
        stage = Path(temp) / 'data'
        manifest, count, _ = _process_single_session(eoi_path, egf_path, stage, args, region_preset)
        train, val = _split_train_val(manifest, args.val_fraction, args.random_seed, args.verbose)
        # Manifests must reference their final location, not the temporary staging path.
        for frame in (manifest, train, val):
            frame['segment_path'] = frame['segment_path'].map(
                lambda p: str(output_dir / Path(p).relative_to(stage)))
        manifest.to_csv(stage / 'manifest.csv', index=False)
        train.to_csv(stage / 'manifest_train.csv', index=False)
        val.to_csv(stage / 'manifest_val.csv', index=False)
        was_empty = output_dir.exists()
        if was_empty:
            output_dir.rmdir()
        try:
            stage.rename(output_dir)
        except Exception:
            if was_empty:
                output_dir.mkdir(exist_ok=True)
            raise
    return manifest, count, output_dir / 'manifest.csv', train, val


def run_prepare_dl(args: argparse.Namespace):
    """Prepare EOIs for DL training with region presets and behavior gating.
    
    Supports two modes:
    1. Single session: --eoi-file, --egf-file, --output
    2. Batch mode: --batch-dir (auto-discovers EOI/EGF files in subdirectories)
    """
    from pathlib import Path
    
    # Validate before either branch can create output.
    if args.split_train_val:
        if not getattr(args, 'allow_event_split', False):
            raise ValueError('--split-train-val now requires --allow-event-split; prefer subject-wise splitting')
        if not 0 < args.val_fraction < 1:
            raise ValueError('--val-fraction must be strictly between 0 and 1')
        print('Warning: event-wise splitting can put the same subject/session in train and validation, '
              'causing leakage and inflated performance; prefer subject-wise splitting.')
    if args.batch_dir:
        # Batch mode
        batch_path = Path(args.batch_dir).expanduser()
        if not batch_path.is_dir():
            raise ValueError(f"--batch-dir must be a directory: {batch_path}")
        
        # Scan for subdirectories containing .egf files
        subdirs = [d for d in batch_path.iterdir() if d.is_dir()]
        if not subdirs:
            raise ValueError(f"No subdirectories found in {batch_path}")
        
        if args.verbose:
            print(f"Batch mode: Found {len(subdirs)} subdirectories")
        
        # Process each subdirectory
        total_events = 0
        processed_dirs = 0
        failed_dirs = 0
        report = BatchReport('prepare-dl', unit='session')
        
        for session_dir in sorted(subdirs):
            session_name = session_dir.name
            
            # Find EOI and EGF files
            eoi_file = _find_eoi_file(session_dir)
            egf_file = _find_egf_file(session_dir)
            
            if not eoi_file or not egf_file:
                print(f"  Skipping {session_name}: missing EOI or EGF file")
                failed_dirs += 1
                report.skip(session_dir, 'missing EOI or EGF file')
                continue
            
            # Create output subdirectory for this session
            session_output = session_dir / 'prepared_dl'
            
            try:
                if args.verbose:
                    print(f"  Processing: {session_name}")
                
                # Get region preset
                region_presets = _get_region_presets()
                region_preset = region_presets.get(args.region, {})
                
                if args.split_train_val:
                    manifest_df, num_rows, manifest_path, train_df, val_df = _prepare_split_session(
                        eoi_file, egf_file, session_output, args, region_preset)
                    total_events += len(train_df) + len(val_df)
                else:
                    manifest_df, num_rows, manifest_path = _process_single_session(
                        eoi_file, egf_file, session_output, args, region_preset)
                    total_events += num_rows
                
                print(f"    ✓ {session_name}: {num_rows} events → {manifest_path}")
                processed_dirs += 1
                report.ok(session_dir)
                
            except Exception as e:
                print(f"    ✗ {session_name}: {e}")
                failed_dirs += 1
                report.fail(session_dir, f"{type(e).__name__}: {e}")
                if args.verbose:
                    import traceback
                    traceback.print_exc()
        
        print(f"\n{'='*60}")
        print("BATCH PREPARED DL TRAINING DATA")
        print(f"{'='*60}")
        print(f"Processed:       {processed_dirs} sessions")
        print(f"Failed:          {failed_dirs} sessions")
        print(f"Total events:    {total_events}")
        print(f"Output base:     {batch_path}")
        print(f"Region:          {args.region}")
        print(f"{'='*60}\n")
        
        code = report.finish(batch_path)
        if code == EXIT_NOTHING_PROCESSED:
            raise BatchExit("No sessions were successfully processed", code)
        return code
        
    else:
        # Single session mode
        if not args.eoi_file or not args.egf_file or not args.output:
            raise ValueError("Single-session mode requires: --eoi-file, --egf-file, --output")
        
        # Get region preset
        region_presets = _get_region_presets()
        region_preset = region_presets.get(args.region, {})
        
        # Process single session
        eoi_path = Path(args.eoi_file).expanduser()
        egf_path = Path(args.egf_file).expanduser()
        output_dir = Path(args.output).expanduser()
        
        if args.split_train_val:
            manifest_df, num_rows, manifest_path, train_df, val_df = _prepare_split_session(
                eoi_path, egf_path, output_dir, args, region_preset)
            train_manifest_path = output_dir / 'manifest_train.csv'
            val_manifest_path = output_dir / 'manifest_val.csv'
        else:
            manifest_df, num_rows, manifest_path = _process_single_session(
                eoi_path, egf_path, output_dir, args, region_preset)
        
        print(f"\n{'='*60}")
        print("PREPARED DL TRAINING DATA")
        print(f"{'='*60}")
        print(f"Region:          {args.region}")
        print(f"EOIs processed:  {num_rows}")
        print(f"Output dir:      {output_dir}")
        print(f"Manifest:        {manifest_path}")
        if args.split_train_val:
            print(f"Train manifest:  {train_manifest_path} ({len(train_df)} events)")
            print(f"Val manifest:    {val_manifest_path} ({len(val_df)} events)")
        print(f"{'='*60}\n")


def _get_region_presets():
    """Get region presets (shared with the GUI: core.detection_defaults)."""
    return region_presets()


def _process_standout_file(data_path: Path, set_path: Optional[Path], args: argparse.Namespace):
    from .core.Standout import standout_detect_events
    x, fs = _load_and_scale_data(data_path, set_path, args)
    ev, t, info = standout_detect_events(x, fs, args.preset, args.standout, not args.no_shape_check, not args.no_noise_check)
    print('  {}: {} bursts stand out, {} of them broadband{}'.format(
        data_path.name, info['n_standing_out'], info['n_broadband'],
        '' if args.no_noise_check else '; {:.1f} per min, {:.1f} per min in noise'.format(
            info['standing_out_per_min'], info['noise_per_min'])))
    if info['mains_hum_hz']:
        print('  Warning: {} Hz mains hum reaches into this band. It hides events (they do not stand out from it); remove it '
              'first.'.format(info['mains_hum_hz']), file=sys.stderr)
    if len(ev) and info['n_broadband'] > .5 * len(ev):
        print('  Warning: most bursts are broadband, as muscle, spikes or movement would be. Look at them before using the '
              'rest.', file=sys.stderr)
    k = np.ones(len(ev), bool) if args.keep_broadband else ~t['broadband']
    extra = {'Duration(ms):': ev[k, 1] - ev[k, 0], 'Stand-out:': t['stand_out'][k], 'Peak Z:': t['peak_z'][k],
             'Broadness:': t['broadness'][k], 'Broadband:': t['broadband'][k]}
    return _save_results(ev[k], dict(info, kept_broadband=args.keep_broadband), data_path, set_path, args, method_tag='SO',
                         merge=False, extra_columns=extra)


def _event_band_hz(args):
    from .dl_training.event_signal import BANDS
    lo, hi = BANDS[args.band]['detector_hz']
    lo, hi = args.min_freq or lo, args.max_freq or hi
    if not 0 < lo < hi:
        raise UsageError('{}: --min-freq must be below --max-freq'.format(args.command))
    return lo, hi


def _load_listed(recording, set_file, args):
    path = Path(recording)
    if not path.is_file():
        raise FileNotFoundError('Recording not found: {}'.format(path))
    set_path = Path(set_file) if isinstance(set_file, str) and set_file.strip() else path.with_suffix('.set')
    if not set_path.exists() and not args.skip_bits2uv:
        raise FileNotFoundError('Set file not found: {} (pass --skip-bits2uv to continue without scaling)'.format(set_path))
    args.max_freq = _event_band_hz(args)[1]
    return _load_and_scale_data(path, set_path, args)


def _new_folder_files(output, names):
    out = Path(output).expanduser()
    for n in names:
        if (out / n).exists():
            raise FileExistsError('Output already exists: {}'.format(out / n))
    out.mkdir(parents=True, exist_ok=True)
    return [out / n for n in names]


def run_scoring_page(args: argparse.Namespace):
    from .dl_training.event_training import _table
    from .dl_training.scoring_page import candidates, noise_like, write_page, SIZE_RANGES
    band_hz = _event_band_hz(args)
    if args.events < 1 or args.repeats < 0 or args.noise < 0:
        raise UsageError('scoring-page: --events must be 1 or more, --repeats and --noise 0 or more')
    df = _table(args.list, ['recording', 'animal'], 'Recording list')
    page_path, key_path = _new_folder_files(args.output, ['scoring_page.html', 'scoring_key.csv'])
    rng, pool, fake = np.random.default_rng(args.seed), [], []
    per_range = max(2, int(np.ceil(2.0 * args.events / len(df) / (len(SIZE_RANGES) - 1))))
    for _, r in df.iterrows():
        x, fs = _load_listed(r['recording'], r.get('set_file'), args)
        if band_hz[1] >= fs / 2:
            raise InputError('{}: {:g} Hz is too low a sampling rate for this band'.format(r['recording'], fs))
        new = candidates(x, fs, band_hz, args.band, per_range, rng)
        print('  {}: {} candidates'.format(Path(r['recording']).name, len(new)))
        pool += [dict(c, recording=str(Path(r['recording']).resolve()), animal=r['animal']) for c in new]
        if args.noise:
            per = max(1, int(np.ceil(2.0 * args.noise / len(df))))
            fake += [dict(c, recording=str(Path(r['recording']).resolve()), animal=r['animal'], noise=1)
                     for c in candidates(noise_like(x, fs, band_hz, rng), fs, band_hz, args.band, per, rng)]
    fake = [fake[i] for i in rng.permutation(len(fake))[:args.noise]]
    key = write_page(pool, args.events, args.repeats, args.band, band_hz, page_path, key_path, args.seed, fake)
    print('  {} traces to score ({} shown twice, {} from noise) -> {}'.format(
        len(key), int((key['repeat_of'] != '').sum()), int(key['noise'].sum()), page_path))
    print('  Keep {} closed until the scoring is done: it shows which animal each event is from.'.format(key_path))
    return EXIT_OK


def run_label_events(args: argparse.Namespace):
    from .core.EventLabels import KINDS, LABELS, label_events
    from .dl_training.event_training import _table, read_events
    if bool(args.list) == bool(args.file) or bool(args.file) != bool(args.events):
        raise UsageError('label-events: give either --file with --events, or --list')
    band_hz = _event_band_hz(args)
    if args.list:
        df = _table(args.list, ['recording', 'events'], 'Recording list')
        df['events'] = [str(p if Path(p).is_absolute() else Path(args.list).parent / p) for p in df['events'].astype(str)]
    else:
        df = pd.DataFrame({'recording': [args.file], 'events': [args.events]})
    table_path, summary_path, settings_path = _new_folder_files(
        args.output, ['labelled_events.csv', 'label_summary.csv', 'label_settings.json'])
    tables, rows, used, failed = [], [], [], 0
    for _, r in df.iterrows():
        name = Path(r['recording']).name
        try:
            events = read_events(r['events'])
            if not len(events):
                raise InputError('no events in {}'.format(r['events']))
            x, fs = _load_listed(r['recording'], r.get('set_file'), args)
            t, info = label_events(x, fs, events * 1000, band_hz, seed=args.seed)
        except (ValueError, OSError) as exc:
            failed += 1
            print('  {}: not labelled ({})'.format(name, exc), file=sys.stderr)
            continue
        who = {'recording': str(r['recording']), **({'animal': r['animal']} if 'animal' in r else {})}
        tables.append(pd.DataFrame({**who, 'start_ms': events[:, 0] * 1000, 'stop_ms': events[:, 1] * 1000, **t}))
        right = np.mean([info['known_events'][k][LABELS[v]] for k, v in KINDS.items()])
        rows.append({**who, 'events': info['n_events'], **{k.replace(' ', '_'): v for k, v in info['labels'].items()},
                     'not_judged': info['n_not_judged'], 'known_events_right': round(float(right), 3)})
        used.append({**who, **info})
        print('  {}: {} events; {}; known events labelled right: {:.0%}'.format(
            name, info['n_events'], ', '.join('{} {}'.format(v, k) for k, v in info['labels'].items()), right))
        if right < .7:
            print('  Warning: events of this size are hard to tell apart in this recording; do not rely on single labels.',
                  file=sys.stderr)
    if not tables:
        raise InputError('no recording could be labelled')
    pd.concat(tables).to_csv(table_path, index=False)
    pd.DataFrame(rows).to_csv(summary_path, index=False)
    settings_path.write_text(json.dumps({'stlar_version': version, 'recordings': used}, indent=1), encoding='utf-8')
    print('  Labels -> {}'.format(table_path))
    return EXIT_PARTIAL if failed else EXIT_OK


def run_train_events(args: argparse.Namespace):
    from .dl_training import event_training as et
    if bool(args.list) == bool(args.scored):
        raise UsageError('train-events: give either --list (completely scored recordings) or --scored with --answers')
    if args.answers and not args.scored:
        raise UsageError('train-events: --answers goes with --scored')
    if args.folds < 2 or (args.steps is not None and args.steps < 1):
        raise UsageError('train-events: --folds must be 2 or more and --steps 1 or more')
    band_hz = _event_band_hz(args)
    try:
        from .dl_training.event_net import load_model, save_model
    except ImportError as exc:
        raise _missing_dl_dependency('train-events', exc) from None
    model_path, table_path, animal_path, text_path = _new_folder_files(
        args.output, ['event_network.pt', 'comparison.csv', 'comparison_by_animal.csv', 'comparison.txt'])
    start = load_model(args.pretrained)[0].state_dict() if args.pretrained else None
    note, records = None, []
    if args.list:
        df = et._table(args.list, ['recording', 'animal', 'events'], 'Recording list')
        for _, r in df.iterrows():
            events = Path(str(r['events']))
            events = events if events.is_absolute() else Path(args.list).parent / events
            x, fs = _load_listed(r['recording'], r.get('set_file'), args)
            records.append(et.complete_record(r['animal'], Path(r['recording']).name, x, fs, et.read_events(events), args.band,
                                              band_hz, r.get('start_s'), r.get('stop_s')))
    else:
        df, note = et.read_candidates(args.scored, args.answers)
        for rec, rows in df.groupby('recording', sort=False):
            if rows['animal'].nunique() > 1:
                raise InputError('{} is listed for more than one animal'.format(rec))
            x, fs = _load_listed(rec, None, args)
            records.append(et.candidate_record(rows['animal'].iloc[0], Path(rec).name, x, fs, rows, args.band, band_hz))
    print('  {} recording(s), {} animal(s)'.format(len(records), len({r['animal'] for r in records})))
    net, threshold, res = et.train_and_compare(records, args.band, band_hz, steps=args.steps, folds=args.folds, seed=args.seed,
                                               start=start, compare=not args.no_comparison)
    text = et.report_text(res, args.band, threshold, note)
    save_model(model_path, net, args.band, threshold,
               {'stlar_version': version, 'n_real': int(res['n_real']), 'n_not_real': res['n_not_real'], 'steps': int(res['steps']),
                'animals': [str(a) for a in res['animals']], 'pretrained': str(args.pretrained or ''), 'seed': int(args.seed),
                'tested_on_unseen_animals': bool(res['checked']), 'verdict': res['verdict']})
    text_path.write_text(text, encoding='utf-8')
    if res['table'] is not None:
        res['table'].to_csv(table_path, index=False)
        res['per_animal'].to_csv(animal_path, index=False)
    print('\n' + text + '\n  Saved model -> {}'.format(model_path))
    return EXIT_OK


def _process_event_file(data_path: Path, set_path: Optional[Path], args: argparse.Namespace):
    from .dl_training.event_net import detect_events
    if args.verbose:
        print('\nProcessing (event network): {}'.format(data_path))
    x, fs = _load_and_scale_data(data_path, set_path, args)
    events, top, used = detect_events(x, fs, args.model, args.threshold)
    return _save_results(events, dict(used, model=str(Path(args.model).resolve())), data_path, set_path, args, method_tag='NET',
                         merge=False, extra_columns={'Duration(ms):': events[:, 1] - events[:, 0], 'Max Prob:': top})


def _trained_network(name):
    """Path of a network that comes with STLAR (its name, e.g. ca1-ripple); a path is returned as it is."""
    own = Path(__file__).resolve().parent / 'pretrained' / '{}.pt'.format(name)
    return str(own) if own.parent == Path(__file__).resolve().parent / 'pretrained' and own.is_file() else name


def run_events_batch(args: argparse.Namespace):
    if args.threshold is not None and not 0 < args.threshold < 1:
        raise UsageError('events-batch: --threshold must be between 0 and 1')
    try:
        from .dl_training.event_net import load_model
    except ImportError as exc:
        raise _missing_dl_dependency('events-batch', exc) from None
    args.model = _trained_network(args.model)
    _, m = load_model(args.model)
    if m['info'].get('credit'):
        print('  {}'.format(m['info']['credit']))
    if not m['info'].get('tested_on_unseen_animals'):
        print('  Warning: this network was never tested on an animal it had not seen.', file=sys.stderr)
    elif not m['info'].get('verdict', '').startswith('BETTER'):
        print('  Note, from its training: {}'.format(m['info']['verdict']), file=sys.stderr)
    return _run_batch_job(args, _process_event_file)


def _missing_dl_dependency(command, exc):
    """MissingDependencyError (exit 5, one-line message via cli_exit_status) for an ImportError of the DL stack."""
    missing = getattr(exc, 'name', None) or str(exc)
    if str(missing).split('.')[0] == 'torch':
        return MissingDependencyError(f"{command} requires PyTorch, which is not installed; install it with: "
                                      f"pip install -r requirements-dl.txt (or pip install torch)")
    return MissingDependencyError(f"{command}: required module '{missing}' is not installed ({exc})")


def run_train_dl(args: argparse.Namespace):
    """Train a 1D CNN model on prepared DL training data.
    
    Supports two modes:
    1. Single-session: --train, --val
    2. Batch mode: --batch-dir (auto-discovers manifest_train.csv and manifest_val.csv in subdirectories)
    """
    from pathlib import Path

    # --use-cwt without --model-type -> 6 (HFO_2D_CNN); --use-cwt with a 1-D type (or 6 without --use-cwt) is an
    # error. Checked before importing torch, so a wrong combination is reported even without the DL extras.
    args.model_type = resolve_model_type(args.model_type, args.use_cwt, 'train-dl')

    try:
        from .dl_training.train import main as train_main
    except ImportError as e:
        raise _missing_dl_dependency('train-dl', e) from None
    
    if args.batch_dir:
        # Batch mode: find all subdirectories with manifest_train.csv and manifest_val.csv
        batch_path = Path(args.batch_dir).expanduser()
        if not batch_path.is_dir():
            raise ValueError(f"--batch-dir must be a directory: {batch_path}")
        
        # Scan for subdirectories
        subdirs = [d for d in batch_path.iterdir() if d.is_dir()]
        if not subdirs:
            raise ValueError(f"No subdirectories found in {batch_path}")
        
        if args.verbose:
            print(f"Batch mode: Found {len(subdirs)} subdirectories")
        
        # Process each subdirectory
        successful = 0
        failed = 0
        report = BatchReport('train-dl', unit='session')
        
        for session_dir in sorted(subdirs):
            session_name = session_dir.name
            
            # Look for manifest_train.csv and manifest_val.csv
            train_manifest = session_dir / 'manifest_train.csv'
            val_manifest = session_dir / 'manifest_val.csv'
            
            # Also check in prepared_dl subdirectory
            if not train_manifest.exists():
                train_manifest = session_dir / 'prepared_dl' / 'manifest_train.csv'
                val_manifest = session_dir / 'prepared_dl' / 'manifest_val.csv'
            
            if not train_manifest.exists() or not val_manifest.exists():
                print(f"  Skipping {session_name}: missing manifest_train.csv or manifest_val.csv")
                failed += 1
                report.skip(session_dir, 'missing manifest_train.csv or manifest_val.csv')
                continue
            
            # Create session-specific output directory
            session_output = session_dir / 'models' if (session_dir / 'prepared_dl').exists() else session_dir / 'models'
            session_output.mkdir(parents=True, exist_ok=True)
            
            try:
                if args.verbose:
                    print(f"  Training: {session_name}")
                
                # Train model for this session
                import sys
                old_argv = sys.argv
                try:
                    train_argv = [
                        'train-dl',
                        '--train', str(train_manifest),
                        '--val', str(val_manifest),
                        '--epochs', str(args.epochs),
                        '--batch-size', str(args.batch_size),
                        '--lr', str(args.lr),
                        '--weight-decay', str(args.weight_decay),
                        '--out-dir', str(session_output),
                        '--num-workers', str(args.num_workers),
                        '--model-type', str(args.model_type),
                    ]
                    if args.use_cwt:
                        train_argv.append('--use-cwt')
                        train_argv.extend(['--fs', str(args.fs)])
                        if getattr(args, 'debug_cwt', None):
                            train_argv.extend(['--debug-cwt', str(Path(args.debug_cwt) / session_name)])
                    if args.no_plot:
                        train_argv.append('--no-plot')
                    if args.gui:
                        train_argv.append('--gui')
                    sys.argv = train_argv
                    
                    from .dl_training.train import parse_args, main
                    train_parsed_args = parse_args()
                    main()
                    
                    print(f"    ✓ {session_name}: Models saved to {session_output}")
                    successful += 1
                    report.ok(session_dir)
                    
                finally:
                    sys.argv = old_argv
                    
            except Exception as e:
                print(f"    ✗ {session_name}: {e}")
                failed += 1
                report.fail(session_dir, f"{type(e).__name__}: {e}")
                if args.verbose:
                    import traceback
                    traceback.print_exc()
        
        print(f"\n{'='*60}")
        print("BATCH TRAINING COMPLETE")
        print(f"{'='*60}")
        print(f"Successful:      {successful} sessions")
        print(f"Failed:          {failed} sessions")
        print(f"Output base:     {batch_path}")
        print(f"{'='*60}\n")
        
        code = report.finish(batch_path)
        if code == EXIT_NOTHING_PROCESSED:
            raise BatchExit("No sessions were successfully trained", code)
        return code
        
    else:
        # Single-session mode
        if not args.train or not args.val:
            raise ValueError("Single-session mode requires: --train, --val")
        
        import sys
        old_argv = sys.argv
        try:
            train_argv = [
                'train-dl',
                '--train', args.train,
                '--val', args.val,
                '--epochs', str(args.epochs),
                '--batch-size', str(args.batch_size),
                '--lr', str(args.lr),
                '--weight-decay', str(args.weight_decay),
                '--out-dir', args.out_dir,
                '--num-workers', str(args.num_workers),
                '--model-type', str(args.model_type),
            ]
            if args.use_cwt:
                train_argv.append('--use-cwt')
                train_argv.extend(['--fs', str(args.fs)])
                if getattr(args, 'debug_cwt', None):
                    train_argv.extend(['--debug-cwt', str(args.debug_cwt)])
            if args.no_plot:
                train_argv.append('--no-plot')
            if args.gui:
                train_argv.append('--gui')
            sys.argv = train_argv
            
            from .dl_training.train import parse_args, main
            train_parsed_args = parse_args()
            main()
            
        finally:
            sys.argv = old_argv


def run_export_dl(args: argparse.Namespace):
    """Export trained DL model(s) to TorchScript and, with --onnx, also ONNX.

    Supports two modes:
    1. Single-session: --ckpt and --ts (TorchScript, the main format); --onnx optional
    2. Batch mode: --batch-dir (auto-discovers best.pt in subdirectories); ONNX only if --onnx gives a file name

    A requested ONNX file that cannot be produced is an error (exit 1; 5 if onnx/onnxscript are missing), never a
    warning with exit 0 as before 2026-12. --onnx used to be required, so TorchScript-only export was impossible.
    """
    from pathlib import Path

    try:
        from .dl_training.export import export_model, missing_onnx_export_modules
    except ImportError as e:
        raise _missing_dl_dependency('export-dl', e) from None

    if args.onnx:
        missing = missing_onnx_export_modules()
        if missing:
            raise MissingDependencyError(
                f"export-dl --onnx needs the package(s) {' and '.join(missing)}, which are not installed; install "
                f"them with: pip install -r requirements-onnx.txt (or pip install {' '.join(missing)}). "
                f"Omit --onnx to export TorchScript only")

    if args.batch_dir:
        # Batch mode: find all best.pt checkpoints in subdirectories
        batch_path = Path(args.batch_dir).expanduser()
        if not batch_path.is_dir():
            raise InputError(f"--batch-dir must be a directory: {batch_path}")
        
        # Scan for subdirectories
        subdirs = [d for d in batch_path.iterdir() if d.is_dir()]
        if not subdirs:
            raise InputError(f"No subdirectories found in {batch_path}")
        
        if args.verbose:
            print(f"Batch mode: Found {len(subdirs)} subdirectories")
        
        # Process each subdirectory
        successful = 0
        failed = 0
        report = BatchReport('export-dl', unit='session')
        
        for session_dir in sorted(subdirs):
            session_name = session_dir.name
            
            # Look for best.pt checkpoint in models subdirectory
            ckpt_path = session_dir / 'models' / 'best.pt'
            if not ckpt_path.exists():
                # Try directly in session directory
                ckpt_path = session_dir / 'best.pt'
            
            if not ckpt_path.exists():
                print(f"  Skipping {session_name}: missing best.pt checkpoint")
                failed += 1
                report.skip(session_dir, 'missing best.pt checkpoint')
                continue
            
            try:
                if args.verbose:
                    print(f"  Exporting: {session_name}")
                
                # Output paths next to the checkpoint; ONNX only when requested
                ckpt_dir = ckpt_path.parent
                ts_path = ckpt_dir / (args.ts if args.ts else f"{session_name}_model.pt")
                onnx_path = ckpt_dir / args.onnx if args.onnx else None
                export_model(ckpt_path, ts_path, onnx_path, args.example_len, args.model_type, args.use_cwt)
                print(f"    ✓ {session_name}: Exported to {ts_path}" + (f" and {onnx_path}" if onnx_path else ""))
                successful += 1
                report.ok(session_dir)

            except Exception as e:
                print(f"    ✗ {session_name}: {e}")
                failed += 1
                report.fail(session_dir, f"{type(e).__name__}: {e}")
                if args.verbose:
                    import traceback
                    traceback.print_exc()
        
        print(f"\n{'='*60}")
        print("BATCH EXPORT COMPLETE")
        print(f"{'='*60}")
        print(f"Successful:      {successful} sessions")
        print(f"Failed:          {failed} sessions")
        print(f"Output base:     {batch_path}")
        print(f"{'='*60}\n")
        
        code = report.finish(batch_path)
        if code == EXIT_NOTHING_PROCESSED:
            raise BatchExit("No sessions were successfully exported", code)
        return code
        
    else:
        # Single-session mode: TorchScript always, ONNX only if --onnx
        if not args.ckpt or not args.ts:
            raise UsageError("export-dl: single-session mode requires --ckpt and --ts (--onnx is optional)")
        export_model(args.ckpt, args.ts, args.onnx, args.example_len, args.model_type, args.use_cwt)
        return EXIT_OK


def _load_scores_from_txt(scores_path: Path):
    """Load HFO scores from a TSV file (as generated by detection CLI).
    
    Returns:
        tuple: (starts_ms, stops_ms, metadata_dict)
    """
    if not scores_path.exists():
        raise FileNotFoundError(f"Scores file not found: {scores_path}")
    
    try:
        df = pd.read_csv(scores_path, sep='\t', dtype=str)
    except Exception as e:
        raise ValueError(f"Failed to parse scores file {scores_path}: {e}")
    
    # Find relevant columns (case-insensitive)
    start_col = None
    stop_col = None
    for col in df.columns:
        col_lower = col.lower()
        if 'start' in col_lower:
            start_col = col
        elif 'stop' in col_lower or 'end' in col_lower:
            stop_col = col
    
    if not start_col or not stop_col:
        raise ValueError(f"Could not find Start/Stop columns in {scores_path}")
    
    try:
        starts = df[start_col].astype(float).values
        stops = df[stop_col].astype(float).values
    except Exception as e:
        raise ValueError(f"Could not convert Start/Stop to numeric: {e}")
    
    return starts, stops, df


def _build_default_region_presets():
    """Default region presets (shared with the GUI: core.detection_defaults)."""
    return region_presets()


def _load_region_presets(preset_file: Path | None = None):
    """Load region presets from optional JSON, falling back to defaults."""
    presets = _build_default_region_presets()
    if preset_file:
        with open(preset_file, 'r') as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError(f"preset file {preset_file} must contain an object")
        presets.update(data)
    return presets


def _normalize_band(value):
    return '_'.join(value.strip().lower().replace('-', ' ').replace('_', ' ').split())


def _parse_band_filters(value):
    if value is None:
        return None
    bands = [_normalize_band(part) for part in value.split(',')]
    if not all(bands):
        raise ValueError('--band must contain non-empty comma-separated labels')
    return bands


def _apply_preset_and_gating(df, starts_ms, stops_ms, preset: dict, band_filters=None, behavior_gating=False, speed_min=None, speed_max=None):
    """Apply duration, band, and behavior gating masks based on preset and options."""
    mask = np.ones(len(df), dtype=bool)
    durations_ms = stops_ms - starts_ms

    # Duration gating per band if labels exist
    label_col = next((col for name in ('band', 'label', 'score')
                      for col in df.columns if col.strip().lower().rstrip(':').strip() == name), None)

    dur_cfg = preset.get('durations', {}) if preset else {}
    ripple_min = float(dur_cfg.get('ripple_min_ms', 0))
    ripple_max = float(dur_cfg.get('ripple_max_ms', 1e9))
    fast_min = float(dur_cfg.get('fast_min_ms', ripple_min))
    fast_max = float(dur_cfg.get('fast_max_ms', ripple_max))

    if label_col:
        labels_lower = df[label_col].astype(str).str.lower()
        ripple_mask = labels_lower.str.contains('ripple') & ~labels_lower.str.contains('fast')
        fast_mask = labels_lower.str.contains('fast')
        other_mask = ~(ripple_mask | fast_mask)
        mask &= ~ripple_mask | ((durations_ms >= ripple_min) & (durations_ms <= ripple_max))
        mask &= ~fast_mask | ((durations_ms >= fast_min) & (durations_ms <= fast_max))
        mask &= ~other_mask | ((durations_ms >= ripple_min) & (durations_ms <= ripple_max))
    else:
        # No per-event band label (e.g. Hilbert _HIL.txt files): the whole file is one band. Use the
        # band named in band_filters; previously every unlabelled file got the RIPPLE window, so
        # fast ripples < ripple_min_ms were dropped even with --band fast_ripple.
        wanted = [_normalize_band(b) for b in (band_filters or [])]
        if wanted and (len(set(wanted)) != 1 or wanted[0] not in {'ripple', 'fast_ripple'}):
            raise ValueError('unlabelled scores require a single ripple or fast_ripple band')
        is_fast = bool(wanted) and wanted[0] == 'fast_ripple'
        if dur_cfg and not wanted:
            print("Warning: scores have no band label and no --band was given; applying RIPPLE duration "
                  "limits (pass --band fast_ripple for fast-ripple files)")
        lo, hi = (fast_min, fast_max) if is_fast else (ripple_min, ripple_max)
        mask &= (durations_ms >= lo) & (durations_ms <= hi)

    # Optional band whitelist (string match on label/score column)
    if band_filters:
        if not label_col:
            if not dur_cfg:
                raise ValueError("band filtering requires a label column or preset duration limits")
            # For unlabelled single-band scores, --band chooses the preset duration window.
        else:
            labels = df[label_col].fillna('').astype(str).map(_normalize_band)
            mask &= labels.isin({_normalize_band(b) for b in band_filters})

    # Behavior gating using speed column if available
    if behavior_gating:
        speed_col = None
        for col in df.columns:
            if 'speed' in col.lower():
                speed_col = col
                break
        if speed_col is None:
            raise ValueError("behavior gating requested but no speed data available")
        else:
            spd = pd.to_numeric(df[speed_col], errors='coerce')
            g_min = speed_min if speed_min is not None else preset.get('speed_threshold_min_cm_s', 0.0)
            g_max = speed_max if speed_max is not None else preset.get('speed_threshold_max_cm_s', 5.0)
            n_unknown = int(spd.isna().sum())
            if n_unknown:
                print(f"Behaviour gating: {n_unknown} event(s) with unknown speed (tracking gap / no .pos "
                      f"sample) are excluded")
            mask &= (spd >= g_min) & (spd <= g_max)

    return mask


def _resolve_pos_file(args, session_name, n_sessions):
    """The .pos file for ONE session. --pos-file may be a directory (<dir>/<session>.pos) or a file;
    a single file is only used for the session whose name it matches when several sessions are
    processed (applying one session's .pos to every file gave every session the same speeds).
    Falls back to <--data>/<session>.pos."""
    pf = getattr(args, 'pos_file', None)
    if pf:
        pf = Path(pf).expanduser()
        if pf.is_dir():
            cand = pf / f"{session_name}.pos"
            return cand if cand.exists() else None
        if n_sessions > 1 and pf.stem != session_name:
            print(f"  Warning: --pos-file {pf.name} does not match session {session_name}; no speed for it "
                  f"(pass a directory to --pos-file to process several sessions)")
            return None
        return pf
    data = getattr(args, 'data', None)
    if data:
        cand = Path(data).expanduser() / f"{session_name}.pos"
        return cand if cand.exists() else None
    return None


def _gated_minutes(pos_file, ppm, speed_min, speed_max):
    """Minutes of the recording spent with speed in [speed_min, speed_max] (cm/s), or None."""
    try:
        from .core.animal_tracking import uniform_speed
        trace, fs = uniform_speed(str(pos_file), ppm)
        ok = np.isfinite(trace) & (trace >= speed_min) & (trace <= speed_max)
        return float(ok.sum()) / fs / 60.0
    except Exception as exc:
        print(f"  Warning: could not compute time in speed range from {Path(pos_file).name}: {exc}")
        return None


def _compute_hfo_metrics(starts_ms, stops_ms, recording_duration_sec, verbose=False):
    """Compute HFO metrics from start/stop times.
    
    Returns:
        dict: metrics dictionary
    """
    durations_ms = stops_ms - starts_ms
    count = len(starts_ms)
    recording_minutes = (recording_duration_sec / 60.0
                         if recording_duration_sec and np.isfinite(recording_duration_sec) and recording_duration_sec > 0
                         else float('nan'))
    
    metrics = {
        'total_events': count,
        'recording_duration_minutes': recording_minutes,
        'event_rate_per_min': (count / recording_minutes) if recording_minutes > 0 else float('nan'),
        'mean_duration_ms': float(np.mean(durations_ms)) if len(durations_ms) > 0 else 0,
        'median_duration_ms': float(np.median(durations_ms)) if len(durations_ms) > 0 else 0,
        'min_duration_ms': float(np.min(durations_ms)) if len(durations_ms) > 0 else 0,
        'max_duration_ms': float(np.max(durations_ms)) if len(durations_ms) > 0 else 0,
        'std_duration_ms': float(np.std(durations_ms)) if len(durations_ms) > 0 else 0,
    }
    
    if verbose:
        print(f"  Events: {count}")
        print(f"  Rate: {metrics['event_rate_per_min']:.2f} events/min")
        print(f"  Duration: {metrics['mean_duration_ms']:.2f} ± {metrics['std_duration_ms']:.2f} ms")
    
    return metrics


def _infer_data_duration(data_path: Path, verbose=False):
    """Infer recording duration from data file (EEG/EGF) in seconds."""
    try:
        raw_data, Fs = ReadEEG(str(data_path))
        duration_sec = len(raw_data) / float(Fs) if Fs else 0
        if verbose:
            print(f"  Loaded {data_path.name}: {len(raw_data)} samples @ {Fs} Hz = {duration_sec:.1f} sec")
        return duration_sec
    except Exception as e:
        if verbose:
            print(f"  Warning: Could not load data file {data_path}: {e}")
        return 0


def _settings_source_file(scores_file: Path, df):
    """Recording path saved by the detection CLI in <scores>_settings.json ('source_file'), or None."""
    candidates = [scores_file.with_name(scores_file.stem + '_settings.json')]
    col = next((c for c in df.columns if 'settings file' in str(c).lower()), None)
    if col is not None and len(df):
        val = str(df[col].iloc[0]).strip()
        if val and val.lower() != 'nan':
            candidates.append(Path(val))
    for settings in candidates:
        try:
            if settings.is_file():
                with open(settings, encoding='utf-8') as fh:
                    src = json.load(fh).get('source_file')
                if src:
                    return Path(src)
        except (OSError, ValueError, AttributeError):
            continue
    return None


def _resolve_recording_duration(scores_file: Path, session_name: str, df, args):
    """(duration in s, source label) for metrics-batch; (0, 'missing') if no source gives a duration."""
    names = [f"{session_name}{ext}" for ext in ('.egf', '.eeg')]
    m = re.fullmatch(r'(.+)_((?:egf|eeg)\d+)', session_name)       # numbered channel: <stem>_egf2 -> <stem>.egf2
    if m:
        names.insert(0, f"{m.group(1)}.{m.group(2)}")
    if getattr(args, 'data', None):
        data_dir = Path(args.data).expanduser()
        for name in names:
            if (data_dir / name).is_file():
                dur = _infer_data_duration(data_dir / name, verbose=args.verbose)
                if dur:
                    return dur, 'data'
    src = _settings_source_file(scores_file, df)
    if src is not None and src.is_file():
        dur = _infer_data_duration(src, verbose=args.verbose)
        if dur:
            return dur, 'settings'
    for folder in list(scores_file.resolve().parents)[:3]:               # <data>/HFOScores/<session>/<scores>
        for name in names:
            if (folder / name).is_file():
                dur = _infer_data_duration(folder / name, verbose=args.verbose)
                if dur:
                    return dur, 'nearby'
    if getattr(args, 'duration_min', None):
        return float(args.duration_min) * 60.0, 'duration-min'
    return 0, 'missing'


def run_metrics_batch(args: argparse.Namespace):
    """Batch compute HFO metrics from scores files with optional presets and gating."""
    scores_path = Path(args.scores).expanduser()
    output_dir = Path(args.output).expanduser() if args.output else scores_path.parent / "metrics"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Find scores files
    if scores_path.is_file():
        scores_files = [scores_path]
    elif scores_path.is_dir():
        scores_files = sorted(p for tag in ('HIL', 'CON', 'DL', 'STE', 'MNI')
                              for p in scores_path.rglob(f'*_{tag}.txt')
                              if 'filtered_scores' not in p.relative_to(scores_path).parts)
    else:
        raise FileNotFoundError(f"Scores path does not exist: {scores_path}")
    folder_mode = scores_path.is_dir()
    report = BatchReport('metrics-batch')
    
    if not scores_files:
        report.note = f"No scores files (*_HIL/_CON/_DL/_STE/_MNI/_NET/_SO.txt) found in {scores_path}"
        report.finish(None)
        raise BatchExit(report.note, EXIT_NOTHING_PROCESSED)
    
    # Load presets if needed
    presets = _load_region_presets(Path(args.preset_file)) if args.preset_file else _build_default_region_presets()
    band_filters = _parse_band_filters(args.band)

    print(f"Processing {len(scores_files)} scores files...")
    
    failures = 0
    for scores_file in scores_files:
        try:
            session_name = scores_file.stem.rsplit('_', 1)[0]  # Remove method tag
            if args.verbose:
                print(f"\nProcessing: {scores_file.name}")
            
            # Load scores
            starts, stops, df = _load_scores_from_txt(scores_file)
            
            # Ensure starts/stops are numpy arrays
            starts = np.asarray(starts, dtype=float)
            stops = np.asarray(stops, dtype=float)

            # DL bursts (dl-batch: merged positive stretches > 2 s, one record each) are not single HFO events:
            # leave them out of counts and rates unless --include-dl-bursts.
            burst_mask = _dl_burst_mask(df)
            n_bursts_excluded = 0
            if burst_mask is not None and burst_mask.any() and not getattr(args, 'include_dl_bursts', False):
                n_bursts_excluded = int(burst_mask.sum())
                keep_rows = ~burst_mask
                starts, stops = starts[keep_rows], stops[keep_rows]
                df = df[keep_rows].reset_index(drop=True)
                print(f"  {scores_file.name}: {n_bursts_excluded} DL burst(s) excluded from counts/rates "
                      f"(--include-dl-bursts to count them)")

            # Resolve the region preset BEFORE its first use. This assignment used to
            # live ~20 lines further down, so the behavior_flag line below raised
            # UnboundLocalError on every invocation that did not pass
            # --behavior-gating (a truthy value short-circuits the `or` and hides it).
            # Do not move it back down.
            preset = presets.get(args.preset) if args.preset else None
            if args.preset and not preset:
                raise ValueError(f"preset '{args.preset}' not found; available: {list(presets.keys())}")

            # Compute speed if behavior gating is enabled and we have position data
            behavior_flag = args.behavior_gating or (preset.get('behavior_gating', False) if preset else False)
            pos_file = _resolve_pos_file(args, session_name, len(scores_files)) if behavior_flag else None
            if behavior_flag and pos_file is not None:
                if 'Speed(cm/s):' not in df.columns:  # Only compute if not already in file
                    speed_values = _compute_speed_at_events(
                        np.column_stack((starts, stops)),
                        pos_file,
                        getattr(args, 'ppm', None),
                        fs_eeg=50,  # Position file sampling rate is typically 50 Hz
                        verbose=args.verbose
                    )
                    if speed_values is not None:
                        df['Speed(cm/s):'] = speed_values
                        if args.verbose:
                            print(f"  Added speed column from {pos_file.name}")
                    else:
                        print(f"  Warning: Could not compute speed from {pos_file.name}")

            # Apply preset/gating mask if requested.
            # (preset and behavior_flag are resolved above, before first use.)
            mask = None
            if preset or args.band or behavior_flag:
                mask = _apply_preset_and_gating(
                    df=df,
                    starts_ms=starts,
                    stops_ms=stops,
                    preset=preset or {},
                    band_filters=band_filters,
                    behavior_gating=behavior_flag,
                    speed_min=args.speed_min,
                    speed_max=args.speed_max,
                )
                starts_filtered = starts[mask]
                stops_filtered = stops[mask]
                df_filtered = df[mask]
            else:
                starts_filtered = starts
                stops_filtered = stops
                df_filtered = df

            # Recording duration: --data, else the recording named in the detector's settings JSON, else a
            # recording next to the default HFOScores/<session>/ output, else --duration-min. Before 2026-12 only
            # --data / --duration-min were used and a missing duration gave rate nan without any warning.
            duration_sec, duration_source = _resolve_recording_duration(scores_file, session_name, df, args)
            if not duration_sec:
                print(f"  Warning: recording duration unknown for {scores_file.name} (pass --data <folder with the "
                      f".egf/.eeg> or --duration-min); recording_duration_minutes and event_rate_per_min are "
                      f"recorded as missing")

            # Compute metrics
            metrics = _compute_hfo_metrics(starts_filtered, stops_filtered, duration_sec, verbose=args.verbose)
            metrics['duration_source'] = duration_source
            if burst_mask is not None:
                metrics['dl_bursts_excluded'] = n_bursts_excluded
            if behavior_flag and mask is not None:
                # A behaviour-gated rate must be divided by the time spent in the speed range, not by
                # the whole recording (rest events / total minutes mixes rate with time budget).
                g_min = args.speed_min if args.speed_min is not None else (preset or {}).get('speed_threshold_min_cm_s', 0.0)
                g_max = args.speed_max if args.speed_max is not None else (preset or {}).get('speed_threshold_max_cm_s', 5.0)
                gated_min = _gated_minutes(pos_file, getattr(args, 'ppm', None), g_min, g_max) if pos_file else None
                metrics['event_rate_per_min_total_time'] = metrics['event_rate_per_min']
                metrics['speed_range_cm_s'] = f"{g_min}-{g_max}"
                metrics['gated_duration_minutes'] = gated_min if gated_min is not None else ''
                metrics['event_rate_per_min'] = (len(starts_filtered) / gated_min) if gated_min else ''
                if not gated_min:
                    print("  Warning: behaviour-gated rate not computed (no .pos for this session); "
                          "see event_rate_per_min_total_time")
            
            # Save metrics
            suffix_bits = []
            if args.preset:
                suffix_bits.append(args.preset)
            if args.band:
                suffix_bits.append('band')
            if behavior_flag:
                suffix_bits.append('gated')
            suffix = '_' + '_'.join(suffix_bits) if suffix_bits else ''

            metrics_file = output_dir / f"{scores_file.stem}_hfo_metrics{suffix}.csv"
            filtered_file = None
            if args.save_filtered and mask is not None:
                filtered_output_dir = output_dir / "filtered_scores"
                filtered_file = filtered_output_dir / f"{scores_file.stem}{suffix}.txt"
            for target in (metrics_file, filtered_file):
                if target is not None and target.exists():
                    raise FileExistsError(f"Output already exists: {target}")

            # Exclusive creation still protects against races after the preflight.
            # Roll back only files created by this invocation if a later write fails.
            created = []
            try:
                with open(metrics_file, 'x') as f:
                    created.append(metrics_file)
                    f.write("metric,value\n")
                    for key, val in metrics.items():
                        f.write(f"{key},{val}\n")
                if filtered_file is not None:
                    filtered_output_dir.mkdir(parents=True, exist_ok=True)
                    with open(filtered_file, 'x', encoding='utf-8', newline='') as f:
                        created.append(filtered_file)
                        df_filtered.to_csv(f, sep='\t', index=False)
            except Exception:
                for target in reversed(created):
                    target.unlink(missing_ok=True)
                raise
            print(f"  Saved metrics -> {metrics_file}")
            if filtered_file is not None:
                print(f"  Saved filtered scores -> {filtered_file}")
            report.ok(scores_file)
        
        except Exception as e:
            print(f"  Error processing {scores_file}: {e}")
            failures += 1
            report.fail(scores_file, f"{type(e).__name__}: {e}")
            if args.verbose:
                import traceback
                traceback.print_exc()
    if not folder_mode:
        if failures:   # single scores file: unchanged, an error (exit 1)
            raise RuntimeError(f"Failed to process {failures} scores file(s)")
        return EXIT_OK
    code = report.finish(output_dir)
    if code != EXIT_OK:
        # RuntimeError subclass, as before; `stlar` exits with 3 (some failed) or 4 (none processed)
        raise BatchExit(f"Failed to process {failures} of {len(scores_files)} scores file(s)", code)
    return EXIT_OK


def _dl_burst_mask(df):
    """Boolean mask of DL burst rows ('Is Burst:' column written by dl-batch), or None if the column is absent."""
    col = next((c for c in df.columns if str(c).strip().lower().rstrip(':').replace('_', ' ') == 'is burst'), None)
    if col is None:
        return None
    return df[col].astype(str).str.strip().str.lower().isin(('true', '1', 'yes')).to_numpy()


def run_filter_scores(args: argparse.Namespace):
    """Filter scores with optional region preset, band whitelist, and behavior gating."""
    scores_path = Path(args.scores).expanduser()
    output_dir = Path(args.output).expanduser() if args.output else scores_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if not scores_path.exists():
        raise FileNotFoundError(f"Scores file not found: {scores_path}")
    
    try:
        # Load scores
        starts, stops, df = _load_scores_from_txt(scores_path)
        
        # Ensure starts/stops are numpy arrays
        starts = np.asarray(starts, dtype=float)
        stops = np.asarray(stops, dtype=float)
        durations_ms = stops - starts

        # Compute speed if behavior gating is enabled and we have position data
        session_name = scores_path.stem.rsplit('_', 1)[0]
        # a preset may switch behaviour gating on by itself (LEC/Hippocampus/MEC do): resolve it first
        _presets = _load_region_presets(Path(args.preset_file) if args.preset_file else None) if (args.preset or args.preset_file) else {}
        _pre = _presets.get(args.preset) if args.preset else None
        gate_flag = args.behavior_gating or bool(_pre and _pre.get('behavior_gating', False))
        pos_file = _resolve_pos_file(args, session_name, 1) if gate_flag else None
        if gate_flag and pos_file is not None:
            if 'Speed(cm/s):' not in df.columns:  # Only compute if not already in file
                speed_values = _compute_speed_at_events(
                    np.column_stack((starts, stops)),
                    pos_file,
                    getattr(args, 'ppm', None),
                    fs_eeg=50,  # Position file sampling rate is typically 50 Hz
                    verbose=args.verbose
                )
                if speed_values is not None:
                    df['Speed(cm/s):'] = speed_values
                    if args.verbose:
                        print(f"Added speed column from {pos_file.name}")
                else:
                    print(f"Warning: Could not compute speed from {pos_file.name}")

        # Base duration filters
        mask = np.ones(len(starts), dtype=bool)
        if args.min_duration_ms is not None:
            mask &= durations_ms >= float(args.min_duration_ms)
        if args.max_duration_ms is not None:
            mask &= durations_ms <= float(args.max_duration_ms)

        # Optional preset-based filters
        preset = None
        band_filters = _parse_band_filters(args.band)
        if args.preset or args.preset_file:
            presets = _load_region_presets(Path(args.preset_file) if args.preset_file else None)
            if args.preset and args.preset not in presets:
                raise ValueError(f"preset '{args.preset}' not found; available: {list(presets.keys())}")
            preset = presets.get(args.preset) if args.preset else None
            band_filters = _parse_band_filters(args.band)

        if preset or args.behavior_gating or args.band:
            preset_mask = _apply_preset_and_gating(
                df=df,
                starts_ms=starts,
                stops_ms=stops,
                preset=preset or {},
                band_filters=band_filters,
                behavior_gating=args.behavior_gating or (preset.get('behavior_gating', False) if preset else False),
                speed_min=args.speed_min,
                speed_max=args.speed_max,
            )
            mask &= preset_mask

        df_filtered = df[mask].copy()

        # Save filtered
        suffix_bits = []
        if args.preset:
            suffix_bits.append(args.preset)
        if args.band:
            suffix_bits.append('band')
        if args.behavior_gating:
            suffix_bits.append('gated')
        suffix = '_' + '_'.join(suffix_bits) if suffix_bits else '_filtered'
        output_file = output_dir / f"{scores_path.stem}{suffix}.txt"
        df_filtered.to_csv(output_file, sep='\t', index=False, mode='x')
        
        print(f"Filtered: {len(starts)} -> {len(df_filtered)} events")
        print(f"Saved -> {output_file}")
    
    except Exception as e:
        print(f"Error filtering scores: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        raise


__all__ = ['build_parser', 'run_hilbert_batch', 'run_ste_batch', 'run_mni_batch', 'run_consensus_batch', 'run_dl_batch', 'run_prepare_dl', 'run_train_dl', 'run_export_dl', 'run_metrics_batch', 'run_filter_scores']


def run_import(args: argparse.Namespace):
    """Import recordings of other systems (hfoGUI/core/importer.py)."""
    from .core import importer as im
    if args.list:
        for path in args.inputs:
            rec = im.open_recording(path, args.stream)
            print(f'{path}\n  {im.SYSTEM_NAMES[rec.system]}, {rec.fs:g} Hz, {rec.duration_s / 60:.1f} min' +
                  (f' in {len(rec.parts)} separate parts' if len(rec.parts) > 1 else ''))
            for name in im.streams(path):
                print(f"  stream: {name}{'  <- imported by default' if name == rec.stream else ''}")
            for group in dict.fromkeys(rec.groups):
                members = [c for c, g in zip(rec.channels, rec.groups) if g == group]
                print(f"  {group}: {len(members)} channels, {members[0]} ... {members[-1]}")
            for note in rec.notes:
                print('  note:', note)
            if rec.position is not None:
                print('  position:', rec.position.source)
        return EXIT_OK
    if not args.output:
        raise UsageError('import needs -o <folder> for the imported sessions (or --list to look first)')
    if len(args.inputs) > 1 and (args.name or args.position):
        raise UsageError('--name and --position are for one recording. For several, put <recording>_position.csv next to '
                         'each recording')
    report = BatchReport('import', unit='recording')
    for path in args.inputs:
        try:
            print(f'Importing {path}')
            rec = im.open_recording(path, args.stream)
            source = args.position or im.position_beside(path)
            position = im.read_position(source, args.position_unit, args.ppm, args.y_down, args.position_time) if source else None

            shown = [-1]

            def progress(done, text):
                if args.verbose and int(done * 20) != shown[0]:
                    shown[0] = int(done * 20)
                    print(f'  {100 * done:3.0f}% {text}')
            for session in im.convert(rec, args.output, args.name, args.channels, position, args.start, args.stop,
                                      args.split_ports, args.notch, progress):
                print(f"  {session['set']}: {len(session['channels'])} channel(s), {session['duration_s'] / 60:.1f} min")
                for note in session['notes']:
                    print('    note:', note)
            report.ok(path)
        except im.MissingPackage as exc:
            raise MissingDependencyError(str(exc)) from exc
        except (im.ImportFailed, FileExistsError, OSError) as exc:
            if len(args.inputs) == 1:
                raise InputError(str(exc)) from exc
            print(f'  error: {exc}', file=sys.stderr)
            report.fail(path, str(exc))
    return EXIT_OK if len(args.inputs) == 1 else report.finish(args.output)


def main(args=None):
    """Main CLI entry point. Can accept pre-parsed args or parse from sys.argv.

    Returns the process exit status (see hfoGUI/batch_status.py); batch commands that historically raised keep
    raising (BatchExit carries the exit status that `stlar` uses).
    """
    if args is None:
        parser = build_parser()
        args = parser.parse_args()
    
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
    elif args.command == 'prepare-dl':
        return run_prepare_dl(args) or EXIT_OK
    elif args.command == 'train-dl':
        return run_train_dl(args) or EXIT_OK
    elif args.command == 'export-dl':
        return run_export_dl(args) or EXIT_OK
    elif args.command == 'standout-batch':
        return _run_batch_job(args, _process_standout_file)
    elif args.command == 'study':
        from .core.Study import run_study
        return run_study(args)
    elif args.command == 'label-events':
        return run_label_events(args)
    elif args.command == 'scoring-page':
        return run_scoring_page(args)
    elif args.command == 'train-events':
        return run_train_events(args)
    elif args.command == 'events-batch':
        return run_events_batch(args)
    elif args.command == 'metrics-batch':
        return run_metrics_batch(args) or EXIT_OK
    elif args.command == 'import':
        return run_import(args)
    elif args.command == 'filter-scores':
        run_filter_scores(args)
        return EXIT_OK
    else:
        parser = build_parser()
        parser.print_help()
        return EXIT_OK


def cli_exit_status(args=None):
    """main() for a process: expected errors become their exit status with a one-line message on stderr.

    BatchExit / MissingDependencyError / InputError / UsageError carry their exit status; an existing output
    (FileExistsError: STLAR never overwrites results) or a missing input file (FileNotFoundError) exits 1. These
    used to end in a full traceback. -v/--verbose still shows the traceback.
    """
    import sys
    try:
        return main(args) or EXIT_OK
    except (BatchExit, MissingDependencyError, InputError) as exc:
        print('error: {}'.format(exc), file=sys.stderr)
        return exc.exit_code
    except (FileExistsError, FileNotFoundError) as exc:
        if getattr(args, 'verbose', False):
            raise
        print('error: {}'.format(exc), file=sys.stderr)
        return EXIT_ERROR


if __name__ == '__main__':
    import sys
    sys.exit(cli_exit_status())
