"""
process_missing_obj.py  — run from spatial_mapper/src/ workdir
Processes the 4 object sessions missing from full_batch_inference_object_sessions.csv.

Uses IDENTICAL detection pipeline as full_batch_object_sessions.py:
  - Hilbert: butter(4) bandpass, sd_threshold=4/3, min_peaks=4, merge_ms=25
  - DL threshold: 0.5 (matching existing CSV)
  - Speed: PPM=485, STLAR standard pipeline (corrected)
"""
import sys, os, re, csv, warnings
from pathlib import Path
import numpy as np
import scipy.ndimage
from scipy.signal import butter, filtfilt, hilbert as sp_hilbert

warnings.filterwarnings('ignore')
os.environ['QT_QPA_PLATFORM'] = 'offscreen'

# Paths
HERE   = Path(__file__).parent
STLAR  = HERE.parent.parent
HFOGUI = STLAR / 'hfoGUI'
DATA   = Path(r'C:/Users/EphysLaptop/Downloads/AD-LFP/Project_Data')
OUT_CSV = DATA / 'full_batch_inference_object_sessions.csv'

# Import pos tools BEFORE adding hfoGUI to path (namespace collision)
from core.processors.Tint_Matlab import getpos, remBadTrack, speed2D

sys.path.insert(0, str(HFOGUI))
sys.path.insert(0, str(HFOGUI / 'dl_training'))
import torch
from model import Spectrogram2DCNN

# ── Config matching existing batch ────────────────────────────────────────────
PPM          = 485
POS_SMOOTH_S = 0.4
FS           = 4800
SEG_LEN      = 119
DL_THRESHOLD = 0.5   # matches full_batch_object_sessions.py

BANDS = {
    'lec_ripple':  dict(lo=100, hi=160, dmin=20, dmax=120),
    'fast_ripple': dict(lo=250, hi=500, dmin=10, dmax=80),
}
HIL_PARAMS = dict(sd_threshold=4, sd_threshold2=3, min_peaks=4, merge_ms=25)

MODELS = {
    'lec_ripple':  DATA / '_stlar_dl_production/lec_ripple/best.pt',
    'fast_ripple': DATA / '_stlar_dl_production/fast_ripple/best.pt',
}

# ── Load DL models ────────────────────────────────────────────────────────────
def load_model(path):
    ckpt  = torch.load(str(path), map_location='cpu', weights_only=False)
    state = ckpt.get('model_state', ckpt.get('model_state_dict', ckpt))
    m = Spectrogram2DCNN()
    m.load_state_dict(state)
    m.eval()
    return m

print('Loading DL models...')
dl_models = {b: load_model(p) for b, p in MODELS.items()}
print('Done.\n')

# ── EGF reading ───────────────────────────────────────────────────────────────
def read_egf(egf_path):
    data = np.fromfile(str(egf_path), dtype='<i2')
    # skip 10-sample header
    return data[10:].astype(np.float32)

def rec_dur_min(egf_path):
    n = (egf_path.stat().st_size - 20) // 2
    return n / FS / 60

# ── Hilbert detection (identical to full_batch_object_sessions.py) ────────────
def hilbert_detect(data, fs, lo, hi, sd_threshold=4, sd_threshold2=3,
                   min_peaks=4, merge_ms=25):
    b, a = butter(4, [lo, hi], btype='band', fs=fs)
    filt = filtfilt(b, a, data)
    env  = np.abs(sp_hilbert(filt))
    mu, sd = np.mean(env), np.std(env)
    thr1, thr2 = mu + sd_threshold*sd, mu + sd_threshold2*sd
    above = env > thr2
    events = []
    in_ev, start = False, 0
    for i, v in enumerate(above):
        if v and not in_ev:  in_ev, start = True, i
        elif not v and in_ev:
            seg = env[start:i]
            if seg.max() > thr1:
                pk = np.sum((filt[start:i][:-1] < 0) & (filt[start:i][1:] >= 0))
                if pk >= min_peaks:
                    events.append((start, i))
            in_ev = False
    merge_samp = int(merge_ms * fs / 1000)
    merged = []
    for ev in events:
        if merged and ev[0] - merged[-1][1] < merge_samp:
            merged[-1] = (merged[-1][0], ev[1])
        else:
            merged.append(list(ev))
    results = []
    for s, e in merged:
        dur_ms = (e-s)/fs*1000
        seg = filt[s:e]
        if len(seg) < 4: continue
        freqs = np.fft.rfftfreq(len(seg), 1/fs)
        psd   = np.abs(np.fft.rfft(seg))**2
        mask  = (freqs >= lo) & (freqs <= hi)
        peak_hz = float(freqs[mask][np.argmax(psd[mask])]) if mask.any() else (lo+hi)/2
        results.append(dict(start_ms=round(s/fs*1000, 1),
                            stop_ms=round(e/fs*1000, 1),
                            dur_ms=round(dur_ms, 1),
                            peak_hz=round(peak_hz, 1)))
    return results

# ── Position / speed ──────────────────────────────────────────────────────────
def load_pos_standard(pos_path):
    try:
        x, y, t, fps = getpos(str(pos_path), PPM, flip_y=True)
        x = x.flatten(); y = y.flatten(); t = t.flatten()
        xc, yc, tc = remBadTrack(x.reshape(-1,1), y.reshape(-1,1), t.reshape(-1,1), 2)
        x, y, t = xc.flatten(), yc.flatten(), tc.flatten()
        valid = ~(np.isnan(x) | np.isnan(y))
        x, y, t = x[valid], y[valid], t[valid]
        if len(x) < 4: return None, None
        klen = max(1, int(np.ceil(POS_SMOOTH_S * fps)))
        kernel = np.ones(klen)/klen
        x = scipy.ndimage.convolve(x, kernel, mode='nearest')
        y = scipy.ndimage.convolve(y, kernel, mode='nearest')
        spd = speed2D(x.reshape(-1,1), y.reshape(-1,1), t.reshape(-1,1))
        return t, np.array(spd).flatten()
    except Exception as e:
        print(f'    POS error: {e}'); return None, None

def speed_at(t_arr, spd_arr, s_ms, e_ms):
    if t_arr is None: return float('nan')
    mask = (t_arr >= s_ms/1000) & (t_arr <= e_ms/1000)
    if not mask.any():
        return float(spd_arr[np.argmin(np.abs(t_arr - (s_ms+e_ms)/2000))])
    return float(np.nanmean(spd_arr[mask]))

# ── DL inference ──────────────────────────────────────────────────────────────
def extract_seg(signal, s_ms, e_ms):
    mid = int((s_ms+e_ms)/2000 * FS)
    half = SEG_LEN // 2
    s, e = mid-half, mid-half+SEG_LEN
    if s < 0 or e > len(signal): return None
    seg = signal[s:e].copy().astype(np.float32)
    seg -= seg.mean()
    rms = np.sqrt(np.mean(seg**2))
    if rms > 0: seg /= rms
    return seg

def run_dl(model, signal, events):
    out = []
    with torch.no_grad():
        for ev in events:
            seg = extract_seg(signal, ev['start_ms'], ev['stop_ms'])
            if seg is None:
                out.append((0.0, False)); continue
            x = torch.tensor(seg).unsqueeze(0)
            conf = float(torch.sigmoid(model(x)).squeeze())
            out.append((conf, conf >= DL_THRESHOLD))
    return out

# ── Sessions ──────────────────────────────────────────────────────────────────
SESSIONS = [
    dict(animal='NON 88a-1', grp='AppTau_Group-2', obj_pos='0', depth=3000,
         egf=DATA/'Experiment-2/Group-2/NON 88a-1/20180607-ROUND-3000-0.egf',
         pos=DATA/'Experiment-2/Group-2/NON 88a-1/20180607-ROUND-3000-0.pos'),
    dict(animal='ANT 140-4', grp='AppTau_Group-3', obj_pos='90', depth=3000,
         egf=DATA/'Experiment-2/Group-3/ANT 140-4/20180612-ROUND-3000-NO-90.egf',
         pos=DATA/'Experiment-2/Group-3/ANT 140-4/20180612-ROUND-3000-NO-90.pos'),
    dict(animal='ANT 140-4', grp='AppTau_Group-3', obj_pos='180', depth=3000,
         egf=DATA/'Experiment-2/Group-3/ANT 140-4/20180612-ROUND-3000-NO-180.egf',
         pos=DATA/'Experiment-2/Group-3/ANT 140-4/20180612-ROUND-3000-NO-180.pos'),
    dict(animal='ANT 120-4', grp='AppTau_Group-3', obj_pos='0', depth=3050,
         egf=DATA/'Experiment-2/Group-3/ANT 120-4/20170606-3050-object0-foundmoved.egf',
         pos=DATA/'Experiment-2/Group-3/ANT 120-4/20170606-3050-object0-foundmoved.pos'),
]

# ── Read fieldnames ───────────────────────────────────────────────────────────
with open(OUT_CSV) as f:
    fieldnames = csv.DictReader(f).fieldnames

new_rows = []

for sess in SESSIONS:
    egf, pos_path = sess['egf'], sess['pos']
    animal, obj_pos, depth = sess['animal'], sess['obj_pos'], sess['depth']
    grp = sess['grp']
    date = egf.stem.split('-')[0]

    print(f'\n── {animal} | {egf.name} | obj={obj_pos}°')
    if not egf.exists() or not pos_path.exists():
        print('  Missing file, skip'); continue

    dur_min = rec_dur_min(egf)
    signal  = read_egf(egf)
    t_arr, spd_arr = load_pos_standard(pos_path)
    if t_arr is None:
        print('  POS failed, skip'); continue
    print(f'  dur={dur_min:.1f} min | signal={len(signal)} samp | pos={len(t_arr)} frames')

    for band, cfg in BANDS.items():
        lo, hi = cfg['lo'], cfg['hi']
        dmin, dmax = cfg['dmin'], cfg['dmax']
        events = hilbert_detect(signal, FS, lo, hi, **HIL_PARAMS)
        events = [e for e in events if dmin <= e['dur_ms'] <= dmax]
        print(f'  {band}: {len(events)} candidates', end='  ')
        if not events:
            print(); continue
        dl_res = run_dl(dl_models[band], signal, events)
        n_true = 0
        for i, (ev, (conf, pred)) in enumerate(zip(events, dl_res)):
            spd_val = speed_at(t_arr, spd_arr, ev['start_ms'], ev['stop_ms'])
            state   = 'rest' if (not np.isnan(spd_val) and spd_val < 5.0) else 'active'
            if pred: n_true += 1
            new_rows.append({
                'experiment':        'AppTau',
                'group':             grp,
                'animal':            animal,
                'session_date':      date,
                'band':              band,
                'ev_id':             f'HIL{i+1}',
                'start_ms':          ev['start_ms'],
                'stop_ms':           ev['stop_ms'],
                'dur_ms':            ev['dur_ms'],
                'peak_hz':           ev['peak_hz'],
                'speed_cm_s':        round(float(spd_val), 3),
                'state':             state,
                'ft_confidence':     round(conf, 4),
                'ft_pred':           'true' if pred else 'false',
                'recording_dur_min': round(dur_min, 4),
                'object_position':   obj_pos,
                'depth_um':          depth,
            })
        print(f'DL-TRUE={n_true}')

print(f'\nTotal new rows: {len(new_rows)}')
with open(OUT_CSV, 'a', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
    writer.writerows(new_rows)
print(f'Appended to {OUT_CSV.name}. Done.')
