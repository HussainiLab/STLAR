"""
SPATIAL ANALYSIS — All 3 Phases (must run from spatial_mapper/src/)
"""
import os, sys, csv, struct, warnings, traceback
os.environ['QT_QPA_PLATFORM'] = 'offscreen'

# spatial_mapper/src for initialize_fMap imports
SPATIAL_SRC = r'C:/Users/EphysLaptop/Documents/code/python/STLAR/spatial_mapper/src'
if SPATIAL_SRC not in sys.path:
    sys.path.insert(0, SPATIAL_SRC)

# NOTE: do NOT add hfoGUI to sys.path here — it has its own 'core' package
# that would shadow spatial_mapper/src/core and break initialize_fMap imports.
# All hfoGUI functions we need (animal_tracking) are inlined below.

from PyQt5.QtGui import QGuiApplication
_app = QGuiApplication(sys.argv)

from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy import stats as scipy_stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
from matplotlib.patches import Ellipse

warnings.filterwarnings('ignore')

# ── Inline BatchWorker (avoids importing batch_ssm which has core.processors at module level) ──
class BatchWorker:
    class MockSignals:
        def __init__(self): self.progress_value=0; self.progress_text=""
        def emit(self, value=None):
            if isinstance(value, str): self.progress_text=value; print(f"  → {value}")
            else: self.progress_value=value
    def __init__(self, output_dir=None):
        self.output_dir=output_dir; self.progress_messages=[]; self.signals=self.MockSignals()
        class PS:
            def __init__(self,s): self.w=s
            def emit(self,v):
                if isinstance(v,str): self.w.progress_text=v; print(f"  → {v}")
                else: self.w.progress_value=v
        class TPS:
            def __init__(self,s): self.w=s
            def emit(self,v): self.w.progress_text=v; print(f"  → {v}")
        self.signals.progress=PS(self.signals); self.signals.text_progress=TPS(self.signals)
    def log(self,msg): print(f"[SSM] {msg}"); self.progress_messages.append(msg)

# ── Import initialize_fMap directly (no batch_ssm dependency) ──
from initialize_fMap import initialize_fMap, compute_polar_binned_analysis

# ── STLAR tracking functions (inlined from hfoGUI/core/animal_tracking.py) ──
# Avoids the core.* namespace collision between spatial_mapper/src/core and hfoGUI/core
import struct as _struct
from scipy.ndimage import convolve as _convolve

def fixTimestamps(post):
    post = np.asarray(post, dtype=float).flatten()
    first = float(post[0]); N = len(post)
    uniquePost = np.unique(post)
    if len(uniquePost) != N:
        numZeros = 0
        while post[-1 - numZeros] == 0: numZeros += 1
        last = first + (N - 1 - numZeros) * 0.02
        fixedPost = np.arange(first, last + 0.02, 0.02).reshape(-1,1)
        return True, fixedPost
    return False, []

def remBadTrack(x, y, t, threshold):
    remInd = []
    diffx = np.diff(x, axis=0); diffy = np.diff(y, axis=0)
    diffR = np.sqrt(diffx**2 + diffy**2)
    diffR[np.isnan(diffR)] = threshold
    ind = np.where(diffR > threshold)[0]
    if len(ind) == 0: return x, y, t
    offset = 2 if ind[-1] == len(x) else 1
    for index in range(len(ind) - offset):
        if ind[index+1] == ind[index]+1:
            remInd.append(ind[index]+1)
        else:
            idx = np.where(x[ind[index]+1:ind[index+1]+2] == x[ind[index]+1])[0]
            if len(idx) == len(x[ind[index]+1:ind[index+1]+2]):
                remInd.extend(list(range(ind[index]+1, ind[index+1]+2)))
    keep = np.setdiff1d(np.arange(len(x)), remInd)
    x=x[keep]; y=y[keep]; t=t[keep]
    return x.reshape(-1,1), y.reshape(-1,1), t.reshape(-1,1)

def centerBox(posx, posy):
    posx=posx[~np.isnan(posx)]; posy=posy[~np.isnan(posy)]
    NE=np.array([np.amax(posx),np.amax(posy)]); NW=np.array([np.amin(posx),np.amax(posy)])
    SW=np.array([np.amin(posx),np.amin(posy)]); SE=np.array([np.amax(posx),np.amin(posy)])
    x=np.mean([np.amax([NE[0],SE[0]]),np.amin([NW[0],SW[0]])])
    y=np.mean([np.amax([NW[1],NE[1]]),np.amin([SW[1],SE[1]])])
    return np.array([x,y])

def speed2D(x, y, t):
    N=len(x); v=np.zeros((N,1))
    for i in range(1, N-1):
        v[i]=np.sqrt((x[i+1]-x[i-1])**2+(y[i+1]-y[i-1])**2)/(t[i+1]-t[i-1])
    v[0]=v[1]; v[-1]=v[-2]; v=v.flatten()
    kernel=np.ones(12)/12
    return np.convolve(v, kernel, mode='same')


# ── Inline plot_trajectory_with_eois (from batch_ssm.py, no core.processors needed) ──
def _label_color(label, idx):
    pal = {'lec_ripple':'#1f77b4','fast_ripple':'#ff7f0e','ripple':'#1f77b4',
           'fast ripple':'#ff7f0e','eoi':'#2ca02c','artifact':'#d62728'}
    return pal.get((label or '').strip().lower(), plt.get_cmap('tab10').colors[idx % 10])

def plot_trajectory_with_eois(output_path, pos_x_chunks, pos_y_chunks,
                               eoi_segments, ppm=None, arena_shape=None, binned_data=None):
    def _flatten(chunks):
        arrs=[np.asarray(c) for c in chunks if len(c)>0]
        return np.concatenate(arrs) if arrs else np.array([])
    def _to_cm(v): return (v/ppm)*100.0 if ppm and ppm>0 else v

    tx=_flatten(pos_x_chunks); ty=_flatten(pos_y_chunks)
    tx=_to_cm(tx); ty=_to_cm(ty)
    unit="cm" if ppm and ppm>0 else "px"
    min_x,max_x=(float(np.min(tx)),float(np.max(tx))) if tx.size else (0,1)
    min_y,max_y=(float(np.min(ty)),float(np.max(ty))) if ty.size else (0,1)

    fig,ax=plt.subplots(figsize=(8,8))
    if tx.size and ty.size:
        ax.plot(tx,ty,color="#b0b0b0",linewidth=0.7,alpha=0.7,label="Trajectory")
    # Arena circle
    if arena_shape and ("Circle" in arena_shape or "Ellipse" in arena_shape):
        w=max_x-min_x; h=max_y-min_y
        cx=min_x+w/2; cy=min_y+h/2
        e=Ellipse((cx,cy),w,h,fill=False,edgecolor='gray',linestyle='--',alpha=0.5)
        ax.add_patch(e)
    used=set(); li=0
    for ci,segs in (eoi_segments or {}).items():
        for sx,sy,lbl in segs:
            sx=_to_cm(np.asarray(sx)); sy=_to_cm(np.asarray(sy))
            col=_label_color(lbl,li); dlbl=lbl or "EOI"
            if dlbl not in used:
                ax.scatter(sx,sy,s=6,color=col,alpha=0.9,label=dlbl); used.add(dlbl); li+=1
            else:
                ax.scatter(sx,sy,s=6,color=col,alpha=0.9)
    ax.set_title("Trajectory with EOIs"); ax.set_xlabel(f"X ({unit})"); ax.set_ylabel(f"Y ({unit})")
    ax.set_aspect("equal","box"); ax.legend(loc="best",fontsize=8); ax.grid(True,alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_path,dpi=150,bbox_inches="tight"); plt.close(fig)



DATA     = Path(r'C:/Users/EphysLaptop/Downloads/AD-LFP/Project_Data')
OUT_DIR  = DATA / '_stlar_spatial'
OUT_DIR.mkdir(exist_ok=True)
for d in ['phase1','phase2','phase3','figures']: (OUT_DIR/d).mkdir(exist_ok=True)

INF_CSV  = DATA / 'full_batch_inference_stlar_speed.csv'
BATCH_DIR = DATA / '_stlar_full_batch'

PPM        = 485   # AD-LFP 2016-2018 rig; the .pos header's 300 is wrong. Do not use 595.
SPEED_REST = 5.0
CHUNK_SIZE = 60   # seconds

GROUPS = ['APOE_Group-1','APOE_Group-2','AppTau_Group-2','AppTau_Group-3']
GROUP_SHORT = {'APOE_Group-1':'APOE-3','APOE_Group-2':'APOE-4',
               'AppTau_Group-2':'Control','AppTau_Group-3':'AppTau'}
GROUP_COLORS= {'APOE_Group-1':'#1565C0','APOE_Group-2':'#C62828',
               'AppTau_Group-2':'#FF8F00','AppTau_Group-3':'#2E7D32'}

ANIMALS = [
    ('APOE','APOE_Group-1','A3',   DATA/'Experiment-1/Group-1/A3'),
    ('APOE','APOE_Group-1','A6',   DATA/'Experiment-1/Group-1/A6'),
    ('APOE','APOE_Group-1','A7',   DATA/'Experiment-1/Group-1/A7'),
    ('APOE','APOE_Group-1','A10',  DATA/'Experiment-1/Group-1/A10'),
    ('APOE','APOE_Group-2','A4',   DATA/'Experiment-1/Group-2/A4'),
    ('APOE','APOE_Group-2','A5',   DATA/'Experiment-1/Group-2/A5'),
    ('APOE','APOE_Group-2','A8',   DATA/'Experiment-1/Group-2/A8'),
    ('APOE','APOE_Group-2','A9',   DATA/'Experiment-1/Group-2/A9'),
    ('AppTau','AppTau_Group-2','NON 73-6',   DATA/'Experiment-2/Group-2/NON 73-6'),
    ('AppTau','AppTau_Group-2','NON 88a-1',  DATA/'Experiment-2/Group-2/NON 88a-1'),
    ('AppTau','AppTau_Group-2','NON INT-01', DATA/'Experiment-2/Group-2/NON INT-01'),
    ('AppTau','AppTau_Group-2','NON INT-02', DATA/'Experiment-2/Group-2/NON INT-02'),
    ('AppTau','AppTau_Group-2','NON INT-03', DATA/'Experiment-2/Group-2/NON INT-03'),
    ('AppTau','AppTau_Group-3','ANT 119a-6', DATA/'Experiment-2/Group-3/ANT 119a-6'),
    ('AppTau','AppTau_Group-3','ANT 120-4',  DATA/'Experiment-2/Group-3/ANT 120-4'),
    ('AppTau','AppTau_Group-3','ANT 133a-4', DATA/'Experiment-2/Group-3/ANT 133a-4'),
    ('AppTau','AppTau_Group-3','ANT 135a-7', DATA/'Experiment-2/Group-3/ANT 135a-7'),
    ('AppTau','AppTau_Group-3','ANT 140-4',  DATA/'Experiment-2/Group-3/ANT 140-4'),
]

def is_no_session(name):
    n = name.upper()
    return '-NO-' in n or n.endswith('-NO.EGF') or n.endswith('-NO.POS') \
           or 'NOODOR' in n or '-NO.' in n

def get_no_sessions(animal_dir):
    pos_stems = {f.stem for f in animal_dir.glob('*.pos') if is_no_session(f.name)}
    return [(egf, animal_dir/(egf.stem+'.pos'))
            for egf in sorted(animal_dir.glob('*.egf'))
            if is_no_session(egf.name) and egf.stem in pos_stems]

# ── Polar bin assignment ───────────────────────────────────────────────────────
EQUAL_AREA_R = 1.0/np.sqrt(2)   # inner/outer ring boundary
N_SECTORS    = 8

def assign_polar_bin(x_arr, y_arr):
    r     = np.sqrt(x_arr**2 + y_arr**2)
    theta = np.arctan2(y_arr, x_arr)
    ring  = (r >= EQUAL_AREA_R).astype(int)
    theta_edges = np.linspace(-np.pi, np.pi, N_SECTORS+1)
    sector = np.clip(np.digitize(theta, theta_edges)-1, 0, N_SECTORS-1)
    return ring, sector

def norm_pos(x_arr, y_arr):
    xc = (x_arr - np.nanmean(x_arr))
    yc = (y_arr - np.nanmean(y_arr))
    half_w = (np.nanmax(x_arr)-np.nanmin(x_arr))/2 or 1
    half_h = (np.nanmax(y_arr)-np.nanmin(y_arr))/2 or 1
    return xc/half_w, yc/half_h

def load_pos_stlar(pos_path):
    raw   = Path(pos_path).read_bytes()
    idx   = raw.find(b'data_start')+len(b'data_start')+1
    end   = raw.find(b'data_end', idx)
    hdr   = raw[:idx].decode('latin-1', errors='replace')
    flds  = {}
    for line in hdr.splitlines():
        k,_,v = line.partition(' '); flds[k.strip()]=v.strip()
    fps   = float(flds.get('sample_rate','50').split()[0])
    n_hdr = int(flds.get('num_pos_samples','0'))
    data  = raw[idx:end]; n=min(n_hdr,len(data)//20)
    if n==0: return None,None,None,None,fps
    x = np.array([struct.unpack('<H',data[i*20+4:i*20+6])[0] for i in range(n)],dtype=float)
    y = np.array([struct.unpack('<H',data[i*20+6:i*20+8])[0] for i in range(n)],dtype=float)
    t = np.arange(n,dtype=float).reshape(-1,1)/fps
    x=x.reshape(-1,1); y=y.reshape(-1,1)
    x[x==1023]=np.nan; y[y==1023]=np.nan
    _,fixed=fixTimestamps(t)
    if len(fixed): t=fixed
    t=t-t[0]
    center=centerBox(x,y)
    x_cm=100*(x-center[0])/PPM; y_cm=100*(-y+center[1])/PPM
    valid=~np.isnan(x_cm.flatten())&~np.isnan(y_cm.flatten())
    x_cm=x_cm[valid].reshape(-1,1); y_cm=y_cm[valid].reshape(-1,1); t=t[valid].reshape(-1,1)
    x_cm,y_cm,t=remBadTrack(x_cm,y_cm,t,2)
    spd=speed2D(x_cm,y_cm,t)
    return t.flatten(), x_cm.flatten(), y_cm.flatten(), spd, fps

# ── Load inference CSV ─────────────────────────────────────────────────────────
print("Loading inference CSV...")
inf_rows = list(csv.DictReader(open(INF_CSV)))
true_events = defaultdict(list)
for r in inf_rows:
    if r['ft_pred']=='true':
        true_events[(r['animal'], r['session_date'], r['band'])].append({
            'start_ms': float(r['start_ms']),
            'stop_ms':  float(r['stop_ms']),
            'state':    r['state'],
        })
print(f"  {sum(len(v) for v in true_events.values())} DL-TRUE events indexed")

# ══════════════════════════════════════════════════════════════════════════════
# PHASE 1 — Custom polar HFO spatial density maps
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("PHASE 1: Polar HFO event density + occupancy maps")
print("="*70)

animal_results = {}

for (exp, group, animal, animal_dir) in ANIMALS:
    if not animal_dir.exists(): continue
    sessions = get_no_sessions(animal_dir)
    if not sessions: continue
    print(f"\n  {animal} ({GROUP_SHORT[group]}) — {len(sessions)} sessions", flush=True)

    occ_frames   = np.zeros((2,8))
    ev_counts    = {'lec_ripple': np.zeros((2,8)), 'fast_ripple': np.zeros((2,8)),
                    'lec_rest': np.zeros((2,8)), 'fr_rest': np.zeros((2,8)),
                    'lec_active': np.zeros((2,8)), 'fr_active': np.zeros((2,8))}
    cooc_counts  = np.zeros((2,8))
    total_dur_min = 0.0
    fps_last = 50.0

    for egf_path, pos_path in sessions:
        stem      = egf_path.stem
        sess_date = stem[:8]
        try:
            result = load_pos_stlar(pos_path)
            if result[0] is None: continue
            t_arr, x_cm, y_cm, spd, fps = result
            fps_last = fps
        except Exception as e:
            print(f"    [pos error] {stem}: {e}"); continue

        total_dur_min += len(t_arr)/fps/60.0
        xn, yn = norm_pos(x_cm, y_cm)
        ring, sector = assign_polar_bin(xn, yn)

        for i in range(len(ring)):
            occ_frames[ring[i], sector[i]] += 1

        for band in ['lec_ripple','fast_ripple']:
            evs = true_events.get((animal, sess_date, band), [])
            for ev in evs:
                mid_s = (ev['start_ms']+ev['stop_ms'])/2/1000.0
                i_pos = np.argmin(np.abs(t_arr - mid_s))
                r_bin = ring[i_pos]; s_bin = sector[i_pos]
                if band=='lec_ripple':
                    ev_counts['lec_ripple'][r_bin,s_bin] += 1
                    if ev['state']=='rest': ev_counts['lec_rest'][r_bin,s_bin]   += 1
                    else:                   ev_counts['lec_active'][r_bin,s_bin] += 1
                else:
                    ev_counts['fast_ripple'][r_bin,s_bin] += 1
                    if ev['state']=='rest': ev_counts['fr_rest'][r_bin,s_bin]    += 1
                    else:                   ev_counts['fr_active'][r_bin,s_bin]  += 1

            if band=='lec_ripple':
                fr_evs  = true_events.get((animal, sess_date, 'fast_ripple'), [])
                fr_mids = np.array([(e['start_ms']+e['stop_ms'])/2 for e in fr_evs])
                for ev in evs:
                    mid_ms = (ev['start_ms']+ev['stop_ms'])/2
                    if len(fr_mids) and np.any(np.abs(fr_mids - mid_ms) <= 25):
                        i_pos = np.argmin(np.abs(t_arr - mid_ms/1000.0))
                        cooc_counts[ring[i_pos], sector[i_pos]] += 1

    occ_min = occ_frames / (fps_last * 60.0)
    occ_min = np.where(occ_min < 1e-6, np.nan, occ_min)

    rate_maps = {key: np.where(np.isnan(occ_min), np.nan, counts / occ_min)
                 for key, counts in ev_counts.items()}
    occ_pct   = 100 * occ_frames / (occ_frames.sum() + 1e-9)
    cooc_rate = np.where(np.isnan(occ_min), np.nan,
                         cooc_counts / (ev_counts['lec_ripple'] + 1e-9) * 100)

    animal_results[animal] = {
        'group': group, 'exp': exp,
        'occ_pct': occ_pct, 'rate_maps': rate_maps,
        'cooc_rate': cooc_rate, 'total_dur_min': total_dur_min,
        'occ_frames': occ_frames,
    }
    inner = np.nanmean(rate_maps['lec_ripple'][0,:])
    print(f"    dur={total_dur_min:.0f}min  LEC inner-ring rate={inner:.3f} ev/min", flush=True)

# ── CSV ───────────────────────────────────────────────────────────────────────
p1_csv_rows = []
for animal, d in animal_results.items():
    for ri in range(2):
        for si in range(8):
            row = {'animal':animal,'group':d['group'],'exp':d['exp'],
                   'ring':ri,'sector':si,
                   'occ_pct':round(d['occ_pct'][ri,si],3),
                   'total_dur_min':round(d['total_dur_min'],2)}
            for key in d['rate_maps']:
                v = d['rate_maps'][key][ri,si]
                row[f'rate_{key}'] = round(float(v),4) if not np.isnan(v) else ''
            v = d['cooc_rate'][ri,si]
            row['cooc_rate_pct'] = round(float(v),2) if not np.isnan(v) else ''
            p1_csv_rows.append(row)

p1_csv = OUT_DIR/'phase1'/'polar_event_rates.csv'
with open(p1_csv,'w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(p1_csv_rows[0].keys())); w.writeheader(); w.writerows(p1_csv_rows)
print(f"\nPhase 1 CSV: {p1_csv}")

# ── Figures ───────────────────────────────────────────────────────────────────
def draw_polar_map(ax, data_2x8, title, cmap='hot', vmin=None, vmax=None, show_values=True):
    theta_edges = np.linspace(-np.pi, np.pi, N_SECTORS+1)
    if vmin is None: vmin = np.nanmin(data_2x8)
    if vmax is None: vmax = np.nanmax(data_2x8)
    if vmax <= vmin: vmax = vmin + 1e-6
    norm_  = mcolors.Normalize(vmin=vmin, vmax=vmax)
    cmap_fn = cm.get_cmap(cmap)

    for ring_i, (r_in, r_out) in enumerate([(0, EQUAL_AREA_R),(EQUAL_AREA_R, 1.0)]):
        for s in range(N_SECTORS):
            t1,t2 = theta_edges[s], theta_edges[s+1]
            val   = data_2x8[ring_i, s]
            color = cmap_fn(norm_(val)) if not np.isnan(val) else '#cccccc'
            thetas = np.linspace(t1,t2,20)
            xs = np.concatenate([[r_in*np.cos(t1)], r_out*np.cos(thetas), [r_in*np.cos(t2)]])
            ys = np.concatenate([[r_in*np.sin(t1)], r_out*np.sin(thetas), [r_in*np.sin(t2)]])
            ax.fill(xs, ys, color=color, edgecolor='white', linewidth=0.5)
            if show_values and not np.isnan(val):
                tm = (t1+t2)/2; rm = (r_in+r_out)/2
                ax.text(rm*np.cos(tm), rm*np.sin(tm), f'{val:.2f}',
                        ha='center', va='center', fontsize=5.5,
                        color='white' if norm_(val)>0.6 else 'black')

    ax.add_patch(plt.Circle((0,0), 1.0, fill=False, edgecolor='#555', linewidth=1.2))
    ax.add_patch(plt.Circle((0,0), EQUAL_AREA_R, fill=False, edgecolor='#aaa', linewidth=0.6, linestyle='--'))
    ax.set_xlim(-1.3,1.3); ax.set_ylim(-1.3,1.3)
    ax.set_aspect('equal'); ax.axis('off')
    ax.set_title(title, fontsize=8, pad=3)
    sm = cm.ScalarMappable(cmap=cmap_fn, norm=norm_); sm.set_array([])
    plt.colorbar(sm, ax=ax, shrink=0.6, pad=0.02, aspect=15)

def grp_avg(group, key, src='rate_maps'):
    maps = [d[src] if src!='rate_maps' else d['rate_maps'][key]
            for a,d in animal_results.items() if d['group']==group]
    if src != 'rate_maps':
        maps = [d[src] for a,d in animal_results.items() if d['group']==group]
    return np.nanmean(maps, axis=0) if maps else np.zeros((2,8))

print("\nGenerating Phase 1 figures...")

# P1-1: HFO rates all states
fig, axes = plt.subplots(2, 4, figsize=(16,8))
fig.suptitle('Phase 1 — HFO Event Rate (ev/min per polar bin, occupancy-normalised)\nTop: LEC Ripple  |  Bottom: Fast Ripple', fontsize=11, fontweight='bold')
vmax_lr = max(np.nanmax(grp_avg(g,'lec_ripple'))  for g in GROUPS)
vmax_fr = max(np.nanmax(grp_avg(g,'fast_ripple')) for g in GROUPS)
for gi,grp in enumerate(GROUPS):
    n = sum(1 for _,d in animal_results.items() if d['group']==grp)
    draw_polar_map(axes[0,gi], grp_avg(grp,'lec_ripple'),  f"{GROUP_SHORT[grp]} (n={n})", 'Blues',  0, vmax_lr)
    draw_polar_map(axes[1,gi], grp_avg(grp,'fast_ripple'), '',                            'Reds',   0, vmax_fr)
plt.tight_layout()
fig.savefig(OUT_DIR/'phase1'/'p1_group_hfo_rates.png', dpi=130, bbox_inches='tight'); plt.close(fig)
print("  p1_group_hfo_rates.png")

# P1-2: LEC rest vs active
fig, axes = plt.subplots(2, 4, figsize=(16,8))
fig.suptitle('Phase 1 — LEC Ripple Rate: Rest (top) vs Active (bottom)', fontsize=11, fontweight='bold')
vr = max(np.nanmax(grp_avg(g,'lec_rest'))   for g in GROUPS)
va = max(np.nanmax(grp_avg(g,'lec_active')) for g in GROUPS)
for gi,grp in enumerate(GROUPS):
    draw_polar_map(axes[0,gi], grp_avg(grp,'lec_rest'),   f"{GROUP_SHORT[grp]} REST",   'Blues',   0, vr)
    draw_polar_map(axes[1,gi], grp_avg(grp,'lec_active'), f"{GROUP_SHORT[grp]} ACTIVE", 'Oranges', 0, va)
plt.tight_layout()
fig.savefig(OUT_DIR/'phase1'/'p1_lec_rest_vs_active.png', dpi=130, bbox_inches='tight'); plt.close(fig)
print("  p1_lec_rest_vs_active.png")

# P1-3: FR rest vs active
fig, axes = plt.subplots(2, 4, figsize=(16,8))
fig.suptitle('Phase 1 — Fast Ripple Rate: Rest (top) vs Active (bottom)', fontsize=11, fontweight='bold')
vr = max(np.nanmax(grp_avg(g,'fr_rest'))   for g in GROUPS)
va = max(np.nanmax(grp_avg(g,'fr_active')) for g in GROUPS)
for gi,grp in enumerate(GROUPS):
    draw_polar_map(axes[0,gi], grp_avg(grp,'fr_rest'),   f"{GROUP_SHORT[grp]} REST",   'Reds',    0, vr)
    draw_polar_map(axes[1,gi], grp_avg(grp,'fr_active'), f"{GROUP_SHORT[grp]} ACTIVE", 'Oranges', 0, va)
plt.tight_layout()
fig.savefig(OUT_DIR/'phase1'/'p1_fr_rest_vs_active.png', dpi=130, bbox_inches='tight'); plt.close(fig)
print("  p1_fr_rest_vs_active.png")

# P1-4: Occupancy
fig, axes = plt.subplots(1, 4, figsize=(16,4))
fig.suptitle('Phase 1 — Arena Occupancy (% time per bin, group averages)', fontsize=11, fontweight='bold')
for gi,grp in enumerate(GROUPS):
    occ_maps = [d['occ_pct'] for a,d in animal_results.items() if d['group']==grp]
    m = np.nanmean(occ_maps,axis=0) if occ_maps else np.zeros((2,8))
    draw_polar_map(axes[gi], m, GROUP_SHORT[grp], 'YlOrBr', 0, None)
plt.tight_layout()
fig.savefig(OUT_DIR/'phase1'/'p1_occupancy.png', dpi=130, bbox_inches='tight'); plt.close(fig)
print("  p1_occupancy.png")

# P1-5: Co-occurrence
fig, axes = plt.subplots(1, 4, figsize=(16,4))
fig.suptitle('Phase 1 — Ripple/FR Co-occurrence Rate per Bin (% ripples with FR ±25ms)', fontsize=11, fontweight='bold')
for gi,grp in enumerate(GROUPS):
    cooc_maps = [d['cooc_rate'] for a,d in animal_results.items() if d['group']==grp]
    m = np.nanmean(cooc_maps,axis=0) if cooc_maps else np.zeros((2,8))
    draw_polar_map(axes[gi], m, GROUP_SHORT[grp], 'PuRd', 0, None)
plt.tight_layout()
fig.savefig(OUT_DIR/'phase1'/'p1_cooccurrence.png', dpi=130, bbox_inches='tight'); plt.close(fig)
print("  p1_cooccurrence.png")

# P1-6: Per-animal APOE
apoe_list = [(a,d) for a,d in animal_results.items() if d['exp']=='APOE']
if apoe_list:
    fig, axes = plt.subplots(2, 4, figsize=(16,7))
    fig.suptitle('Phase 1 — Per-Animal LEC Ripple Rate (APOE experiment)', fontsize=10, fontweight='bold')
    vmax_a = max(np.nanmax(d['rate_maps']['lec_ripple']) for _,d in apoe_list)
    for ai,(animal,d) in enumerate(apoe_list):
        ri = 0 if d['group']=='APOE_Group-1' else 1
        ci = ai % 4
        draw_polar_map(axes[ri,ci], d['rate_maps']['lec_ripple'],
                       f"{animal} ({GROUP_SHORT[d['group']]})", 'Blues', 0, vmax_a)
    for ax in axes.flatten():
        if not ax.get_title(): ax.axis('off')
    plt.tight_layout()
    fig.savefig(OUT_DIR/'phase1'/'p1_per_animal_apoe.png', dpi=130, bbox_inches='tight'); plt.close(fig)
    print("  p1_per_animal_apoe.png")

print("\nPhase 1 complete.")

# ══════════════════════════════════════════════════════════════════════════════
# PHASE 2 — Trajectory + HFO event overlay
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("PHASE 2: Trajectory + HFO event overlay plots")
print("="*70)

def best_session(animal, animal_dir):
    sessions = get_no_sessions(animal_dir)
    if not sessions: return None
    best=None; best_n=-1
    for egf,pos in sessions:
        stem=egf.stem; sd=stem[:8]
        n=sum(len(true_events.get((animal,sd,b),[])) for b in ['lec_ripple','fast_ripple'])
        if n>best_n: best_n=n; best=(egf,pos,stem)
    return best

for (exp, group, animal, animal_dir) in ANIMALS:
    if not animal_dir.exists(): continue
    sess = best_session(animal, animal_dir)
    if sess is None: continue
    egf_path, pos_path, stem = sess
    sess_date = stem[:8]
    out_path = OUT_DIR/'phase2'/f'{animal}_trajectory.png'
    if out_path.exists():
        print(f"  {animal}: skip (exists)"); continue
    print(f"  {animal}: {stem}", flush=True)
    try:
        worker = BatchWorker(output_dir=str(OUT_DIR/'phase2'))
        result = initialize_fMap(worker, files=[str(pos_path), str(egf_path)],
                                 ppm=PPM, chunk_size=CHUNK_SIZE,
                                 window_type='hann', low_speed=0.0, high_speed=100.0)
        tracking = result[5]
        if not tracking: continue
        pos_x_chunks=tracking[0]; pos_y_chunks=tracking[1]
        t_chunks=tracking[2] if len(tracking)>2 else None

        eoi_segments={}
        if t_chunks:
            rip_evs=true_events.get((animal,sess_date,'lec_ripple'),[])
            fr_evs =true_events.get((animal,sess_date,'fast_ripple'),[])
            for ci,(cx,cy,ct) in enumerate(zip(pos_x_chunks,pos_y_chunks,t_chunks)):
                ct_arr=np.array(ct); segs=[]
                for evs,lbl in [(rip_evs,'lec_ripple'),(fr_evs,'fast_ripple')]:
                    for e in evs:
                        mask=(ct_arr>=e['start_ms']/1000)&(ct_arr<=e['stop_ms']/1000)
                        if mask.any():
                            segs.append((np.array(cx)[mask],np.array(cy)[mask],lbl))
                if segs: eoi_segments[ci]=segs

        binned_data = next((x for x in result if isinstance(x,dict) and 'bin_power_timeseries' in x), None)
        plot_trajectory_with_eois(str(out_path), pos_x_chunks, pos_y_chunks,
                                  eoi_segments, ppm=PPM, arena_shape='Circle',
                                  binned_data=binned_data)
        print(f"    saved", flush=True)
    except Exception as e:
        print(f"    [error] {e}"); traceback.print_exc()

print("\nPhase 2 complete.")

# ══════════════════════════════════════════════════════════════════════════════
# PHASE 3 — LFP background power maps
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("PHASE 3: LFP background power maps + ratios")
print("="*70)

animal_power = {}

for (exp, group, animal, animal_dir) in ANIMALS:
    if not animal_dir.exists(): continue
    sessions = get_no_sessions(animal_dir)
    if not sessions: continue
    print(f"\n  {animal} — {len(sessions)} sessions", flush=True)
    band_accum=defaultdict(lambda: np.zeros((2,8))); occ_accum=np.zeros((2,8)); n_sess=0

    for egf_path, pos_path in sessions:
        stem=egf_path.stem
        cache=OUT_DIR/'phase3'/f'{animal}_{stem}_polar.npz'
        cache.parent.mkdir(exist_ok=True)
        if cache.exists():
            c=np.load(cache,allow_pickle=True)
            for b in ['Delta','Theta','Beta','Low Gamma','High Gamma','Ripple','Fast Ripple']:
                if b in c: band_accum[b]+=c[b]
            if 'occ' in c: occ_accum+=c['occ']
            n_sess+=1; continue
        try:
            worker=BatchWorker(output_dir=str(OUT_DIR/'phase3'))
            result=initialize_fMap(worker,files=[str(pos_path),str(egf_path)],
                                   ppm=PPM,chunk_size=CHUNK_SIZE,
                                   window_type='hann',low_speed=0.0,high_speed=100.0)
            polar=next((x for x in result if isinstance(x,dict) and x.get('type')=='polar'),None)
            if polar is None:
                chunk_pows=result[4]; tracking=result[5]
                if not tracking: continue
                px=np.array([x for c in tracking[0] for x in c])
                py=np.array([y for c in tracking[1] for y in c])
                pt=np.array([t for c in tracking[2] for t in c]) if len(tracking)>2 else np.arange(len(px))/50.
                polar=compute_polar_binned_analysis(px,py,pt,50,
                       list(chunk_pows['Ripple']),CHUNK_SIZE,chunk_pows,result[3])
            sd={'occ':polar['bin_occupancy']}
            for b in polar['bands']:
                mp=np.nanmean(polar['bin_power_timeseries'][b],axis=2)
                band_accum[b]+=mp; sd[b]=mp
            occ_accum+=polar['bin_occupancy']
            np.savez(cache,**sd); n_sess+=1
            print(f"    {stem}: done",flush=True)
        except Exception as e:
            print(f"    [error] {stem}: {e}")

    if n_sess>0:
        animal_power[animal]={'group':group,'exp':exp,
            'bands':{b:band_accum[b]/n_sess for b in band_accum},
            'occ':occ_accum/n_sess}

print("\nGenerating Phase 3 figures...")
BANDS_PLOT=['Delta','Theta','Beta','Low Gamma','High Gamma','Ripple','Fast Ripple']
BAND_CMAPS={'Delta':'Purples','Theta':'Blues','Beta':'Greens','Low Gamma':'Oranges',
            'High Gamma':'YlOrRd','Ripple':'Reds','Fast Ripple':'RdPu'}

def grp_power_avg(group, band):
    maps=[d['bands'].get(band,np.zeros((2,8))) for a,d in animal_power.items() if d['group']==group]
    return np.nanmean(maps,axis=0) if maps else np.zeros((2,8))

# P3-1: Power maps per band
if animal_power:
    fig,axes=plt.subplots(len(BANDS_PLOT),4,figsize=(16,len(BANDS_PLOT)*3.2))
    fig.suptitle('Phase 3 — LFP Background Power Maps (group averages)\nPolar: 2 rings × 8 sectors',fontsize=11,fontweight='bold')
    for bi,band in enumerate(BANDS_PLOT):
        grp_maps={g:grp_power_avg(g,band) for g in GROUPS}
        vmax_b=max(np.nanmax(m) for m in grp_maps.values())
        for gi,grp in enumerate(GROUPS):
            lbl=GROUP_SHORT[grp] if bi==0 else ''
            draw_polar_map(axes[bi,gi],grp_maps[grp],lbl,
                           BAND_CMAPS.get(band,'hot'),0,vmax_b,show_values=False)
        axes[bi,0].text(-1.25,0,band,va='center',ha='right',fontsize=8,fontweight='bold',rotation=90)
    plt.tight_layout()
    fig.savefig(OUT_DIR/'phase3'/'p3_power_maps.png',dpi=110,bbox_inches='tight'); plt.close(fig)
    print("  p3_power_maps.png")

    # P3-2: Theta/Ripple ratio
    fig,axes=plt.subplots(1,4,figsize=(16,4))
    fig.suptitle('Phase 3 — Theta / Ripple Power Ratio (>1 = theta dominant)',fontsize=11,fontweight='bold')
    for gi,grp in enumerate(GROUPS):
        th=grp_power_avg(grp,'Theta'); rp=grp_power_avg(grp,'Ripple')
        ratio=np.where(rp>0,th/rp,np.nan)
        draw_polar_map(axes[gi],ratio,GROUP_SHORT[grp],'RdYlBu_r',show_values=False)
    plt.tight_layout()
    fig.savefig(OUT_DIR/'phase3'/'p3_theta_ripple_ratio.png',dpi=130,bbox_inches='tight'); plt.close(fig)
    print("  p3_theta_ripple_ratio.png")

    # P3-3: FR/Ripple ratio
    fig,axes=plt.subplots(1,4,figsize=(16,4))
    fig.suptitle('Phase 3 — Fast Ripple / Ripple Power Ratio (pathological burden spatial map)',fontsize=11,fontweight='bold')
    for gi,grp in enumerate(GROUPS):
        rp=grp_power_avg(grp,'Ripple'); fr=grp_power_avg(grp,'Fast Ripple')
        ratio=np.where(rp>0,fr/rp,np.nan)
        draw_polar_map(axes[gi],ratio,GROUP_SHORT[grp],'PuRd',show_values=False)
    plt.tight_layout()
    fig.savefig(OUT_DIR/'phase3'/'p3_fr_ripple_ratio.png',dpi=130,bbox_inches='tight'); plt.close(fig)
    print("  p3_fr_ripple_ratio.png")
else:
    print("  No Phase 3 data collected — skipping figures")

print("\nPhase 3 complete.")

# ══════════════════════════════════════════════════════════════════════════════
# MASTER HTML REPORT
# ══════════════════════════════════════════════════════════════════════════════
print("\nGenerating master HTML report...")

import base64
def img_b64(p):
    p=Path(p)
    if not p.exists(): return ''
    with open(p,'rb') as f: return base64.b64encode(f.read()).decode()

def fig_html(path,caption):
    b64=img_b64(path)
    if not b64: return f'<p><i>{caption} — not generated</i></p>'
    return (f'<div class="fig"><h3>{caption}</h3>'
            f'<img src="data:image/png;base64,{b64}" style="width:100%;max-width:1000px"></div>')

p2_figs=sorted((OUT_DIR/'phase2').glob('*.png'))
p2_html='\n'.join(fig_html(p,f'Phase 2 — {p.stem}') for p in p2_figs)

html=f"""<!DOCTYPE html><html><head><meta charset="UTF-8">
<title>Spatial HFO Analysis</title>
<style>
body{{font-family:Arial,sans-serif;max-width:1050px;margin:40px auto;background:#f8f9fa;color:#222}}
h1{{color:#1a237e}}h2{{color:#283593;border-bottom:2px solid #3949ab;padding-bottom:4px}}h3{{color:#424242}}
.fig{{background:white;border-radius:8px;padding:16px;margin:20px 0;box-shadow:0 2px 6px rgba(0,0,0,.1)}}
.info{{background:#e3f2fd;padding:10px;border-left:4px solid #2196f3;margin:12px 0}}
.badge{{display:inline-block;background:#3949ab;color:white;border-radius:4px;padding:2px 8px;font-size:12px}}
</style></head><body>
<h1>🗺️ Spatial HFO Analysis — All 3 Phases</h1>
<p><b>Status:</b> <span class="badge">BLINDED within experiment</span></p>
<p><b>Binning:</b> Polar 2 rings × 8 sectors = 16 bins | <b>Arena:</b> Circular, PPM={PPM}</p>
<p><b>Speed:</b> STLAR (central diff + 12pt smooth + bad-track removal)</p>
<p><b>Events:</b> 50,730 DL-TRUE from 432 sessions, 18 animals</p>

<h2>Phase 1 — HFO Event Density Maps</h2>
<div class="info">Events/min per polar bin, normalised by occupancy. Shows WHERE events occur.</div>
{fig_html(OUT_DIR/'phase1'/'p1_group_hfo_rates.png','P1-1 — Group-average LEC ripple (top) and fast ripple (bottom) rates')}
{fig_html(OUT_DIR/'phase1'/'p1_lec_rest_vs_active.png','P1-2 — LEC ripple: Rest vs Active states')}
{fig_html(OUT_DIR/'phase1'/'p1_fr_rest_vs_active.png','P1-3 — Fast ripple: Rest vs Active states')}
{fig_html(OUT_DIR/'phase1'/'p1_occupancy.png','P1-4 — Arena occupancy (% time per bin)')}
{fig_html(OUT_DIR/'phase1'/'p1_cooccurrence.png','P1-5 — Ripple/FR co-occurrence rate per bin')}
{fig_html(OUT_DIR/'phase1'/'p1_per_animal_apoe.png','P1-6 — Per-animal LEC ripple (APOE experiment)')}

<h2>Phase 2 — Trajectory + HFO Event Overlay</h2>
<div class="info">Animal path (grey) + LEC ripples (blue) + fast ripples (orange). Best session per animal.</div>
{p2_html or '<p><i>No trajectory figures found.</i></p>'}

<h2>Phase 3 — LFP Background Power Maps</h2>
<div class="info">Welch PSD in 7 bands mapped to polar bins. Independent of event detection.</div>
{fig_html(OUT_DIR/'phase3'/'p3_power_maps.png','P3-1 — LFP power maps per frequency band')}
{fig_html(OUT_DIR/'phase3'/'p3_theta_ripple_ratio.png','P3-2 — Theta/Ripple power ratio')}
{fig_html(OUT_DIR/'phase3'/'p3_fr_ripple_ratio.png','P3-3 — Fast Ripple/Ripple power ratio')}

<hr><p style="color:#888;font-size:11px">STLAR spatial pipeline · Circular arena · PPM={PPM}</p>
</body></html>"""

rp=OUT_DIR/'spatial_analysis_report.html'
rp.write_text(html,encoding='utf-8')
print(f"Master report: {rp}")
print("\n"+"="*70)
print("ALL 3 PHASES COMPLETE")
print("="*70)
print(f"  phase1/  — {len(list((OUT_DIR/'phase1').glob('*.png')))} figures")
print(f"  phase2/  — {len(list((OUT_DIR/'phase2').glob('*.png')))} trajectory plots")
print(f"  phase3/  — {len(list((OUT_DIR/'phase3').glob('*.png')))} figures")
print(f"  spatial_analysis_report.html")
