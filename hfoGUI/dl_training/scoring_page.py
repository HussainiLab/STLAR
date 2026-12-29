"""Blind scoring page (command: scoring-page): one HTML file that shows single events and asks Real / Unsure / Not real.

Events are drawn by their size only, equally from each size range and each animal, so that no detector (nor the network)
chooses what is scored. Bursts from noise with the spectrum and the loud and quiet
stretches of the recording are hidden among them: they show how often the scorer
calls noise real. The part to judge is highlighted, by the same rule for real recordings and for noise. The page holds no
animal, file, size or detector name; the key is written to a separate file.
"""
import base64
import json

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, fftconvolve, hilbert, sosfiltfilt

from ..batch_status import InputError
from .event_signal import runs, size_z, spread, valid_samples

SIZE_RANGES = (3.5, 4.3, 5.2, 6.2, 7.5, 9.5, np.inf)
HALF_S = 0.1
MAP_TOP = 8.                                                         # red = this many times the usual amplitude


def _b64(a):
    return base64.b64encode(a.tobytes()).decode()


def _resample(v, n):
    return np.interp(np.linspace(0, len(v) - 1, n), np.arange(len(v)), v)


def _map(x, c, fs):
    """Wavelet amplitude, 30 frequencies (60-560 Hz) x 60 time bins, in the 200 ms around sample c."""
    h, pad = int(HALF_S * fs), int(.15 * fs)
    s, rows, t = x[c - h - pad:c + h + pad], [], np.arange(-pad, pad + 1) / fs
    for f in np.geomspace(60, 560, 30):
        sd = 6 / (2 * np.pi * f)
        w = np.exp(2j * np.pi * f * t - t ** 2 / (2 * sd ** 2))
        m = np.abs(fftconvolve(s, w / np.abs(w).sum(), 'same'))[pad:-pad]
        rows.append([q.mean() for q in np.array_split(m, 60)])
    return np.array(rows) + 1e-12


def _usual_map(x, ok, fs, rng, n=60):
    """Median amplitude per frequency over random stretches of the recording. The colours of every picture are relative to
    it. Scaled within each picture instead, every trace would show a red spot, noise as well."""
    edge, out = int(.3 * fs), []
    for c in rng.integers(edge, len(x) - edge, 20 * n):
        if ok[c - edge:c + edge].all():
            out.append(_map(x, int(c), fs))
            if len(out) == n:
                break
    return np.median(np.concatenate(out, 1), 1, keepdims=True) if out else None


def _picture(x, bandpassed, c, fs, band, usual):
    """Signal, band signal (in spreads of the recording) and a frequency map of the 200 ms around sample c."""
    h, pad = int(HALF_S * fs), int(.15 * fs)
    s = x[c - h - pad:c + h + pad]
    lp = min(500. if band == 'ripple' else 1000., .45 * fs)
    raw = sosfiltfilt(butter(4, lp, fs=fs, output='sos'), s)[pad:-pad]
    raw = _resample(raw - raw.mean(), 480)
    b = _resample(bandpassed[c - h:c + h], 960)
    m = np.clip(np.log(_map(x, c, fs) / usual) / np.log(MAP_TOP), 0, 1) * 255
    top = max(np.abs(b).max(), 1e-9)
    return {'r': _b64((raw / max(np.abs(raw).max(), 1e-9) * 32000).astype('<i2')), 'm': round(float(top), 2),
            'f': _b64((b / top * 127).astype('i1')), 'w': _b64(m.astype('u1'))}


def _region(z, c, fs):
    """Start and stop (samples) of the part to judge: around the peak while above half its size, 5 ms more on each side, 30-160 ms."""
    a = b = c
    while a > 0 and z[a - 1] >= z[c] / 2:
        a -= 1
    while b < len(z) - 1 and z[b + 1] >= z[c] / 2:
        b += 1
    a, b = max(a, c - int(.075 * fs)) - .005 * fs, min(b, c + int(.075 * fs)) + .005 * fs
    more = max(.03 * fs - (b - a), 0) / 2
    return a - more, b + more


def candidates(x, fs, det_hz, band, per_range, rng):
    """Random events from every size range of one recording: dicts with range, start, stop, size and the picture."""
    x = np.asarray(x, float)
    ok = valid_samples(x, fs)
    x = np.where(ok, x - np.median(x[ok]), 0)
    z = size_z(x, fs, *det_hz)
    show = (90., 250.) if band == 'ripple' else det_hz
    bp = sosfiltfilt(butter(4, show, 'band', fs=fs, output='sos'), x)
    bp = bp / spread(bp[ok])
    u = runs(z >= SIZE_RANGES[0] / 2)
    d = (u[:, 1] - u[:, 0]) / fs
    u = u[(d >= .004) & (d < .25)]
    pk = np.array([a + int(np.argmax(z[a:b])) for a, b in u], int)
    edge, out, usual = int(.3 * fs), [], _usual_map(x, ok, fs, rng)
    if usual is None:
        return out
    for q in range(len(SIZE_RANGES) - 1):
        k = np.flatnonzero((z[pk] >= SIZE_RANGES[q]) & (z[pk] < SIZE_RANGES[q + 1]))
        n = 0
        for i in rng.permutation(k):
            if n == per_range:
                break
            c = int(pk[i])
            if c < edge or c > len(x) - edge or not ok[c - edge:c + edge].all():
                continue
            a, b = _region(z, c, fs)
            shown = int(round((a + b) / 2))                           # the highlighted part is in the middle of the picture
            pic = _picture(x, bp, shown, fs, band, usual)
            pic['g'] = [round(float((v - shown) / (2 * HALF_S * fs) + .5), 4) for v in (a, b)]
            out.append({'range': q, 'start_ms': u[i, 0] / fs * 1000, 'stop_ms': u[i, 1] / fs * 1000, 'size': float(z[c]),
                        'picture': pic})
            n += 1
    return out


def noise_like(x, fs, det_hz, rng, seconds=300, slow_s=.25):
    """Noise that is loud and quiet when the recording is: it has bursts, but none is an event.

    Phases are shuffled, which keeps the spectrum but spreads the loudness evenly. The part from the event band up is then
    multiplied by the recording's own slow loudness (band envelope smoothed with an SD of 250 ms). Evenly loud noise is too easy
    a control, because it has almost no large bursts.
    """
    x = np.asarray(x, float)
    x = x[valid_samples(x, fs)][:int(seconds * fs)]
    x = x - np.linspace(x[0], x[-1], len(x))                         # no jump where the end meets the start
    f = np.fft.rfft(x)
    n = np.fft.irfft(np.abs(f) * np.exp(2j * np.pi * rng.random(len(f))), len(x))
    env = lambda v: np.abs(hilbert(sosfiltfilt(butter(4, det_hz, 'band', fs=fs, output='sos'), v)))
    high = sosfiltfilt(butter(4, .7 * det_hz[0], 'high', fs=fs, output='sos'), n)
    return n - high + high * gaussian_filter1d(env(x), slow_s * fs) / env(n).mean()


def choose(pool, n, repeats, rng):
    """n different events, spread evenly over size ranges and animals, plus repeats placed far from their first showing."""
    left = {}
    for i in rng.permutation(len(pool)):
        left.setdefault((pool[i]['range'], pool[i]['animal']), []).append(int(i))
    animals, ranges = sorted({k[1] for k in left}), sorted({k[0] for k in left})
    used_a, used_r, pick = dict.fromkeys(animals, 0), dict.fromkeys(ranges, 0), []
    while len(pick) < n and left:
        k = min(left, key=lambda k: (used_r[k[0]], used_a[k[1]], rng.random()))
        pick.append(left[k].pop())
        used_r[k[0]] += 1
        used_a[k[1]] += 1
        if not left[k]:
            del left[k]
    if not pick:
        raise InputError('no events found to score in these recordings')
    repeats = min(repeats, len(pick) // 2)
    first = list(rng.permutation(pick))
    # repeats come from the first half and are shown in the second half
    again = list(rng.permutation(first[:len(first) // 2])[:repeats])
    order = [(i, False) for i in first]
    for i in again:
        order.insert(int(rng.integers(max(len(first) * 3 // 4, 1), len(order) + 1)), (i, True))
    return order


def write_page(pool, n, repeats, band, det_hz, page_path, key_path, seed=0, noise=()):
    for p in (page_path, key_path):
        if p.exists():
            raise FileExistsError(f'Output already exists: {p}')
    rng = np.random.default_rng(seed)
    order = choose(pool, n, repeats, rng)
    pool = list(pool) + list(noise)
    for i in range(len(pool) - len(noise), len(pool)):               # noise bursts at random places
        order.insert(int(rng.integers(len(order) + 1)), (i, False))
    ids, letters = [], list('abcdefghjkmnpqrstuvwxyz23456789')
    while len(ids) < len(order):
        s = ''.join(rng.choice(letters, 6))
        if s not in ids:
            ids.append(s)
    first, key, items = {}, [], []
    for (i, rep), s in zip(order, ids):
        c = pool[i]
        key.append({'id': s, 'recording': c['recording'], 'animal': c['animal'], 'start_ms': round(c['start_ms'], 3),
                    'stop_ms': round(c['stop_ms'], 3), 'size': round(c['size'], 2), 'noise': int(c.get('noise', 0)), 'repeat_of': first[i] if rep else ''})
        first.setdefault(i, s)
        items.append({'i': s, **c['picture']})
    pd.DataFrame(key).to_csv(key_path, index=False)
    name = band.replace('_', ' ')
    lo, hi = det_hz
    html = _PAGE.replace('__NAME__', name).replace('__SHOW__', '90 to 250' if band == 'ripple' else f'{lo:g} to {hi:g}') \
        .replace('__LO__', f'{lo:g}').replace('__HI__', f'{hi:g}').replace('__KEY__', 'stlar-' + ids[0] + ids[-1]) \
        .replace('__ITEMS__', json.dumps(items))
    page_path.write_text(html, encoding='utf-8')
    return pd.DataFrame(key)


_PAGE = r'''<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>STLAR: __NAME__ scoring</title><style>
:root{color-scheme:dark;--bg:#0b1433;--field:#121e49;--ink:#f3f6ff;--dim:#b3bfe4;--line:#33427a;--cy:#4fc1c6;--ye:#f7e463}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,sans-serif}
main{max-width:560px;margin:auto;padding:16px}h1{font-size:28px;line-height:1.1;margin:0}h2{font-size:20px;margin:8px 0}
button{font:600 17px system-ui,sans-serif;color:var(--ink);background:var(--field);border:1px solid var(--line);border-radius:12px;min-height:48px;padding:8px 14px;cursor:pointer}
button:focus-visible{outline:3px solid var(--ye)}canvas{display:block;width:100%}[hidden]{display:none!important}
.go{width:100%;background:var(--cy);color:#06202a;margin:8px 0}.top,.pl{display:flex;justify-content:space-between;align-items:center}.pl{font-size:13px;color:var(--dim)}
#c1,#c2{height:clamp(90px,17vh,150px)}#c3{height:clamp(76px,14vh,124px)}.ans{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;padding:12px 0}
.ans button{min-height:60px}#no{background:#6a2a2b}#yes{background:#17535a}.on{outline:3px solid var(--ye)}textarea{width:100%;height:120px}</style></head><body><main>
<section id="home"><h1>Is there a real __NAME__?</h1>
<p>One short trace at a time. Judge only the <b>bright part</b> between the yellow lines. Ignore the dimmed sides, even if you see a __NAME__ there.</p>
<p><b>Real:</b> at least 3 or 4 even waves that grow and fade, clearly above the shaded background, with a separate yellow or red spot on the map.<br>
<b>Not real:</b> one sharp spike with a brief wobble, or a stretch that looks like everything around it.<br>
<b>Unsure:</b> whenever you would be guessing.</p><p>Map colors: dark = usual for this recording, yellow = about 5 times, red = 8 times or more.</p>
<button class="go" id="start"></button><button class="go" id="save">Save answers (CSV)</button><p id="msg" role="status"></p><textarea id="csv" hidden readonly aria-label="Answers as CSV"></textarea></section>
<section id="score" hidden><div class="top"><button id="stop">Pause</button><span id="count"></span><button id="back">Back</button></div><h2>__NAME__ in the bright part?</h2>
<div class="pl"><span>Signal</span><span>200 ms wide</span></div><canvas id="c1"></canvas><div class="pl"><span>Filtered __SHOW__ Hz</span><span>shaded = usual background</span></div><canvas id="c2"></canvas>
<div class="pl"><span>Frequency map, 60 to 560 Hz</span><span>dashed: __LO__ to __HI__</span></div><canvas id="c3"></canvas>
<div class="ans"><button id="no">Not real</button><button id="un">Unsure</button><button id="yes">Real</button></div></section></main><script>
{const $=i=>document.getElementById(i),ITEMS=__ITEMS__,KEY='__KEY__',NAMES=['Not real','Real','Unsure'];let A={},k=0;
try{A=JSON.parse(localStorage.getItem(KEY)||'{}')}catch(e){}
const keep=()=>{try{localStorage.setItem(KEY,JSON.stringify(A))}catch(e){$('msg').textContent='This browser does not keep answers. Save them before closing the page.'}};
const dec=(s,T)=>new T(Uint8Array.from(atob(s),c=>c.charCodeAt(0)).buffer);
const ctx=c=>{const r=devicePixelRatio||1,w=c.clientWidth,h=c.clientHeight;c.width=w*r;c.height=h*r;const g=c.getContext('2d');g.scale(r,r);g.fillStyle='#121e49';g.fillRect(0,0,w,h);return[g,w,h]};
const line=(g,y,w,h,m,col)=>{g.strokeStyle=col;g.lineWidth=1.6;g.beginPath();y.forEach((v,i)=>g.lineTo(i/(y.length-1)*w,h/2-v/m*(h/2-5)));g.stroke()};
const mark=(g,w,h,q)=>{const[a,b]=q.map(v=>v*w);g.setLineDash([]);g.fillStyle='rgba(11,20,51,.6)';g.fillRect(0,0,a,h);g.fillRect(b,0,w-b,h);g.fillStyle='#f7e463';g.fillRect(a-1,0,2,h);g.fillRect(b-1,0,2,h);g.fillRect(a,0,b-a,4)};
const ST=[[18,30,73],[59,79,216],[79,193,198],[247,228,99],[240,72,44]],col=v=>{const x=v/255*4,i=Math.min(3,x|0);return ST[i].map((a,j)=>a+(ST[i+1][j]-a)*(x-i))};
const draw=()=>{const t=ITEMS[k];if(!t||$('score').hidden)return;let[g,w,h]=ctx($('c1'));line(g,Array.from(dec(t.r,Int16Array)),w,h,32000,'#f3f6ff');mark(g,w,h,t.g);
[g,w,h]=ctx($('c2'));const m=Math.max(t.m,8),b=2/m*(h/2-5);g.fillStyle='#2b3a78';g.fillRect(0,h/2-b,w,2*b);line(g,Array.from(dec(t.f,Int8Array),v=>v/127*t.m),w,h,m,'#4fc1c6');mark(g,w,h,t.g);
[g,w,h]=ctx($('c3'));const u=dec(t.w,Uint8Array),o=document.createElement('canvas');o.width=60;o.height=30;const x=o.getContext('2d'),im=x.createImageData(60,30);for(let a=0;a<30;a++)for(let c=0;c<60;c++)im.data.set([...col(u[a*60+c]),255],((29-a)*60+c)*4);x.putImageData(im,0,0);g.drawImage(o,0,0,w,h);
g.strokeStyle='#fff';g.setLineDash([5,4]);for(const v of[__LO__,__HI__]){const y=h-(Math.log(v/60)/Math.log(560/60)*29+.5)/30*h;g.beginPath();g.moveTo(0,y);g.lineTo(w,y);g.stroke()}mark(g,w,h,t.g)};
const done=()=>ITEMS.filter(t=>t.i in A).length;
const home=()=>{$('score').hidden=true;$('home').hidden=false;const n=done();$('start').textContent=n>=ITEMS.length?'All scored: look again':n?'Continue':'Start';$('msg').textContent=n+' of '+ITEMS.length+' scored'};
const show=()=>{$('count').textContent=(k+1)+' of '+ITEMS.length;['no','yes','un'].forEach((b,v)=>$(b).classList.toggle('on',A[ITEMS[k].i]===v));draw()};
const answer=v=>{A[ITEMS[k].i]=v;keep();if(++k<ITEMS.length)show();else{k=0;home()}};
$('start').onclick=()=>{k=Math.max(0,ITEMS.findIndex(t=>!(t.i in A)));$('home').hidden=true;$('score').hidden=false;show()};
$('no').onclick=()=>answer(0);$('yes').onclick=()=>answer(1);$('un').onclick=()=>answer(2);$('stop').onclick=home;$('back').onclick=()=>{if(k){k--;show()}};
$('save').onclick=()=>{const t='id,answer\n'+ITEMS.filter(q=>q.i in A).map(q=>q.i+','+NAMES[A[q.i]]).join('\n')+'\n',a=document.createElement('a');$('csv').hidden=false;$('csv').value=t;a.href=URL.createObjectURL(new Blob([t],{type:'text/csv'}));a.download='answers.csv';a.click();$('msg').textContent=done()+' answers written to answers.csv (also shown here to copy)'};
addEventListener('keydown',e=>{if($('score').hidden)return;const m={'1':0,'2':2,'3':1};if(e.key in m)answer(m[e.key]);if(e.key==='ArrowLeft')$('back').click()});addEventListener('resize',draw);home()}
</script></body></html>
'''
