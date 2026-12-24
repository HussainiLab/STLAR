# The MNI HFO detector in STLAR

STLAR's `MNI` detector (`mni-batch`, the GUI MNI window and the MNI vote in consensus) implements the
published MNI detector:

* **Zelmann R, Mari F, Jacobs J, Zijlmans M, Dubeau F, Gotman J (2012).** A comparison between detectors of
  high frequency oscillations. *Clin Neurophysiol* 123:106-116. doi:10.1016/j.clinph.2011.06.006,
  PMC3782488 (https://pmc.ncbi.nlm.nih.gov/articles/PMC3782488/), Methods section 2.4 and Table 1.
* Its first two blocks are described in **Zelmann R, Mari F, Jacobs J, Zijlmans M, Chander R, Gotman J (2010).**
  Automatic detector of high frequency oscillations for human recordings with macroelectrodes.
  *Conf Proc IEEE EMBS* 2010:2329-2333, PMC3764051 (https://pmc.ncbi.nlm.nih.gov/articles/PMC3764051/),
  section II.D (equations 1-3).
* Reference implementation: RIPPLELAB `Functions/HFO/f_findHFOxMNI.m` (Navarrete et al. 2016, *PLoS One*
  11:e0158276), https://github.com/BSP-Uniandes/RIPPLELAB at commit `18a4244` (last change to the file
  `836d8f5`, 2020-06-30). Default values come from the GUI fields in `p_RippleLab.m`.

**Default thresholds.** STLAR's defaults are the paper's ROC-optimum thresholds, `baseline_percentile = 99.9`
and `chf_percentile = 90` (Z12 section 3.2, Table 3: "MNI 99.9/90per", sensitivity 97.6 +/- 10%, FPR 4.3 +/- 8%,
kappa 0.75, the best of the four detectors). The original configuration in Table 1 and RIPPLELAB's defaults,
99.9999 / 95, is markedly stricter; select it with `--baseline-percentile 99.9999 --chf-percentile 95`. All other
parameters follow Table 1.

**Citation note.** Earlier STLAR manuscript drafts cited Burnos et al. (2014) for the MNI detector. Burnos et al.
describe the *Zurich* (Hilbert/Stockwell) detector, not the MNI detector; cite Zelmann et al. (2012) (and 2010).

**Before 2026-12, STLAR's "MNI" was not this method.** It was a single global 95th percentile of 20-ms RMS
(50% overlap) on the band-passed signal, followed by STLAR's peak check (>= 4 peaks > 5 SD); its "baseline
window" setting was never used. That algorithm is kept, renamed honestly, as the **RMS-percentile detector**
(`rms_percentile_detect_events`; `mni-batch --mni-method percentile`; "RMS percentile (STLAR legacy)" in the GUI).
**Every STLAR MNI and consensus output produced before this change (including the STLAR-paper consensus runs)
used the RMS-percentile detector**; rerun with `--mni-method percentile` to reproduce them.

## Algorithm and parameters

Quotes are from Zelmann et al. 2012 (Z12) unless marked Z10 (2010 paper) or RL (RIPPLELAB, line numbers in
`f_findHFOxMNI.m` / `p_RippleLab.m`). "STLAR" names the parameter in `hfoGUI/core/detection_defaults.py`
(`MNI` dict) and in `mni_detect_events(..., method='published')`.

| Step | Published value | Source | STLAR |
|---|---|---|---|
| Band-pass | 80-450 Hz, "FIR equirriple filter (fStop1 = 70 Hz; fPass1 = 80 Hz; fPass2 = 450 Hz; fStop2 = 460 Hz; stopband attenuation = -60 dB) ... filtered forward and backwards to obtain zero-phase" | Z12 2.4.1, Table 1; Z10 II.D | Parks-McClellan (`scipy.signal.remez`) equiripple FIR, 10 Hz transition bands (`band_transition_hz`), >= 60 dB stop band (`stopband_attenuation_db`), applied forward and backward. Band = the user's `min_freq`/`max_freq` (STLAR bands, e.g. 100-160 / 250-500 Hz). |
| Baseline segments | "divided into segments of 125 ms with 50% overlap" | Z12 2.4.2, Table 1; RL `p_RippleLab.m` 2676 (`125` ms), 2685 (shift `0.5`) | `baseline_segment_s=0.125`, `baseline_overlap=0.5` |
| Wavelet entropy (WE) | "WE was applied to the autocorrelation of the filtered signal ... normalized wavelet power of the autocorrelation ... A complex Morlet wavelet". Z10 eq. 1-3: `W_n(a,b)` from the autocorrelation `r_n(t)`, t = 0..L; `P_n(a,b) = W_n(a,b)/sum_a W_n(a,b)`; `WE_n(b) = -sum_a P_n log P_n`; `WE_max = log(#a)` ("for a white noise signal, there will be similar contributions at all scales") | Z12 2.4.2; Z10 II.D | `mni_segment_wavelet_entropy`: one-sided autocorrelation (lags 0..L-1) of each filtered segment, normalised by segment energy; Gabor (complex Morlet) transform at `min_freq`..`max_freq` in 5 Hz steps (`wavelet_step_hz`) with a Gaussian SD of 3 cycles (`wavelet_cycles`) as in RL `f_GaborTransformWait` (RL lines 97-98, 139-141); returns `min_b WE_n(b) / log(#a)`. |
| Baseline rule | "a segment was considered as baseline (i.e. no oscillation present) when the minimum WE was larger than the threshold obtained from training (0.67 WE_max). Consecutive or overlapping segments were joined." | Z12 2.4.2, Table 1; RL 2694 (`0.67`) | `wavelet_entropy_threshold=0.67`; baseline if normalised min WE > 0.67 |
| Enough baseline? | "at least 5 s/min" of baseline; otherwise the channel is a continuous-high-frequency (CHF) channel | Z12 2.4.3-2.4.4, Fig. 2; RL 166-172, 2703 (`5` s/min) | `min_baseline_s_per_min=5`, evaluated over the whole recording (as RL line 166) |
| Energy | "the moving average of the root mean square amplitude of the filtered signal"; window 10 ms (baseline channels) / 5 ms and "window size long" 10 ms (CHF channels) | Z12 2.4.3, Table 1; Z10 III ("short RMS window = 10ms") | Baseline mode: centred moving RMS, `rms_window_s=0.010`. CHF mode: 5-ms moving RMS (`chf_rms_window_s`) smoothed by a 10-ms moving average (`chf_smoothing_s`) - our reading of Table 1, see Deviations. |
| Threshold, baseline channels | "empirical cumulative distribution function of each 10 s baseline segment (or the entire baseline if shorter than 10 s), modeling the distribution with a gamma function, and returning the value at the 99.9999 percentile". Epochs: "the EEG is divided in segments where [N] seconds of baseline are found ... the energy threshold of the epoch is unique" (Z10 uses 2 s; Z12 10 s) | Z12 2.4.3, Table 1; Z10 II.D; RL 2616 (`10` s), 2666 (`99.9999`) | `baseline_epoch_s=10`, `baseline_percentile=99.9999`; gamma fitted by maximum likelihood with location 0 (`scipy.stats.gamma.fit(floc=0)`, as MATLAB `gamfit`); threshold = `gamma.ppf(0.999999)` |
| Threshold, CHF channels | "computed from the complete 1 min band-passed EEG as the 95 percentile of the cumulative distribution function (modeled with a gamma function) ... events with the highest energy ... are first detected and removed for the following iterations ... continues until no more HFOs are detected ... the detector was run again for that threshold" | Z12 2.4.4, Table 1; RL 306-363, 2626 (`60` s), 2636 (`95`) | `chf_epoch_s=60`, `chf_percentile=95`; iterate per 60-s epoch, final threshold = the last one that still detected events (RL lines 324-360) |
| Minimum duration | "Segments with energy above threshold during more than 10 ms were considered HFOs" | Z12 2.4.3-2.4.4, Table 1; RL 195, 2646 (`10` ms) | `min_duration_s=0.010` (strictly longer than) |
| Merge | "Events less than 10 ms apart were considered as a single event" | Z12 2.4.3, Table 1; RL 217-249, 2656 (`10` ms) | `merge_gap_s=0.010` (gap strictly less than) |
| Oscillation-count criterion | none: "the MNI detector aims to detect as many events as possible, even if a large number of false detections take place" | Z12 2.4 | No peak check by default. STLAR's peak check (`required_peaks`, `peak_threshold_sd`) is available as an explicit opt-in extension (`mni-batch --peak-validation`). |

`mni_detect_events(..., return_info=True)` (and the `mni-batch` settings JSON, key `mni_info`) report the mode
used (`baseline` or `continuous_hf`), baseline seconds per minute, the effective band and every epoch threshold,
so the fallback is never silent.

## Deviations and interpretations (state these in Methods)

1. **Band.** The published band is 80-450 Hz on data sampled at 2 kHz. STLAR passes the user's band. With no
   `--max-freq`, the upper edge is min(500 Hz, 99% of Nyquist), the same automatic edge as STE and consensus. When
   the upper edge plus the 10 Hz transition reaches Nyquist, the upper stop band is dropped (pass band runs to
   Nyquist); explicit bands at or above Nyquist raise `ValueError`.
2. **Filter design.** The published filter is equiripple; STLAR designs one with `scipy.signal.remez` using the
   Kaiser-formula length for a 60 dB, 10 Hz-transition filter. If that design does not reach 60 dB, a Kaiser-window
   FIR with the same edges is used instead (`info['filter']['design']` says which). Both are run forward and backward.
3. **Wavelet entropy reduction.** We follow the papers: minimum over translations of the per-translation WE,
   compared with `0.67 * log(#scales)`. RIPPLELAB instead averages the wavelet power over time, compares with a
   `WE_max` simulated from non-zero-mean uniform noise, and marks a segment as baseline when its WE is *below*
   0.67 WE_max (RL lines 104-149). That inverts the published rule (baseline = no oscillation = high entropy), so
   we do not copy it. Number of scales and the 3-cycle Gabor width are not given in the papers; we use
   RIPPLELAB's (5 Hz steps, 3 cycles).
4. **Energy window.** RIPPLELAB uses a 2-ms RMS window for both blocks (RL lines 70-78); we use the published
   10 ms (baseline) and 5 ms + 10 ms smoothing (CHF). Table 1's "window size long" for CHF channels is not
   explained in the text; applying it as a moving average of the 5-ms RMS is our interpretation.
5. **Epochs and thresholds, baseline channels.** We apply the Z10 epoch rule with the Z12 value: the recording is
   cut into consecutive epochs that each contain 10 s of detected baseline; each epoch's threshold is the gamma
   99.9999th percentile of the energy over the baseline samples inside it. A trailing stretch with < 10 s of
   baseline joins the last epoch; with < 10 s of baseline in total there is one epoch (the whole recording and all
   its baseline). RIPPLELAB starts 10-s windows at each baseline run and leaves every other sample with a zero
   threshold (RL lines 271-302), which flags all non-baseline time; we do not copy that. RIPPLELAB returns the
   largest observed energy whose fitted CDF is <= the percentile (RL lines 297-301) rather than the gamma quantile;
   we return the quantile, as the paper states.
6. **CHF iteration.** RIPPLELAB sorts the energy before searching for supra-threshold runs (RL lines 321-354), which
   destroys the time order the 10-ms duration rule needs; we keep time order and exclude removed events from the
   next fit. A trailing partial minute joins the previous 60-s epoch; RIPPLELAB drops it with a zero threshold.
   Iterations are capped at `chf_max_iterations` (default 1000; reported in `info`).
7. **Sufficient baseline** is judged on the whole recording, as RIPPLELAB does; the papers analysed 1-min sections.
8. **Post-processing.** `mni-batch` (like every STLAR batch command) merges events closer than 25 ms when saving.

9. **Flat stretches (STLAR safeguard).** Zeroed, railed or disconnected stretches leave only filter residue, whose
   entropy looks like noise, so they would be accepted as baseline and raise the threshold. A 125-ms segment is
   excluded from baseline, from the no-baseline fit and from the minutes used for the 5 s/min rule if its band RMS is
   below 1% of the median live segment, or if the raw signal is constant there and for the filter length on either
   side. The excluded time is reported as `mni_info.flat_s`. Counts for recordings with such stretches differ
   slightly from commits 7c78d9a to d3d14b0.
10. **Failed gamma fit (STLAR safeguard).** Nearly constant energy, e.g. railed data, has no maximum-likelihood fit.
   The gamma distribution with the same mean and variance is used instead, with a warning, and the epoch records
   `threshold_fallback`.

**Valid ranges:** percentiles strictly between 0 and 100; entropy threshold 0 to 1; baseline seconds per minute >= 0.

## Results differ from the RMS-percentile detector

The RMS-percentile detector flags the top 5% of 20-ms RMS windows in every recording regardless of content, then
removes candidates without >= 4 peaks > 5 SD. The published detector sets its threshold from detected
background. Synthetic comparison (4.8 kHz, 5 min of 1/f LFP + 8 Hz theta + white noise, 99 Hann-windowed bursts at
2/3/4/6/8 x the band RMS, generated as in `tests/test_detector_accuracy.py`; seeds 21 for the bursts, 5 for
background only, 6 for the continuous oscillation):

| Recording | Band | MNI, original 99.9999 / 95 | MNI, STLAR default (baseline 99.9) | RMS percentile (95) |
|---|---|---|---|---|
| bursts, 130 Hz / 60 ms | 100-160 Hz | 31/99 found (0, 0, 1, 11, 19 by amplitude), 0 false | 64/99, 0 false | 65/99 (0, 7, 19, 20, 19), 0 false |
| bursts, 350 Hz / 25 ms | 250-500 Hz | 43/99 (0, 0, 4, 20, 19), 0 false | 69/99, 0 false | 66/99 (0, 7, 20, 20, 19), 0 false |
| background only, 5 min | 100-160 / 250-500 Hz | 0 / 0 events | - | 1 / 0 events |
| continuous 125 Hz oscillation + 6 bursts, 2 min | 100-160 Hz | `continuous_hf` mode: 6/6 found, 37 false | - | 6/6, 0 false |

So with the original 99.9999th-percentile threshold the MNI detector is markedly more conservative than the
RMS-percentile detector for events below ~6x the band RMS (with the baseline percentile at 99.9, the baseline value of
the paper's ROC-optimal setting 99.9 / 90, it matches the RMS-percentile detector on this signal), and in recordings
without baseline it is permissive, as its authors
state ("aims to detect as many events as possible"). The RMS-percentile detector's peak check is what removes its
false detections in the continuous-oscillation case. Re-validate detector choices against scored events before
comparing rates across the two methods. Known-answer unit tests: `tests/test_mni_published.py`.

Runtime: the wavelet-entropy baseline step dominates, ~0.4 s (100-160 Hz) to ~2 s (80-500 Hz) per minute of
4.8-kHz data, versus ~0.05 s/min for the RMS-percentile detector.

PyWavelets is not used: the Gabor/complex Morlet transform is computed with NumPy/SciPy FFTs (as RIPPLELAB's
`f_GaborTransformWait`), so no new dependency was added.
