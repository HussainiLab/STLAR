# Trained networks that come with STLAR

## `ca1-ripple` (experimental)

Ripples in the CA1 pyramidal layer of mice. Use:

```bash
python -m stlar events-batch -f recording.egf --model ca1-ripple -o results
```

**Training data.** Four recordings of four mice, 3,069 sharp-wave ripples marked by one expert, by the laboratory of Liset M. de la Prida (Instituto Cajal, CSIC). License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

| Recording | Source |
|---|---|
| Amigo2_2019-07-11_11-57-07 | https://doi.org/10.6084/m9.figshare.16847521.v2 |
| Som2_2019-07-24_12-01-49 | https://doi.org/10.6084/m9.figshare.16856137.v2 |
| Dlx1_2021-02-12_12-46-54 | https://doi.org/10.6084/m9.figshare.14959449.v4 |
| Thy7_2020-11-11_16-05-00 | https://doi.org/10.6084/m9.figshare.14960085.v1 |

**Changes made.** One channel of each recording was used, resampled to 1,250 Hz. The network was trained on these signals and marks, and on noise made from them. The recordings themselves are not part of STLAR. Their authors have not reviewed or endorsed this network.

**Please cite**, besides STLAR, when you use this network:

- Navas-Olive A, Rubio A, Abbaspoor S, Hoffman KL, de la Prida LM (2024). A machine learning toolbox for the analysis of sharp-wave ripples reveals common waveform features across species. *Communications Biology* 7. https://doi.org/10.1038/s42003-024-05871-w
- The four recordings above.

Their own toolbox, with several ripple networks: https://github.com/PridaLab/rippl-AI

**Limits.** Tested on each mouse with a network trained on the other three: F1 0.75, against 0.70 for a tuned size threshold and 0.59 to 0.65 for Hilbert, STE, MNI and consensus at their default settings. The network here was then trained on all four, so testing it on these recordings again is not an independent test. In a second test, a network of the same kind trained on two of the mice was compared with rippl-AI v1.0 (trained by its authors on the same two) on mice left out: mean F1 0.76 against 0.65 for its best model, on three mice. The tuned size threshold reached 0.73 there, and on four mice (0.75 against 0.77) the network was not shown to be better than it. The shipped network reached 0.80 and 0.82 on two further recordings (Figshare 20072252 and 20347986). On the labelled windows of 11 mice of another laboratory (RippleNet, Hagen et al. 2021) its F1 was 0.71 at the stored threshold, the same as for the size threshold (0.72); it found 63% of the ripples, and only 4% in the mouse with the weakest ripples. **Set `--threshold` on some scored events of your own recordings;** with the best threshold for each mouse it reached 0.84. Set it again for each brain region. It was not made for fast ripples.
