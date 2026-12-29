# Stand-out Detector (experimental)

```bash
python -m stlar standout-batch -f recording.egf --preset fast-ripple -o results
```

It answers three questions that Hilbert, STE, MNI and consensus do not:

1. **Does the event stand out from its surroundings?** The peak of the band envelope is compared with the 150 to 250 ms around it. A stretch of louder background does not count.
2. **Is it narrow in frequency?** An oscillation raises the power of its own band. Muscle noise, spikes and movement raise the power above the band too. Such broadband events are dropped; `--keep-broadband` saves them, marked in the column `Broadband:`.
3. **How many events would noise give?** The same rule is run on noise with the spectrum and the loud and quiet stretches of your recording. The number per minute is printed and saved in the settings file.

Scores are saved as `<recording>_SO.txt`.

## Presets

| Preset | Band | Peak over surroundings | Compared with the band | Needs |
|---|---|---|---|---|
| `lec-ripple` | 100-160 Hz | 3.7 | 250-500 Hz | 1,025 Hz |
| `ca1-ripple` | 100-250 Hz | 4.5 | 300-550 Hz | 1,128 Hz |
| `fast-ripple` | 250-500 Hz | 2.2 | 560-800 Hz | 1,640 Hz |

The bands are fixed, because the limits were tested for these bands only.

## How the limits were set

- **Stand-out:** set so that noise gives at most 10% as many events. For `ca1-ripple`, by agreement with expert scores in four public mice.
- **Shape:** single spikes, bursts of 3 to 6 spikes, muscle noise and oscillations were added to the recordings. The limit is set to separate them. In the four public mice, 92% of the expert's ripples pass and 99% of the added artifacts do not.

## Limits

- **Broadband does not mean "not neural".** Many cells firing together also give a broadband burst. One channel cannot tell them from muscle. Use a second, distant channel, a muscle electrode or video.
- **Mains hum hides events.** The command warns if harmonics of 50 or 60 Hz reach into the band; remove them before detection.
- **Passing does not prove a ripple.** Loud band noise that happens to be narrow passes too; that is why the noise count matters.
- Many fast-ripple candidates of any detector can be broadband. If you see the warning, look at the events before using any rate.
- For CA1 ripples the event network agreed better with the expert (F1 0.74 against 0.68).
