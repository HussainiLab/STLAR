# Labels for Detected Events (experimental)

```bash
python -m stlar label-events -f recording.egf --events results/recording_HIL.txt --band ripple -o labels
```

Gives every event found by any detector one label:

| Label | Meaning |
|---|---|
| `ripple` | A ripple (100-200 Hz), alone, on gamma, or together with spikes |
| `fast ripple` | A fast ripple (250-480 Hz) with a peak of its own, alone or on gamma |
| `both` | Both at once: two peaks |
| `broadband` | Neither: power raised over many frequencies, as spikes, muscle noise and movement do |

"Has a ripple?" and "has a fast ripple?" are separate questions, so an event that holds both counts for both.

## How it decides

1. It takes the spectrum of the 100 ms around the event (30 to 480 Hz) and divides it by quiet moments of the same recording.
2. It adds known events to quiet moments of that recording, at the size of your events: ripples, fast ripples, both, either one on gamma, ripples with spikes, spikes, and muscle noise. It learns the labels from those, so **you do not have to score anything**.
3. The limits let 5% of the added spikes and muscle noise pass each question.
4. A fast ripple must also rise above the lowest point between 180 Hz and its peak.

It prints how many of the known events it labelled right in your recording, and warns below 70%.

## Options

- `--band`: the band your events were detected in (`ripple` or `fast_ripple`). `--min-freq` and `--max-freq` change its edges, e.g. `--max-freq 160` in LEC.
- `--list`: a CSV with the columns `recording` and `events` (optional: `animal`, `set_file`) for many recordings.
- `--events`: a STLAR score file, or a CSV with `start_ms` and `stop_ms`.

Results: `labelled_events.csv` (one row per event, with a score for each question; above 0 means yes; an empty label means too close to a gap or an end), `label_summary.csv` (one row per recording) and `label_settings.json`.

## How well it works

**CA1 ripples marked by experts:** in six public mice from one laboratory, 95 to 100% of the 3,738 marked ripples were labelled `ripple`.

**Events added to the same recordings:** spikes and muscle noise were labelled `broadband` in 90 to 96%. An added ripple with a fast ripple was labelled `both` in 46 to 88%, and most often `ripple` otherwise.

## Limits

- **`both` and `fast ripple` are careful labels.** Weak fast ripples are missed, more so in noisy recordings. No recording with expert-marked fast ripples was available, so these two labels are tested on added events only.
- **It does not make a good detector better.** In the CA1 recordings nearly all Hilbert events were ripples already, and the agreement with the experts (F1) did not change. It helps where muscle or spikes are common.
- **`broadband` does not mean "not neural".** Many cells firing together look the same.
- **A `ripple` label does not prove a ripple.** It judges the shape only, and loud band noise can have the same shape. Compare your rates with those in matched noise (same spectrum and loudness) before you report them. `standout-batch` prints how many events noise alone gives by its own rule.
- Remove mains hum first. Recordings need 1,200 Hz or more.
