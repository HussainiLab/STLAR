# Study: all recordings, both bands, one command

```bash
python -m stlar study --settings lec-paper --list recordings.csv --root D:/data -o lec_results
```

This detects ripples **and** fast ripples in every listed recording, with the same cleaning and the same settings. Nothing is written beside the recordings. A stopped run continues when the same command is given again.

A 15-minute recording takes about 10 seconds and 1.5 GB of memory. `--jobs 2` analyses two at a time; use it only with memory to spare.

## The list

A CSV with one row per recording. Paths start from `--root`.

| Column | |
|---|---|
| `recording` (or `lfp_file`) | The .egf file. Needed |
| `animal` | Needed |
| `group` | Optional; copied into the results |
| `set_file`, `pos_file` | Optional; by default the files with the same name beside the recording |

Only listed recordings are used, so decide which to leave out before the run, in the list.

## What it does

1. Removes the zeros at the end, leaves out clipped samples with a margin, and subtracts steady mains hum.
2. Runs the Hilbert detector on the clean stretches, for each band.
3. Runs the [stand-out detector](STANDOUT_DETECTOR.md) on the same signal.
4. Marks each event as broadband or not, and adds the animal's speed at the event.

## Results

| File | |
|---|---|
| `events.csv` | Every event: start, stop and peak in seconds of the original recording, band, detector, broadband or not, speed |
| `recordings.csv` | Clean, rest and wake time of each recording |
| `animals.csv` | Events per minute of rest and of wake, one value per animal |
| `run.json` | All settings, versions, and a checksum of every input and result file |

To check that a repeat gave the same result, compare `result_sha256` in the two `run.json` files. Other versions of Python, NumPy or SciPy can change the last digits.

## Settings

`hfoGUI/studies/lec-paper.json` holds settings for the lateral entorhinal cortex (LEC): ripples 100-160 Hz, fast ripples 250-500 Hz, Hilbert at 4 SD with 6 peaks above 3 SD, rest below 3 cm/s. For another study, copy the file, change it and give its path to `--settings`. An output folder holds the results of one set of settings; another set is refused there.

## Limits

- 60-Hz mains and 16-bit Axona recordings at 4800 Hz are what the built-in settings were made for.
- Many fast-ripple candidates can be broadband. Report how many are; see the stand-out detector's guide.
- The command gives rates per animal. It does not compare groups.
