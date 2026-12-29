# Event Network (experimental)

A small network that learns to mark ripples or fast ripples the way you score them, and a test that tells you whether it is worth using. The older deep-learning route (`prepare-dl`, `train-dl`, `export-dl`, `dl-batch`) still works as before.

## What is different

| | `train-dl` models | Event network |
|---|---|---|
| Answer | One per 100-ms window | One per sample, so events have their own start and stop |
| Size of the event | Removed (each window is z-scored) | Kept (scaled by the whole recording) |
| Threshold | You choose | Chosen on animals the network has not seen |
| Comparison with other detectors | None | Always, on animals left out of the training |

## 1. Score events

Make a list of recordings, `recordings.csv`, with the columns `recording` and `animal`. Then:

```bash
python -m stlar scoring-page --list recordings.csv --band fast_ripple -n 150 -o scoring
```

Open `scoring/scoring_page.html` in a browser, on a computer or phone. Answers stay in that browser. When you are done, click **Save answers (CSV)**.

- The events are drawn by size only, equally from small to large and from each animal. No detector chooses them.
- The page does not show the animal, the file or the size. Keep `scoring_key.csv` closed until you have finished.
- 15 events are shown twice, which tells you how consistent you are.
- 20 bursts come from noise with the same spectrum as your recordings, loud and quiet at the same times. The report says how many of them you called real. If it is many, small events cannot be told from noise by eye, and a stricter rule is needed, for example five waves in a row instead of three.
- Decide before you start what counts as real, and use one rule throughout. Judge only the **bright part**, not the whole trace.
- An event can be a ripple and a fast ripple at once. Score each kind on its own page.
- **Not real** answers matter as much as **Real** ones. With fewer than about 50 of either, only large differences can be shown.

If a person has already marked *every* event in a recording, or in a stretch of it, use that instead: a list with the columns `recording`, `animal` and `events` (a score file), and optionally `start_s` and `stop_s` for the stretch.

## 2. Train and compare

```bash
python -m stlar train-events --scored scoring/scoring_key.csv --answers answers.csv --band fast_ripple -o fr_network
```

or, for completely scored recordings:

```bash
python -m stlar train-events --list scored_recordings.csv --band ripple --max-freq 160 -o ripple_network
```

`--min-freq` and `--max-freq` set the band of the other detectors (100-250 Hz for ripples, 250-500 Hz for fast ripples by default). The network has its own input band.

A third of the training is noise made from your recordings, loud and quiet at the same times, labelled as nothing. Without it the network can learn loudness instead of events.

The animals are split into up to five groups. Each group is tested with a network trained on the others, and with a threshold chosen on the others. Then the final network is trained on all animals. The folder holds:

- `comparison.txt`: the verdict and the comparison. **Read this first.**
- `comparison.csv`, `comparison_by_animal.csv`: the numbers.
- `event_network.pt`: the network, with its threshold and its verdict.

The verdict is one of:

- **BETTER**: the network beat every other method, and the 95% interval of the difference (resampling animals) is above zero for each of them. Needs at least five animals.
- **NOT SHOWN to be better**: it scored higher, but the difference could come from the choice of animals.
- **NOT BETTER**: another method did as well. Use that one.
- **NO BETTER THAN CHANCE**: the network did not learn the scores.
- **NOT TESTED**: only one animal was scored.

"Size threshold (tuned)" is the plainest rival: the band envelope with a threshold fitted to your scores in the same way. A network that does not beat it has only learned the size of the events.

## 3. Detect

```bash
python -m stlar events-batch -f recordings --model ripple_network/event_network.pt -o results
```

Scores are saved as `<recording>_NET.txt`, which `metrics-batch`, `batch-ssm` and the GUI read like any other score file. `Max Prob:` is the highest probability in the event.

## A trained network for CA1 ripples

`--model ca1-ripple` uses a network that comes with STLAR, trained on public CA1 recordings of four mice. Credits, results and limits: [hfoGUI/pretrained](../hfoGUI/pretrained/README.md). There is none for fast ripples.

## Starting from another network

`--pretrained other/event_network.pt` starts the training from an existing network, which helps with few scored events. It may be of the other band: fast ripples are read at a sampling rate 2.5 times higher, so both look alike to the network. If it was trained on some of the animals you now test on, the test is no longer independent.

## What has been tested

Ripples: on four public mice scored by an expert, F1 0.74 on unseen mice, against 0.70 for the best simple threshold and 0.59 to 0.65 for the detectors at default settings. The noise lowered false events from 0.5 to 0.2 per minute at the same F1.

Against rippl-AI v1.0, both trained on the same two mice and tested on others: F1 0.76 against 0.65 (three mice, higher in each). Against STLAR's own tuned size threshold the network was not better in that test (0.77 against 0.75, four mice). With only two animals to learn from, the simple threshold does as well.

On another laboratory's data (RippleNet's 11 mice) `ca1-ripple` and the size threshold were equal at their stored thresholds: F1 0.71 and 0.72. Networks and thresholds do not carry over between laboratories without being set again. RippleNet did better there (0.90) but had been trained on those mice; on five mice it had not seen, STLAR's network was higher in each.

Fast ripples: **not shown to work.** Use `standout-batch --preset fast-ripple`, or Hilbert, for fast ripples.

## Limits

- Ripples need a recording sampled at 1,250 Hz or more, fast ripples at 3,125 Hz or more.
- If many hidden noise bursts were called real, the network may still learn loudness instead of events.
- The network copies its scorer, including the scorer's mistakes. Two scorers are better than one.
- A threshold from one brain region or recording system may not fit another. Score some events from each.
- Chewing, spikes and movement can look like fast ripples to the network too.
- Results depend slightly on the seed and the PyTorch version. Use one trained network for a whole study.
