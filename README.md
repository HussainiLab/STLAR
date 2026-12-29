# STLAR: Spatio-Temporal LFP Analyzer

![STLAR Overview Banner](docs/images/banner.png)

STLAR helps you explore local field potential (LFP) recordings from freely moving animals. With it you can:

- **Find high-frequency oscillations (HFOs)**, such as ripples and fast ripples, and review them by eye
- **Map brain rhythms in space**, to see where in the arena each frequency band is strong
- **Compare rest and movement**, using the animal's tracked speed
- **Train a deep-learning model** on your own scored events (optional)
- **Tell real ripples from broadband bursts**, such as muscle or spikes (experimental)
- **Import recordings** made with Intan, Neuropixels (SpikeGLX), Open Ephys or stored as NWB

You can do all of this by clicking through a graphical program. If you have many recordings, you can also run them in one go from the command line. No programming is needed for either.

> **Which version is this?** This page describes version 1.2.0, which is still being tested. For published work, use the latest [release](https://github.com/HussainiLab/STLAR/releases) (1.1.0), which does not have the [new tools](#new-tools). The detectors and maps give the same results in both.

**New here?** Follow [Installation](#installation), then [Your first recording](#gui-workflow). Unfamiliar words are explained in the [short glossary](#glossary).

## Contents

- [What you need](#what-you-need)
- [Installation](#installation)
- [Your first recording](#gui-workflow)
- [Mapping rhythms in space](#spatial-gui)
- [Recordings from other systems](#other-systems)
- [Working with many recordings](#cli-reference)
- [New tools (experimental)](#new-tools)
- [Deep learning (optional)](#complete-deep-learning-training-workflow)
- [Before you trust the results](#before-you-trust-the-results)
- [Troubleshooting](#troubleshooting)
- [More guides](#more-guides)
- [Glossary](#glossary)
- [Citation](#citation)

<a id="what-you-need"></a>
## What you need

**A computer** with about 3 GB of free disk space. STLAR is tested on Windows. It should also run on macOS and Linux, but those are less tested.

**Your recordings**, in Axona (Tint) format. Keep the files of one session together in the same folder, with the same name:

| File | What it holds | Needed for |
|---|---|---|
| `session.egf` | LFP at 4800 Hz | Finding ripples and fast ripples |
| `session.eeg` | LFP at 250 Hz | Slower rhythms only (up to 125 Hz) |
| `session.set` | Recording settings | Everything (converts the signal to microvolts) |
| `session.pos` | Animal tracking | Speed, rest/movement and spatial maps |

Recorded with Intan, Neuropixels or Open Ephys, or have NWB files? STLAR [converts them](#other-systems).

<a id="installation"></a>
## Installation

You only need to do this once. It takes a few minutes, mostly waiting for downloads.

**1. Install Python.** If you don't have Anaconda or Miniconda yet, get it from [anaconda.com/download](https://www.anaconda.com/download).

**2. Download STLAR.** On this page, click the green **Code** button, then **Download ZIP**, and unzip it. If you use Git, run this instead:

```bash
git clone https://github.com/HussainiLab/STLAR.git
```

**3. Open a terminal in the STLAR folder.** On Windows, open **Anaconda Prompt** from the Start menu, then type `cd` followed by the folder's location. For example:

```bash
cd C:\Users\YourName\Documents\STLAR
```

If the folder is on another drive, use `cd /d`, for example `cd /d E:\STLAR`.

**4. Set up STLAR.** Copy these lines one at a time:

```bash
conda create -n stlar python=3.12
conda activate stlar
pip install -r requirements.txt
```

**5. Start it:**

```bash
python -m stlar gui
```

The STLAR window opens. That's it!

> **Next time**, you only need three things: open Anaconda Prompt, go to the STLAR folder with `cd`, and run `conda activate stlar` followed by `python -m stlar gui`.

If you plan to use [deep learning](#complete-deep-learning-training-workflow), also run `pip install -r requirements-dl.txt`. Everything else works without it.

To import Neuropixels, Open Ephys or NWB recordings, also run `pip install -r requirements-import.txt`. Axona files and Intan `.rhd` files don't need it.

<a id="gui-workflow"></a>
## Your first recording

Start STLAR with `python -m stlar gui`, then:

1. **Load a session.** Click **Import Set**, choose your `.set` file and click **Apply**. The LFP and the animal's speed appear. A message at the bottom tells you which file was loaded and which frequencies it covers.
2. **Look around.** Drag the scrollbar to move through the recording. **Window Size** sets how much you see at once, in milliseconds.
3. **Find events.** Click **HFO Detection**. In the **Automatic Detection** tab, choose a method (start with *Hilbert*) and click **Find EOIs**. Set the frequency range you want, for example 100 to 160 Hz, and click **Analyze**.
4. **Review them.** Click an event in the list, and the main window jumps to it. For a closer look, open **Time-Freq Plots** and click **Re-Plot**.
5. **Keep the good ones.** Select events and click **Add Selected EOI(s) to Score**. In the **Score** tab, check each label and correct it if needed (for example Ripple, Fast Ripple or Artifact).
6. **Save your work.** Click **Save Scores** to keep the list, and **Export HFO Metrics (CSV)** for a summary table with counts, rates and durations.

**Good to know**

- **Check the scale.** Speed depends on the pixels per metre (PPM) of your camera setup. STLAR reads it from the `.pos` file, but that value can be wrong. To change it, open **Graph Settings**, click the *Speed* row, type the PPM and click **Update Selected Graph Source**.
- **Not sure which frequencies to use?** In the **Score** tab, pick your brain region (LEC, Hippocampus or MEC) under **Region Preset** and click **Configure Preset**. This fills in sensible values for every detector.
- **Prefer to score by hand?** Drag over an event in the main window. **Start Time** and **Stop Time** show exactly what you selected. Then choose a label in the **Score** tab and click **Add Score**.
- **Your settings are remembered** the next time you open STLAR.
- **STLAR adds a folder** called `HFOScores` next to your recording, where it notes the settings used for each run. Your recordings are never changed.

### Which detection method should I use?

| Method | In short |
|---|---|
| **Hilbert** | Fast, and a good place to start |
| **STE** | Looks for bursts of signal energy |
| **MNI** | Compares each moment with quiet background activity (Zelmann et al., 2012) |
| **Consensus** | Runs all three and keeps events that at least two of them found |
| **Deep Learning** | Uses a model trained on scored events |

The methods measure different things, so they won't find exactly the same events. Pick one, look at the results by eye, and use the same settings for all recordings you want to compare. [Detection Tuning](docs/DETECTION_TUNING.md) can help you choose settings.

<a id="spatial-gui"></a>
## Mapping rhythms in space

Click **Spatial Map** in the main window, or start it on its own:

```bash
python -m stlar spatial-gui
```

1. **Describe your setup.** Type the **Pixel per meter (ppm)**, or leave it blank to use the value in the `.pos` file. Choose the **Arena shape** and type its size in cm: the diameter for a circle (`45`), or width and height for a square or rectangle (`40,40`).
2. **Choose a chunk size.** The recording is split into pieces of this length, and each piece gets its own map. 30 seconds is the default.
3. **Open a recording.** Click **Browse file** and choose your `.egf` or `.eeg` file. The maps appear after a few seconds.
4. **Explore.** Use the slider or its arrow buttons to step through time, or click **Full Duration** to see the whole recording. Click a band, such as Theta, in the list on the left to see its map. **Binned Analysis Studio** shows the power in each part of the arena.
5. **Save.** Click **Save data** and choose a folder. You get an Excel file with the power in each chunk and the settings used, plus images of the map and the animal's path for the whole recording.

If you change a setting, click **Re-Render** to update the maps.

To include only certain running speeds, use **Speed filter**: `0,5` keeps rest (below 5 cm/s) and `5,100` keeps movement.

<a id="other-systems"></a>
## Recordings from other systems

STLAR can import **Intan**, **Neuropixels (SpikeGLX)**, **Open Ephys** and **NWB** recordings. It writes them as Axona files in a new folder, and leaves the originals as they are.

1. Click **Import Other Format** in the main window and choose the recording.
2. Select the channels you need.
3. If you tracked the animal, add a text file with three columns: time in seconds from the start of the recording, x and y in centimetres.

```
timestamp,x,y
0.00,12.4,30.1
0.04,12.6,30.3
```

4. Click **Import**, then **Open in STLAR**.

The [Import Guide](docs/IMPORT_GUIDE.md) covers other units, two animals recorded together, interrupted recordings and importing many recordings at once.

<a id="cli-reference"></a>
## Working with many recordings

The command line can process a whole folder at once. In the examples below, replace `my_data` with your own folder.

<a id="detection-methods"></a>
**Find events in every recording:**

```bash
python -m stlar hilbert-batch -f my_data --min-freq 100 --max-freq 160
```

The other detectors work the same way: `ste-batch`, `mni-batch` and `consensus-batch`. Results go into `my_data/HFOScores`, with one folder per recording.

<a id="hfo-metrics--score-filtering"></a>
**Summarize them as counts, rates and durations:**

```bash
python -m stlar metrics-batch -f my_data/HFOScores --data my_data
```

<a id="spatial-mapping-batch-ssm"></a>
**Make spatial maps**, here for a round arena 45 cm across, filmed at 485 pixels per metre:

```bash
python -m stlar batch-ssm my_data --ppm 485 --arena circle --arena-size-cm 45 -o spatial_results
```

Add `--speed-min 0 --speed-max 5` for rest only, or `--speed-min 5 --speed-max 100` for movement only.

To see every option of a command, add `--help`, for example `python -m stlar hilbert-batch --help`. The [Advanced CLI Guide](docs/CLI_ADVANCED.md) has more examples.

**Did it all work?** Each run ends with a summary of how many recordings were processed, failed or skipped. If any had a problem, the reasons are listed in a file called `batch_errors.csv`. Detection never overwrites earlier results, so choose a new output folder (`-o`) if you want to run it again.

<a id="exit-codes"></a>
<details>
<summary>For scripts: exit codes</summary>

| Code | Meaning |
|------|---------|
| `0` | Everything was processed |
| `1` | Error: invalid input, or a single recording that failed |
| `2` | The command was typed incorrectly |
| `3` | Finished, but some recordings failed or were skipped |
| `4` | Nothing was processed |
| `5` | An optional package, such as PyTorch, is not installed |

[Details](docs/CLI_ADVANCED.md#exit-codes-and-batch-error-reports)
</details>

<a id="new-tools"></a>
## New tools (experimental)

These are new in version 1.2.0 and run from the command line only. Look at the results by eye before you rely on them.

| Command | What it does | Guide |
|---|---|---|
| `label-events` | Labels each detected event as ripple, fast ripple, both or broadband | [Event Labels](docs/EVENT_LABELS.md) |
| `standout-batch` | Finds events that rise above their surroundings and leaves out broadband ones | [Stand-out Detector](docs/STANDOUT_DETECTOR.md) |
| `events-batch` | Finds events with a trained network. One for CA1 ripples comes with STLAR | [Event Network](docs/EVENT_NETWORK.md) |
| `scoring-page` | Makes a web page for scoring events blind, on a computer or phone | [Event Network](docs/EVENT_NETWORK.md) |
| `train-events` | Trains the network on your scores and tests it on animals it has not seen | [Event Network](docs/EVENT_NETWORK.md) |
| `study` | Runs all recordings of a study with one command and one settings file | [Study](docs/STUDY.md) |

**Is it really a ripple?** Muscle, spikes and movement raise the power at many frequencies at once, and every detector can mistake them for ripples. To check the events you found in a recording:

```bash
python -m stlar consensus-batch -f recording.egf -o results --min-freq 100 --max-freq 160
python -m stlar label-events -f recording.egf --events results/recording_CON.txt --band ripple --max-freq 160 -o labels
```

Open `labels/labelled_events.csv` to see the label of each event. You don't have to score anything first.

**What to expect**

- In CA1, `label-events` recognized 95 to 100% of the ripples that experts had marked in six mice. That does not show how often noise passes: compare your rates with matched noise.
- The CA1 network agreed with the experts better than the four detectors at their default settings, but it was **not shown to be better than a simple size threshold that was tuned on scored events**. Set its threshold on some scored events of your own.
- For fast ripples these tools are not proven yet. We found no public recordings in which an expert had marked them.

`events-batch` and `train-events` need the [deep learning packages](#complete-deep-learning-training-workflow). If you use the CA1 network, please also cite [the recordings it was trained on](hfoGUI/pretrained/README.md).

<a id="complete-deep-learning-training-workflow"></a>
## Deep learning (optional)

You can teach STLAR to recognize events the way you score them. First install the extra packages:

```bash
pip install -r requirements-dl.txt
```

Then, in the **HFO Detection** window:

1. **Score events by eye** in the **Score** tab, as Ripple, Fast Ripple or Artifact. Include artifacts, so the model learns what *not* to pick.
2. Click **Export for DL Training** and type the animal's ID. Repeat for each recording, using a separate folder each time.
3. In the **CSV convert** tab, add the `manifest.csv` files you exported and click **Create Train/Val Split**. Use at least two animals: the model has to be checked on animals it has not seen.
4. In the **Train** tab, click **Start Training**, then **Export Model**. To stop early, click the same button again or press Escape.
5. Back in **Automatic Detection**, choose **Deep Learning** and select your exported model.

<details>
<summary>The same from the command line</summary>

`scored_events.csv` needs three columns: `start_ms`, `stop_ms` and `label` (1 = HFO, 0 = not an HFO). The labels must come from a person or another independent source, not from the detector you want to improve.

```bash
python -m stlar prepare-dl --eoi-file scored_events.csv --egf-file recording.egf --output training_data --split-train-val --allow-event-split
python -m stlar train-dl --train training_data/manifest_train.csv --val training_data/manifest_val.csv --epochs 15 --out-dir models
python -m stlar export-dl --ckpt models/best.pt --ts models/model.pt
python -m stlar dl-batch -f new_recordings --model-path models/model.pt
```

This example splits events from a single recording, which is fine for trying things out. It does not tell you how well the model works on new animals.
</details>

The [Advanced DL Training Guide](docs/DL_TRAINING_ADVANCED.md) covers model types, tuning and training on many recordings.

<a id="before-you-trust-the-results"></a>
## Before you trust the results

Automatic detection is a starting point, not a final answer. A few checks save a lot of trouble:

- **Look at a sample of events by eye** in every recording, including some that were not detected.
- **Check for clipping.** If the signal hits the top or bottom of its range, STE and MNI can miss everything. If a detector finds nothing, check this before you lower the threshold.
- **Measure your PPM.** Film something of known length and divide its length in pixels by its length in metres. Do it again whenever the camera moves.
- **Set the arena shape and size yourself.** Otherwise STLAR guesses them from where the animal went.
- **Watch for missing tracking.** Where the animal was not tracked, its speed is unknown, which is not the same as resting.

[Good to know before you interpret results](docs/LIMITATIONS.md) explains these and other points in full. Please read it before you publish.

<a id="troubleshooting"></a>
<a id="troubleshooting-installation"></a>
## Troubleshooting

| Problem | Try this |
|---|---|
| `conda` is not recognized | Use **Anaconda Prompt** instead of the normal Command Prompt |
| `No module named stlar` | Go to the STLAR folder first (`cd ...`) |
| `No module named ...` (anything else) | Run `conda activate stlar`, then `pip install -r requirements.txt` |
| Errors about DLLs or `_ctypes` on Windows | Start fresh: run `conda env remove -n stlar`, then repeat step 4 of the installation |
| No ripples can be detected | Check that the session has an `.egf` file. An `.eeg` file only reaches 125 Hz |
| No speed, or no spatial map | Check that the `.pos` file is in the same folder and has the same name |
| "This recording needs the package ..." | Run `pip install -r requirements-import.txt` |
| "PyTorch Not Installed" | Run `pip install -r requirements-dl.txt` |
| Linux: the Spatial Map does not open (`xcb` plugin error) | Run `pip uninstall opencv-python`, then `pip install opencv-python-headless==4.12.0.88` |

Still stuck? [Open an issue](https://github.com/HussainiLab/STLAR/issues) and tell us what you did, what you expected, and the full error message. A screenshot helps too.

<a id="more-guides"></a>
## More guides

| If you want to... | Read |
|---|---|
| Import recordings from other systems | [Import Guide](docs/IMPORT_GUIDE.md) |
| Choose detector settings | [Detection Tuning](docs/DETECTION_TUNING.md) |
| Combine detectors | [Consensus Quickstart](docs/CONSENSUS_QUICKSTART.md) and [Consensus Detection](docs/CONSENSUS_DETECTION.md) |
| Understand the MNI detector | [MNI Detector](docs/MNI_DETECTOR.md) |
| Use brain-region presets and rest/movement filters | [Preset Gating Guide](docs/PRESET_GATING_GUIDE.md) |
| See every command and option | [Advanced CLI Guide](docs/CLI_ADVANCED.md) |
| Leave out muscle, spikes and loud background (experimental) | [Stand-out Detector](docs/STANDOUT_DETECTOR.md) |
| Label events as ripple, fast ripple, both or broadband (experimental) | [Event Labels](docs/EVENT_LABELS.md) |
| Score events on a phone, train the event network and see if it beats the other detectors (experimental) | [Event Network](docs/EVENT_NETWORK.md) |
| Run a whole study with one command | [Study](docs/STUDY.md) |
| Train models in more depth | [Advanced DL Training Guide](docs/DL_TRAINING_ADVANCED.md) and [Training Visualization](docs/TRAINING_VISUALIZATION.md) |
| Know how the numbers are calculated | [Technical Reference](docs/TECHNICAL_REFERENCE.md) |
| Know what the results do and don't mean | [Good to know before you interpret results](docs/LIMITATIONS.md) |
| Change the code or run the tests | [Notes for developers](docs/DEVELOPMENT.md) |
| See what changed between versions | [Changelog](CHANGELOG.md) |

<a id="glossary"></a>
## Glossary

- **LFP** (local field potential): the slow electrical signal recorded from a group of neurons.
- **HFO** (high-frequency oscillation): a brief burst of fast rhythm in the LFP. **Ripples** are roughly 80 to 250 Hz and **fast ripples** 250 to 500 Hz.
- **Broadband event**: a burst that raises the power at many frequencies at once, unlike a ripple. Muscle, movement and many cells firing together can all cause it.
- **EOI** (event of interest): something a detector found that may be an HFO. It becomes a **score** once you have reviewed and labelled it.
- **PPM** (pixels per metre): how many camera pixels cover one metre of the arena. Speed and distance depend on it.
- **Chunk**: one piece of a recording, for example 30 seconds, that gets its own spatial map.

<a id="citation"></a>
## Citation

If STLAR helps your research, please cite it:

```
Barrett G.M., Vajram S.A., Hussaini S.A.
STLAR: a unified toolkit for spatio-temporal analysis of local field potentials.
https://github.com/HussainiLab/STLAR
```

The methods are described in our preprint, [bioRxiv 2024.03.14.584529](https://www.biorxiv.org/content/10.1101/2024.03.14.584529v1).

STLAR brings together two earlier tools from the Hussaini Lab, [hfoGUI](https://github.com/HussainiLab/hfoGUI) and [Spatial_Spectral_Mapper](https://github.com/HussainiLab/Spatial_Spectral_Mapper).

We thank Oliver Shetler and Andrew Aoun, who wrote the lab's earlier Intan converter.

## License

STLAR is free and open source under the [GPL-3.0 license](LICENSE).
