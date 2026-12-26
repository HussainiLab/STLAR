# Importing recordings from other systems

STLAR works on Axona files. The importer writes recordings of other systems in that format, so that everything in STLAR works on them. The original recording is only read, never changed.

| System | What to choose | Extra packages |
|---|---|---|
| Intan RHD, `.rhd` files | One file, or the folder of a session split over many files | None |
| Intan RHS (`.rhs`), or a session with `info.rhd` / `info.rhs` | The file, or the session's folder | Yes |
| Neuropixels recorded with SpikeGLX | The run's folder, or its `.bin` / `.meta` file | Yes |
| Open Ephys, binary format | The recording's folder | Yes |
| NWB (`.nwb`, version 2) | The file | Yes |

For the systems marked *Yes*, install the extra packages once: `pip install -r requirements-import.txt`

## In the program

1. Click **Import Other Format** at the top right of the main window.
2. **Choose file** or **Choose folder**. STLAR shows the system, the length, the channels and anything unusual.
3. **Select the channels** you need. Each one becomes an `.egf` and an `.eeg` file. For a probe with hundreds of channels, **Select every ... th channel** is a good start, because neighbouring channels carry almost the same LFP.
4. **Two animals recorded together** on two ports? Tick **Separate session for each port / shank**.
5. **Add the position** if you have it (see below).
6. Check the folder and the name, and click **Import**. Then **Open in STLAR**.

## The position file

A text file (`.csv` or `.txt`) with three columns:

```
timestamp,x,y
0.00,12.4,30.1
0.04,12.6,30.3
0.08,,
0.12,12.9,30.8
```

- **timestamp**: seconds from the **start of the recording** (0 is the first LFP sample), not from the start of the video. If the camera started 2.5 s after the recording, the first timestamp is 2.5.
- **x, y**: centimetres, with y pointing up. Only distances matter: STLAR centres the map itself.
- **Leave x and y empty** (or `NaN`) where the animal was not found.
- Any frame rate works, also an irregular one. STLAR stores 50 positions per second. Gaps longer than 0.2 s stay gaps (longer for cameras slower than 15 frames per second).
- **Other units:** name the columns accordingly (`time_ms`, `x_mm`, `y_mm`, `x_m` ...) or choose the unit in the window. Pixels need the pixels per metre (PPM) of your camera, and are read with y pointing down, as in camera images.
- The header line is optional. Tabs, semicolons and spaces work as well as commas.

There is no official standard for such a file. This one follows what [NWB](https://pynwb.readthedocs.io/en/stable/tutorials/domain/plot_behavior.html) stores for position: seconds on the recording's clock, and NaN where tracking was lost. NWB uses metres by default; STLAR uses centimetres because it shows centimetres everywhere.

If the file is called `<recording>_position.csv` and lies next to the recording, STLAR finds it by itself. An NWB file with a position inside needs no text file.

## Many recordings at once

```bash
python -m stlar import my_session --list
python -m stlar import session1 session2 session3 -o imported --channels A-000,A-004
python -m stlar import two_mice -o imported --split-ports
python -m stlar import probe_run_g0 -o imported --channels 0-383 --start 600 --stop 1200
python -m stlar import session1 -o imported --position tracking.csv --position-unit px --ppm 485
```

`--list` shows the streams and channels without importing. `python -m stlar import --help` explains every option.

## What happens to the signal

- **`.egf`**: 4800 Hz. Frequencies up to 500 Hz are kept unchanged (within 0.05%, without delay), and those above 750 Hz are removed. **`.eeg`**: 250 Hz, up to 100 Hz unchanged. The constant offset of each channel is removed.
- **Amplitudes stay in microvolts.** Each channel gets its own gain in the `.set` file.
- **Slow sources:** a file recorded at 1000 Hz or less holds nothing in the upper bands. STLAR says so on import, when you open the session, when you run a detector and when you map its power. Do not look for events above that limit, and do not use the power of bands above it.
- **Neuropixels:** the LFP stream is used if there is one (Neuropixels 1.0), otherwise the wide-band stream (2.0).
- **Interrupted recordings** become one session per part (`_part1`, `_part2` ...). Joining them would shift everything after the interruption. Parts shorter than 10 s are left out.
- **No mains filter** is applied, unless you ask for it with `--notch 60`.
- **`<session>_import.json`** records where each file came from: source, channel, gain, limits and notes. Keep it with the session.

Existing files are never overwritten.

## Messages to take seriously

| Message | Meaning |
|---|---|
| *clipped (the amplifier was at its limit)* | The signal was cut off for part of the time. Detectors can miss events or find false ones there |
| *it holds nothing above ... Hz* | Set the detector's maximum frequency below this |
| *typical amplitude ... is not that of an LFP* | The voltage scale in the source file is probably wrong. Do not use the amplitudes |
| *the animal covered ... cm* | The unit of the position file is probably wrong |
| *samples are missing inside this file* | The recording computer lost data, and STLAR cannot tell where the rest belongs |

## Credits

The importer replaces the lab's earlier Intan-to-Tint converter by Oliver Shetler and Andrew Aoun (2022), which also wrote Intan recordings as Axona files. We thank them for it. Neuropixels, Open Ephys and some Intan layouts are read with [SpikeInterface](https://github.com/SpikeInterface/spikeinterface) and [Neo](https://github.com/NeuralEnsemble/python-neo).
