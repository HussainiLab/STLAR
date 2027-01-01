"""Run from the repository root with python -m validation.fast_ripples.benchmark_roehri."""

import argparse
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluate_detectors import evaluate, summarize

MD5 = "8a354f32e90000057871523bc1760276"
PREFIX = "simulation_rate_3/"


def read_archive(path, work):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "md5").hexdigest() != MD5:
            raise ValueError("Expected original Figshare rate 3 ZIP")
    with zipfile.ZipFile(path) as z:
        header = z.read(PREFIX + "simulation_rate_3.ades").decode().splitlines()
        channels = [line.split("=")[0].strip() for line in header[3:] if "=" in line]
        if (
            len(set(channels)) != 960
            or int(header[1].split("=")[1]) != 2048
            or int(header[2].split("=")[1]) != 245760
        ):
            raise ValueError("Unexpected ADES metadata")

        def markers(name):
            with z.open(PREFIX + name + ".mrk") as f:
                d = pd.read_csv(
                    f,
                    sep="\t",
                    skiprows=1,
                    header=None,
                    quoting=3,
                    usecols=[0, 2, 4],
                    names=["label", "time", "channel"],
                )
            d["col"] = (
                d.channel.str.rstrip(",")
                .str.strip()
                .map(dict(zip(channels, range(960))))
            )
            if d.col.isna().any():
                raise ValueError("Unknown marker channel")
            return d

        ref = markers("simulation_rate_3")
        ref[["source", "snr", "rep"]] = ref.channel.str.extract(
            r"^(.*)- SNR (\d+)dB - #(\d+)"
        )
        ref["fr"] = ref.label.str.contains("Fast-Ripple")
        if len(ref) != 40320 or ref.fr.sum() != 23040 or ref.snr.isna().any():
            raise ValueError("Unexpected markers")
        calls = markers("Delphos_30")
        dat = work / "signal.dat"
        with z.open(PREFIX + "simulation_rate_3.dat") as src, dat.open("xb") as dest:
            shutil.copyfileobj(src, dest)
    return dat, ref, calls[calls.label == "Fast Ripple"]


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(dir=args.output) as temp:
        dat, ref, calls = read_archive(args.archive, Path(temp))
        x = np.memmap(dat, dtype="<f4", mode="r", shape=(245760, 960))
        try:
            count = args.channels
            with (args.output / "detections.jsonl").open("x") as f:
                for j in range(count):
                    methods = evaluate(x[:, j].copy(), args.wavelet, args.checkpoint)
                    methods["Delphos"] = calls.loc[calls.col == j, "time"].to_numpy()
                    print(
                        json.dumps(
                            [j, {k: list(map(float, v)) for k, v in methods.items()}]
                        ),
                        file=f,
                        flush=True,
                    )
                    if j % 20 == 0:
                        print(f"Processed {j + 1}/{count}", flush=True)
        finally:
            del x
        summarize(ref[ref.col < count], args.output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--channels",
        type=int,
        default=960,
        help="First N channels for smoke testing only",
    )
    p.add_argument("--wavelet", action="store_true")
    p.add_argument("--checkpoint", type=Path)
    args = p.parse_args()
    if not 1 <= args.channels <= 960:
        p.error("channels must be in 1..960")
    run(args)


if __name__ == "__main__":
    main()
