"""Compare a silent population with a higher-drive control."""
import argparse

import numpy as np

from snn_atlas.cli import diagnose
from snn_atlas.model import record
from snn_atlas.report import render


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", help="optional NPZ path for the silent recording")
    args = parser.parse_args()
    for drive in (0.03, 0.25):
        trace = record(np.full((64, 8), drive))
        arrays = dict(spikes=trace.spikes, voltage=trace.voltage)
        if args.save and drive == 0.03:
            np.savez(args.save, **arrays)
        print(f"Input per step = {drive}")
        print(render([diagnose(arrays)]))


if __name__ == "__main__":
    main()
