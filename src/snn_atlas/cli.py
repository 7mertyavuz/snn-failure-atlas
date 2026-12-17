"""Command line entry point."""
import argparse
from zipfile import BadZipFile

import numpy as np

from . import detectors as d
from .catalog import CASES, run
from .report import render


def diagnose(data, stride=1):
    checks = []
    if "spikes" in data:
        checks.extend([d.activity(data["spikes"], data.get("voltage")),
                       d.aliasing(data["spikes"], stride)])
    elif "voltage" in data or stride != 1:
        raise ValueError("voltage and stride require spikes")
    if "gradients" in data:
        checks.append(d.gradients(data["gradients"]))
    if "local" in data or "bptt" in data:
        checks.append(d.alignment(data["local"], data["bptt"]))
    if "threshold" in data or "decay" in data:
        checks.append(d.stability(data["threshold"].item(), data["decay"].item()))
    if not checks:
        raise ValueError("no recognized diagnostic arrays")
    metrics, flags = {}, []
    for values, issues in checks:
        metrics.update(values)
        flags.extend(issues)
    return dict(name="trace", title="Recorded trace", observed=dict(metrics=metrics, flags=flags))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="snn-atlas")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="show available cases")
    single = commands.add_parser("run", help="reproduce one case")
    single.add_argument("case", choices=CASES)
    report = commands.add_parser("report", help="run all cases")
    trace = commands.add_parser("diagnose", help="inspect an NPZ recording")
    trace.add_argument("path")
    trace.add_argument("--stride", type=int, default=1)
    for cmd in (single, report, trace):
        cmd.add_argument("--format", choices=["terminal", "json", "markdown"], default="terminal")
    args = parser.parse_args(argv)
    if args.command == "list":
        for name, case in CASES.items():
            print(f"{name:14} {case.title}")
        return
    try:
        if args.command == "diagnose":
            data = np.load(args.path, allow_pickle=False)
            if not isinstance(data, np.lib.npyio.NpzFile):
                raise ValueError("expected an NPZ archive")
            with data, np.errstate(over="raise", invalid="raise"):
                results = [diagnose(data, args.stride)]
        else:
            results = [run(args.case)] if args.command == "run" else list(map(run, CASES))
        print(render(results, args.format))
    except (OSError, BadZipFile, EOFError, ValueError, KeyError, TypeError, ArithmeticError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
