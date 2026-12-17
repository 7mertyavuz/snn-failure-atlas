"""Deterministic interventions with a shared before/after contract."""
from dataclasses import dataclass
from typing import Callable

import numpy as np

from . import detectors as d
from .model import record


@dataclass(frozen=True)
class Case:
    title: str
    fix: str
    measure: Callable


def population(current):
    trace = record(np.full((64, 8), current))
    return d.activity(trace.spikes, trace.voltage)


def delayed(feedback):
    # A final-step loss on three pulses. Bias keeps the cell at threshold.
    return d.alignment(*d.credit(np.eye(3), [0] * 3, [0, 0, 1], feedback=feedback))


CASES = {
    "dead": Case("Dead-neuron collapse", "Raise input from 0.03 to 0.25.",
                 lambda fixed: population(0.25 if fixed else 0.03)),
    "saturation": Case("Firing-rate saturation", "Lower input from 1.2 to 0.25.",
                       lambda fixed: population(0.25 if fixed else 1.2)),
    "vanishing": Case("Vanishing surrogate gradient", "Reduce surrogate slope from 2000 to 5.",
                      lambda fixed: d.gradients(d.surrogate([-1, 1], 5 if fixed else 2000))),
    "divergence": Case("Local credit divergence", "Weaken inhibitory feedback from -2 to -0.1.",
                       lambda fixed: delayed(-0.1 if fixed else -2)),
    "instability": Case("Invalid threshold and decay", "Set threshold to 1 and decay to 0.9.",
                        lambda fixed: d.stability(1, 0.9) if fixed else d.stability(0, 1.05)),
    "aliasing": Case("Temporal aliasing", "Record every step instead of every second step.",
                     lambda fixed: d.aliasing([[0], [1]] * 16, 1 if fixed else 2)),
}


def run(name):
    case = CASES[name]
    result = dict(name=name, title=case.title, fix=case.fix)
    for stage in ("before", "after"):
        metrics, flags = case.measure(stage == "after")
        result[stage] = dict(metrics=metrics, flags=flags)
    return result
