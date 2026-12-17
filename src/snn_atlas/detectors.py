"""Each diagnostic returns scalar measurements and a list of flags."""
import numpy as np

from .model import array, health


def activity(spikes, voltage=None):
    metrics = health(spikes, voltage)
    flags = [name for name, key in (("dead", "dead_ratio"), ("saturation", "saturation"))
             if metrics[key] >= 0.5]
    return metrics, flags
