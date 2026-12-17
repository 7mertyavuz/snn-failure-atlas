"""Each diagnostic returns scalar measurements and a list of flags."""
import numpy as np

from .model import array, health


def activity(spikes, voltage=None):
    metrics = health(spikes, voltage)
    flags = [name for name, key in (("dead", "dead_ratio"), ("saturation", "saturation"))
             if metrics[key] >= 0.5]
    return metrics, flags


def surrogate(distance, slope=5.0):
    """Fast sigmoid surrogate derivative at voltage minus threshold."""
    if not np.isfinite(slope) or slope <= 0:
        raise ValueError("slope must be finite and positive")
    return (1 + slope * np.abs(array(distance))) ** -2


def gradients(values):
    """Measure RMS without squaring large unscaled gradients."""
    g = array(values)
    peak = float(np.max(np.abs(g)))
    rms = peak * float(np.sqrt(np.mean((g / peak) ** 2))) if peak else 0.0
    flags = []
    if rms < 1e-6:
        flags.append("vanishing")
    if rms > 100:
        flags.append("exploding")
    return {"gradient_rms": rms}, flags
