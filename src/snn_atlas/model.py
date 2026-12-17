"""Discrete soft-reset LIF with optional adaptive threshold."""
from dataclasses import dataclass

import numpy as np


def array(data, ndim=None):
    x = np.asarray(data, dtype=float)
    if not x.size or (ndim is not None and x.ndim != ndim) or not np.isfinite(x).all():
        raise ValueError(f"expected nonempty finite data with {ndim or 'one or more'} dimensions")
    return x


@dataclass
class Trace:
    spikes: np.ndarray
    voltage: np.ndarray
    threshold: np.ndarray


def record(current, *, decay=0.9, threshold=1.0, adaptation=0.0, retention=0.95):
    """Record [time, neuron] pre-reset voltage and threshold at each step."""
    drive = array(current, 2)
    array([decay, threshold, adaptation, retention])
    if threshold <= 0 or not 0 <= retention <= 1 or adaptation < 0:
        raise ValueError("invalid threshold or adaptation parameters")
    voltage, spikes, levels = (np.empty_like(drive) for _ in range(3))
    state = history = 0.0
    with np.errstate(over="raise", invalid="raise"):
        for t, sample in enumerate(drive):
            levels[t] = threshold + adaptation * history
            voltage[t] = decay * state + sample
            spikes[t] = voltage[t] >= levels[t]
            state = voltage[t] - levels[t] * spikes[t]
            history = retention * history + spikes[t]
    return Trace(spikes, voltage, levels)


def health(spikes, voltage=None):
    """Population fractions and mean within-neuron temporal variance."""
    z = array(spikes, 2)
    if not np.isin(z, [0, 1]).all():
        raise ValueError("spikes must be binary")
    rates = z.mean(axis=0)
    result = dict(rate=float(rates.mean()), dead_ratio=float(np.mean(rates == 0)),
                  saturation=float(np.mean(rates >= 0.95)))
    if voltage is not None:
        v = array(voltage, 2)
        if v.shape != z.shape:
            raise ValueError("voltage and spike shapes must match")
        result["membrane_variance"] = float(v.var(axis=0).mean())
    return result
