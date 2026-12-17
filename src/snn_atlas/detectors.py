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


def alignment(local, reference):
    a, b = array(local), array(reference)
    if a.shape != b.shape:
        raise ValueError("gradient shapes must match")
    vectors = []
    for g in (a, b):
        scale = np.max(np.abs(g))
        if scale == 0:
            return {}, ["undefined_alignment"]
        flat = (g / scale).ravel()
        vectors.append(flat / np.linalg.norm(flat))
    cosine = float(np.clip(np.dot(*vectors), -1, 1))
    return {"cosine": cosine}, ["divergence"] if cosine < 0.5 else []


def credit(inputs, distances, errors, *, feedback, decay=0.8):
    """One recurrent cell, detached reset, instantaneous output learning signal.

    feedback is the recurrent spike weight. The local eligibility omits the
    recurrent spike path, while reverse mode includes it in the adjoint.
    """
    x = array(inputs, 2)
    psi, error = surrogate(array(distances, 1)), array(errors, 1)
    if len(x) != len(psi) or len(x) != len(error):
        raise ValueError("time axes must match")
    array([feedback, decay])
    local, reference = np.zeros((2, x.shape[1]))
    eligibility = adjoint = 0.0
    for t in range(len(x)):
        eligibility = decay * eligibility + x[t]
        local += error[t] * psi[t] * eligibility
    for t in reversed(range(len(x))):
        adjoint = error[t] * psi[t] + (decay + feedback * psi[t]) * adjoint
        reference += adjoint * x[t]
    return local, reference


def stability(threshold, decay):
    """Require a positive threshold and contractive nonnegative leak."""
    array([threshold, decay])
    flags = []
    if threshold <= 0:
        flags.append("invalid_threshold")
    if not 0 <= decay < 1:
        flags.append("unstable_decay")
    return dict(threshold=float(threshold), decay=float(decay)), flags


def aliasing(spikes, stride):
    """Fraction of events missed by point sampling from phase zero."""
    health(spikes)
    if not isinstance(stride, int) or stride < 1:
        raise ValueError("stride must be a positive integer")
    z = np.asarray(spikes)
    lost = 1 - float(z[::stride].sum() / z.sum()) if z.any() else 0.0
    return dict(stride=stride, missed_fraction=lost), ["aliasing"] if lost >= 0.5 else []
