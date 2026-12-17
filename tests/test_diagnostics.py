import numpy as np
import pytest

from snn_atlas import detectors as d
from snn_atlas.model import health, record


def test_health_and_simultaneous_flags():
    metrics, flags = d.activity([[0, 1], [0, 1]], [[0, 4], [2, 4]])
    assert metrics == dict(rate=.5, dead_ratio=.5, saturation=.5, membrane_variance=.5)
    assert flags == ["dead", "saturation"]


@pytest.mark.parametrize("bad", [[], [1], [[2]], [[np.nan]], [[]]])
def test_invalid_spikes(bad):
    with pytest.raises(ValueError):
        health(bad)


def test_soft_reset_and_adaptation():
    drive = np.ones((3, 1))
    np.testing.assert_equal(record(drive).voltage, drive)
    adaptive = record(drive, adaptation=.5)
    assert adaptive.threshold[1, 0] == 1.5
    assert adaptive.spikes[:, 0].tolist() == [1, 0, 1]


def test_gradient_scales():
    assert d.gradients([0])[1] == ["vanishing"]
    assert d.gradients([1e200])[1] == ["exploding"]
    assert d.gradients([1e-6, 100])[1] == []
    np.testing.assert_allclose(d.surrogate([0, 1]), [1, 1/36])


def test_credit_recurrence():
    a, b = d.credit(np.eye(2), [0, 0], [0, 1], feedback=-2)
    np.testing.assert_allclose(a, [.8, 1])
    np.testing.assert_allclose(b, [-1.2, 1])
    assert d.alignment(a, -a)[1] == ["divergence"]
    assert d.alignment([0], [1])[1] == ["undefined_alignment"]
    with pytest.raises(ValueError):
        d.alignment([1], [[1]])


def test_stability_and_sampling():
    assert d.stability(1, 1)[1] == ["unstable_decay"]
    assert d.stability(0, 0)[1] == ["invalid_threshold"]
    assert d.aliasing([[1], [1]], 2)[1] == ["aliasing"]
    assert d.aliasing([[0]], 2)[1] == []
    with pytest.raises(ValueError):
        d.aliasing([[1]], 0)
