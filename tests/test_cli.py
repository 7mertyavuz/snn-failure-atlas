import json
import subprocess
import sys

import numpy as np
import pytest

from snn_atlas.catalog import CASES, run
from snn_atlas.cli import main


@pytest.mark.parametrize("name", CASES)
def test_reproduction(name):
    result = run(name)
    assert result == run(name)
    expected = ["invalid_threshold", "unstable_decay"] if name == "instability" else [name]
    assert result["before"]["flags"] == expected
    assert not result["after"]["flags"]


def test_commands(capsys):
    main(["list"])
    assert len(capsys.readouterr().out.splitlines()) == len(CASES) == 6
    main(["report", "--format", "json"])
    assert json.loads(capsys.readouterr().out) == list(map(run, CASES))
    main(["run", "dead", "--format", "markdown"])
    assert "## Dead-neuron collapse" in capsys.readouterr().out


def test_module():
    output = subprocess.check_output([sys.executable, "-m", "snn_atlas.cli", "run", "dead"])
    assert b"after [ok]" in output


def test_trace(tmp_path, capsys):
    path = tmp_path / "data.npz"
    np.savez(path, spikes=[[0], [1]], gradients=[0], local=[1], bptt=[-1],
             threshold=1., decay=1.)
    main(["diagnose", str(path), "--stride", "2", "--format", "json"])
    flags = json.loads(capsys.readouterr().out)[0]["observed"]["flags"]
    assert flags == ["aliasing", "vanishing", "divergence", "unstable_decay"]


@pytest.mark.parametrize("data", [{"local": [1]}, {"spikes": [[3]]}, {"unknown": 1}])
def test_invalid_archive(tmp_path, data):
    path = tmp_path / "bad.npz"
    np.savez(path, **data)
    with pytest.raises(SystemExit) as exc:
        main(["diagnose", str(path)])
    assert exc.value.code == 2
