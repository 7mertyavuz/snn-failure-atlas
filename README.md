# snn-failure-atlas

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB)
![NumPy only](https://img.shields.io/badge/runtime-NumPy-013243)
[![MIT](https://img.shields.io/badge/license-MIT-22863a)](LICENSE)

Reproducible diagnostics and failure-mode atlas for Spiking Neural Networks, local learning (e-prop), and surrogate-gradient training.

**Why did the network stop spiking?** Reproduce six failures on a CPU, change one condition at a time, and inspect the measurements before and after. Bring your own recordings to run the same checks without a training framework.

## Try it locally

From the repository root in a Python 3.10+ virtual environment, run

```bash
python -m pip install -e '.[test]'
snn-atlas list
snn-atlas run dead
```

```text
Dead-neuron collapse
before [dead]  rate=0  dead_ratio=1  saturation=0  membrane_variance=0.0042195
Raise input from 0.03 to 0.25.
after [ok]  rate=0.1875  dead_ratio=0  saturation=0  membrane_variance=0.071322
```

The voltage varies even in the silent run. With decay 0.9 and constant input 0.03, the voltage approaches 0.3 and never reaches threshold 1. After the change, each of the eight neurons fires 12 times in 64 steps.

```mermaid
flowchart LR
    A[Select a synthetic case] --> B[Measure baseline]
    B --> C[Apply intervention]
    C --> D[Repeat measurement]
    B --> F[Compare metrics and flags]
    D --> F
    E[Load NPZ recording] --> G[Measure available signals]
    G --> H[Terminal / JSON / Markdown]
    F --> H
```

## Failure atlas

| Run with `snn-atlas run` | Warning rule | Synthetic intervention | Observed change |
|---|---|---|---|
| `dead` | At least half the neurons never fire | Increase input | Silent fraction 1 → 0 |
| `saturation` | At least half fire on ≥95% of steps | Reduce input | Saturated fraction 1 → 0 |
| `vanishing` | Gradient RMS < 1e-6 | Reduce surrogate slope | RMS 2.50e-7 → 0.0278 |
| `divergence` | Local and BPTT cosine < 0.5 | Weaken inhibitory feedback | Cosine 0.316 → 0.995 |
| `instability` | Threshold ≤ 0 or decay outside [0, 1) | Restore positive threshold and contractive leak | Two flags → none |
| `aliasing` | Point sampling misses ≥50% of spikes | Record every step | Missed fraction 1 → 0 |

These cutoffs are teaching heuristics. An intentionally sparse layer may trigger `dead` on a short window. Compare matched time windows and check task performance before changing a model. The stability check tests parameter bounds only.

## Diagnose a recording

```bash
python examples/diagnose_dead_network.py --save silent.npz
snn-atlas diagnose silent.npz --format json
snn-atlas report --format markdown > atlas.md
```

Create a trusted NPZ archive with `numpy.savez`. Supply any combination of the following groups.

| Keys | Shape and interpretation |
|---|---|
| `spikes`, optional `voltage` | Binary spikes shaped (time, neurons). Matching pre-reset voltages enable mean temporal variance across neurons. Rate is spikes per neuron per step. |
| `gradients` | Finite gradient values. RMS above 100 also triggers `exploding`. |
| `local`, `bptt` | Same-shaped gradients for the same weights and loss. A zero norm yields `undefined_alignment`. |
| `threshold`, `decay` | Two scalars for the discrete LIF parameter check. |

Use `--stride 2` on **full-resolution** spikes to simulate keeping steps 0, 2, 4, … . This cannot recover events already lost during recording. JSON always returns an array with either `observed` or paired `before` and `after` measurements. Warnings are data and return exit code 0. Invalid input returns 2.

## What the credit example measures

The [recorder](src/snn_atlas/model.py) supports LIF and adaptive thresholds with subtractive reset. The [credit diagnostic](src/snn_atlas/detectors.py) isolates a single recurrent cell using a prescribed near-threshold trace and a final-step loss. It uses an e-prop-style instantaneous learning signal and a detached reset in both paths.

- Local eligibility accumulates input as `e[t] = decay * e[t-1] + x[t]`. The update sums `error[t] * psi[t] * e[t]`.
- Backpropagation through time (BPTT) also propagates credit through the recurrent spike weight. Its backward multiplier is `decay + feedback * psi[t]`, where `psi = (1 + slope * abs(voltage - threshold)) ** -2`.

The trace stays fixed to isolate the feedback term. This small comparison illustrates an approximation error. It cannot predict training accuracy or establish how a full e-prop implementation will behave.

## Development

Run `make test`, `make example` or `make report`. See [Contributing](CONTRIBUTING.md), [Security](SECURITY.md), [Code of conduct](CODE_OF_CONDUCT.md), [Citation](CITATION.cff) and the [changelog](CHANGELOG.md).

## Türkçe özet

Bu araç, darbeli sinir ağlarında altı hata türünü sentetik örneklerle gösterir. `snn-atlas run dead` komutuyla sessiz kalan nöronları inceleyebilir, `snn-atlas diagnose kayıt.npz` ile kendi verilerinizi değerlendirebilirsiniz. Eşikler örnek amaçlıdır ve çalışma zamanında yalnızca NumPy gerekir.
