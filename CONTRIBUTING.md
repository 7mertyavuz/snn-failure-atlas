# Contributing

Use Python 3.10+ in a virtual environment. Run `python -m pip install -e '.[test]'`
and `make test`. On systems without Make, use `python -m pytest tests/ -v`.

## Adding a failure

1. Reduce the failure to a small synthetic trace. Fix any random seed.
2. Define the measurement and its assumptions in `src/snn_atlas/detectors.py`.
3. Register a case in `catalog.py`. Keep the measurement identical before and
   after the intervention. Explain the changed variable and potential confounders.
4. Test a boundary, an invalid input and a healthy control. Update the expected
   case count and README. Inspect `make report` before submitting.

Include the exact reproduction command and observed metrics in your pull request.
Use synthetic arrays only. Keep the runtime dependency list limited to NumPy.
Follow the [code of conduct](CODE_OF_CONDUCT.md).
