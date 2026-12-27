# Psamathe N-body benchmark

The benchmark package defines ten reproducible 2D Newtonian N-body scenarios and runs them through the existing Psamathe integrators.

## Run the initial campaign

From the project root, with the project environment activated:

```bash
python -m psamathe.benchmarks.runner
```

The default campaign is 10 scenarios × 3 integrators × 3 repetitions at each scenario's base timestep (90 runs). Results are written to `results/raw/benchmark_runs.json` and `results/raw/benchmark_summary.json`. The runner atomically checkpoints `benchmark_runs.json` after every completed run and updates `benchmark_progress.json`, so an interrupted campaign retains completed records.

## Run the convergence campaign

Call `run_benchmark` with timestep divisors `(1, 2, 4)` to run base, half, and quarter timestep sizes:

```python
from psamathe.benchmarks.runner import run_benchmark

run_benchmark(resolutions=(1, 2, 4))
```

This expands the campaign to 270 runs.

## Design notes

- Scenario initial conditions are frozen in `scenarios/definitions.py`.
- All initial states are transformed into the centre-of-mass frame.
- The benchmark runner supplies the scenario-specific gravitational constant to the existing gravity function.
- The default gravity API remains SI-compatible: existing calls to `compute_accelerations(state)` retain the SI value of G.
- AMUSE reference execution is not included in this first implementation; it requires a verified AMUSE installation and solver API check.
- The current runner records initial/final physical diagnostics, wall time, step count, completion/failure state, relative energy error, and momentum deviation.
- N09 is retained with unchanged initial conditions and classified as a near-radial bound-encounter stress test, not a hyperbolic passage.
- Reference trajectory error, convergence analysis, and a dedicated AMUSE adapter remain the next implementation increment.
