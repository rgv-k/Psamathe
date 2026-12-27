# N01 fixed-timestep ladder

Run `python -m psamathe.benchmarks.calibrate_timestep_ladder` to compare RK4 at 0.5x, 1x, 2x, and 4x the N01 benchmark timestep over the same physical horizon.

The experiment keeps governance disabled, checks safety every integration step, samples telemetry every two steps, and evaluates every integration state against the analytical Kepler reference. Outputs are written to `results/telemetry/`.

The summary reports scaled energy-error quantiles, normalized analytical trajectory RMS/max error, integration steps, and runtime. These measurements support a scenario-specific policy threshold choice; they do not define universal accuracy limits.
