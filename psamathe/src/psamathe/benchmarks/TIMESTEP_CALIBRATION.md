# N01 fixed-timestep calibration

Run the fixed-timestep telemetry calibration with:

```bash
python -m psamathe.benchmarks.calibrate_timestep
```

The run uses N01, RK4, the benchmark timestep, the full benchmark duration, safety checks every integration step, and full telemetry snapshots every two integration steps. Adaptive governance is disabled for this run.

Outputs are written to `results/telemetry/`:

- `n01_fixed_timestep_calibration.jsonl`
- `n01_timestep_calibration_summary.json`

The summary reports the observed scaled-energy-error distribution and candidate timestep bounds of `dt / 16` and `dt * 16`. It does not select policy thresholds automatically. Thresholds must be chosen deliberately from the trace and the intended accuracy requirements, then tested in adaptive runs.
