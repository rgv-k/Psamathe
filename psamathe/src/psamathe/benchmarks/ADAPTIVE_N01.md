# N01 adaptive timestep evaluation

Run the targeted tests:

```bash
pytest -v tests/governance tests/simulation/test_control.py tests/telemetry tests/benchmarks/test_adaptive_n01.py
```

Run the first adaptive N01 evaluation:

```bash
python -m psamathe.benchmarks.adaptive_n01
```

Outputs are written under `results/telemetry/`:

- `n01_adaptive_telemetry.jsonl`
- `n01_adaptive_governance.jsonl`
- `n01_adaptive_summary.json`

The policy uses the normalized energy change between consecutive telemetry samples:

`abs(E_current - E_previous_sample) / initial_energy_scale`

The cumulative scaled energy error is retained as a diagnostic and evaluation metric. It is not used as the control signal because accumulated drift cannot be undone by reducing the timestep after the threshold has already been crossed.

Initial N01 candidate thresholds:

- Increase when scaled energy increment is at most `1e-10`.
- Maintain between `1e-10` and `1e-8`.
- Decrease at or above `1e-8`.

The adjustment factor is `2.0`. Timestep bounds are `initial_dt / 16` and `initial_dt * 16`. Telemetry sampling remains every 2 integration steps, safety checks every step, and governance decisions every 5 steps.

These thresholds are calibrated only for the first N01 experiment. Do not reuse them for other scenarios until their timestep response has been evaluated.

The adaptive runner optionally records state history for post-run analytical trajectory evaluation. History collection is enabled only for this benchmark evaluation and is not required for normal runner use.
