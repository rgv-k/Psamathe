# B3 Adaptive Timestep Governance

The first B3 implementation is a deterministic, rule-based controller. It adjusts only the integration timestep.

## Decision policy

The controller reads the latest telemetry snapshot and evaluates `physical.scaled_energy_error`:

- At or below `energy_error_increase_threshold`: propose increasing `dt` by the adjustment factor.
- At or above `energy_error_decrease_threshold`: propose decreasing `dt` by the adjustment factor.
- Between the thresholds: maintain the current `dt`.
- If the latest safety result is false: propose decreasing `dt`.
- If the energy error is unavailable: maintain the current `dt`.

The adjustment factor defaults to 2.0. The thresholds are deliberately required configuration values; they are not universal constants and have not yet been calibrated across the benchmark scenarios.

## Governance and sampling

Defaults preserve the Phase 1 decisions:

- Safety check: every integration step.
- Full telemetry snapshot: every 2 integration steps.
- Governance decision: every 5 integration steps.

The governance loop uses the most recent full telemetry snapshot. Because the intervals differ, a decision may use a snapshot up to four integration steps old. The record stores the observation step and its age. This is intentional and makes the sampling/decision separation explicit.

## Fixed simulation horizon

`AdaptiveSimulationRunner.run(duration)` runs to the requested physical duration. When the remaining duration is shorter than the current timestep, the final integration step is shortened without changing the controller's configured timestep.

## Independent validation

The controller only proposes an action. `TimestepActionValidator` checks finite positive values, fixed minimum/maximum bounds, maximum multiplicative change, and consistency between action and proposed value. Only accepted proposals are passed to `SimulationControl.apply_validated_update`.

## Example

```python
constraints = TimestepConstraints(
    dt_min=dt_initial / 16,
    dt_max=dt_initial * 16,
    max_change_factor=2.0,
)

control = SimulationControl(engine, constraints)
controller = TimestepController(
    TimestepPolicyConfig(
        energy_error_increase_threshold=1e-8,
        energy_error_decrease_threshold=1e-5,
        adjustment_factor=2.0,
    )
)

runner = AdaptiveSimulationRunner(
    engine=engine,
    control=control,
    controller=controller,
    validator=TimestepActionValidator(),
    constraints=constraints,
    telemetry_config=TelemetryConfig(
        sampling_interval_steps=2,
        safety_check_interval_steps=1,
    ),
    governance_config=GovernanceConfig(governance_interval_steps=5),
    scenario_id="N01",
)

result = runner.run(duration=simulation_duration)
```

The threshold values in this example are illustrative only. They must be selected and evaluated for the relevant scenario and integrator before scientific conclusions are drawn.

## Output

- `results/telemetry/runtime.jsonl`
- `results/telemetry/governance.jsonl`

Each governance record links the observation, proposal, validation result, whether an update was applied, and resulting timestep.


## Energy-drift control signal

When telemetry provides `physical.scaled_energy_increment`, the controller uses the normalized energy change between consecutive telemetry samples. This avoids repeatedly reacting to already-accumulated global energy drift after a timestep reduction. The cumulative `scaled_energy_error` remains recorded for scientific monitoring and post-run evaluation.

The runner computes the increment as `abs(E_current - E_previous_sample) / initial_energy_scale`. If no increment is available, the controller maintains the current timestep. The validator still independently checks every proposed update against timestep bounds and the maximum change factor.
