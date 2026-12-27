# Telemetry monitoring-overhead assessment

Run from the project root:

```bash
python -m psamathe.benchmarks.overhead
```

The default assessment uses N01 (Earth-Sun), RK4, the scenario's full configured duration, 3 warm-up pairs, and 30 measured pairs. Baseline and monitored execution order alternates between pairs. The monitored condition includes safety checks every integration step, full telemetry snapshots every 2 steps, and JSONL logging.

The result is written to `results/telemetry_overhead.json`.

For a short smoke test:

```bash
python -m psamathe.benchmarks.overhead --steps 20 --repetitions 2 --warmups 1 --output results/telemetry_overhead_smoke.json
```

The output reports median and p95 execution times, median-based and paired overhead percentages, raw timings, and whether final position, velocity, and simulation time are identical between conditions. Run the full default assessment on the target machine before interpreting the overhead figure.
