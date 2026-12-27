# Telemetry overhead component breakdown

Run from the project root:

```bash
python -m psamathe.benchmarks.overhead_breakdown
```

The default experiment uses N01, RK4, 30 measured repetitions per mode, 3 warm-ups per mode, and telemetry sampling every 2 integration steps. Results are written to `results/telemetry/overhead_breakdown.json`.

The four modes are:

1. `baseline`: integration only.
2. `safety_only`: integration plus finite-state and finite-acceleration safety checks every step.
3. `collection_no_logging`: safety checks every step plus full telemetry collection every 2 steps, without file output.
4. `full_telemetry`: the same safety checks and collection, plus JSONL logging.

Engine and collector initialization are excluded from the timed region. The full-telemetry mode uses the existing JSONL logger implementation. Mode order alternates between forward and reverse to reduce systematic order bias. Every mode starts from the same scenario state; final states are compared exactly.

Optional arguments:

```bash
python -m psamathe.benchmarks.overhead_breakdown --repetitions 30 --warmups 3 --scenario N01
```

For a short smoke run:

```bash
python -m psamathe.benchmarks.overhead_breakdown --repetitions 2 --warmups 1 --steps 8 --output results/telemetry/overhead_breakdown_smoke.json
```

The original end-to-end assessment remains unchanged. This breakdown is a separate diagnostic experiment, not a replacement for it.
