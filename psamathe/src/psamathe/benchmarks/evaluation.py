import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def evaluate_results(results_file, output_dir=None):
    results_path = Path(results_file)
    output_path = Path(output_dir) if output_dir else results_path.parent
    output_path.mkdir(parents=True, exist_ok=True)

    records = json.loads(results_path.read_text(encoding="utf-8"))
    groups = defaultdict(list)
    for record in records:
        key = (
            record["scenario_id"],
            record["integrator"],
            record["dt"],
            record["resolution_level"],
        )
        groups[key].append(record)

    rows = []
    for (scenario_id, integrator, dt, level), group in sorted(groups.items()):
        energy_errors = [
            r["relative_energy_error"] for r in group
            if r["relative_energy_error"] is not None
        ]
        runtimes = [r["wall_time_seconds"] for r in group]
        momentum = [r["momentum_deviation"] for r in group]
        rows.append({
            "scenario_id": scenario_id,
            "integrator": integrator,
            "dt": dt,
            "resolution_level": level,
            "repetitions": len(group),
            "completed": sum(r["status"] == "completed" for r in group),
            "failed": sum(r["status"] != "completed" for r in group),
            "mean_relative_energy_error": (
                float(np.mean(energy_errors)) if energy_errors else None
            ),
            "std_relative_energy_error": (
                float(np.std(energy_errors)) if energy_errors else None
            ),
            "mean_momentum_deviation": float(np.mean(momentum)),
            "mean_wall_time_seconds": float(np.mean(runtimes)),
            "std_wall_time_seconds": float(np.std(runtimes)),
        })

    csv_path = output_path / "benchmark_evaluation.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)

    report = {
        "total_runs": len(records),
        "completed_runs": sum(r["status"] == "completed" for r in records),
        "failed_runs": sum(r["status"] != "completed" for r in records),
        "groups": len(rows),
        "evaluation_file": str(csv_path),
        "interpretation": (
            "Completion status indicates execution only. It does not establish "
            "scientific accuracy; inspect energy drift, convergence and reference "
            "trajectory errors before accepting a scenario/integrator result."
        ),
    }
    (output_path / "evaluation_summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report
