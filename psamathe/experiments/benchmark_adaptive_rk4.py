import argparse
import json
import time
from pathlib import Path

import numpy as np

from psamathe.core.state import SimulationState
from psamathe.integrators import AdaptiveRK4Integrator
from psamathe.simulation.engine import SimulationEngine
from psamathe.physics.gravity import compute_accelerations
from psamathe.derived.physical import total_energy
from psamathe.derived.trajectory import relative_energy_error, minimum_separation_history

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "experiments" / "paper_initial_conditions_seed_0.json"
YEAR_SECONDS = 365.25 * 24 * 60 * 60


def main():
    parser = argparse.ArgumentParser(
        description="Adaptive RK4 pilot on paper seed-0 initial conditions."
    )
    parser.add_argument("--years", type=float, default=1.0)
    parser.add_argument("--dt-years", type=float, default=0.001)
    parser.add_argument("--rtol", type=float, default=1e-9)
    parser.add_argument("--atol", type=float, default=1e-12)
    parser.add_argument("--max-steps", type=int, default=1_000_000)
    args = parser.parse_args()

    if args.years <= 0 or args.dt_years <= 0:
        parser.error("--years and --dt-years must be positive")

    with INPUT.open() as f:
        data = json.load(f)

    state = SimulationState(
        mass=np.asarray(data["mass_kg"], dtype=float),
        position=np.asarray(data["position_m"], dtype=float),
        velocity=np.asarray(data["velocity_m_s"], dtype=float),
        time=0.0,
    )

    initial_energy = total_energy(state)
    integrator = AdaptiveRK4Integrator(
        rtol=args.rtol,
        atol=args.atol,
    )
    engine = SimulationEngine(
        state=state,
        integrator=integrator,
        acceleration_function=compute_accelerations,
        dt=args.dt_years * YEAR_SECONDS,
    )

    start = time.perf_counter()
    result = engine.run_adaptive(
        final_time=args.years * YEAR_SECONDS,
        record_history=True,
        max_steps=args.max_steps,
    )
    elapsed = time.perf_counter() - start

    errors = relative_energy_error(result)
    separations_km = minimum_separation_history(result) / 1000.0
    final_state = SimulationState(
        mass=result.mass,
        position=result.position[-1],
        velocity=result.velocity[-1],
        time=float(result.time[-1]),
    )
    timesteps_years = np.diff(result.time) / YEAR_SECONDS

    print("Psamathe Adaptive RK4 pilot")
    print("Initial conditions: paper seed 0 (full 3D)")
    print("Method: step-doubling adaptive RK4; not the paper's RL policy")
    print(f"Requested duration (years): {args.years:.8g}")
    print(f"Actual duration (years): {result.time[-1] / YEAR_SECONDS:.8g}")
    print(f"Initial timestep cap (years): {args.dt_years:.8g}")
    print(f"Relative tolerance: {args.rtol:.3e}")
    print(f"Absolute tolerance: {args.atol:.3e}")
    print(f"Accepted steps: {len(result.time) - 1}")
    print(f"Smallest accepted timestep (years): {np.min(timesteps_years):.8e}")
    print(f"Largest accepted timestep (years): {np.max(timesteps_years):.8e}")
    print(f"Initial total energy (J): {initial_energy:.8e}")
    print(f"Final total energy (J): {total_energy(final_state):.8e}")
    print(f"Maximum absolute relative energy error: {np.max(errors):.8e}")
    print(f"Final absolute relative energy error: {errors[-1]:.8e}")
    print(f"Minimum body separation (km): {np.min(separations_km):.8e}")
    print(f"Wall-clock runtime (s): {elapsed:.6f}")


if __name__ == "__main__":
    main()
