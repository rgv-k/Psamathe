import numpy as np

from psamathe.core.state import SimulationState
from psamathe.derived.physical import (
    angular_momentum,
    kinetic_energy,
    linear_momentum,
    pairwise_distances,
    potential_energy,
    total_energy,
)


def is_finite_state(state: SimulationState) -> bool:
    return bool(
        np.all(np.isfinite(state.mass))
        and np.all(np.isfinite(state.position))
        and np.all(np.isfinite(state.velocity))
        and np.isfinite(state.time)
    )


def minimum_separation(state: SimulationState) -> float:
    distances = pairwise_distances(state)
    upper_triangle = distances[np.triu_indices(state.n_bodies, k=1)]
    return float(np.min(upper_triangle))


def maximum_acceleration(accelerations: np.ndarray) -> float:
    accelerations = np.asarray(accelerations, dtype=np.float64)

    if accelerations.ndim != 2 or accelerations.shape[1] != 2:
        raise ValueError("accelerations must have shape (N, 2)")

    if not np.all(np.isfinite(accelerations)):
        return float("inf")

    return float(np.max(np.linalg.norm(accelerations, axis=1)))


def energy_metrics(state: SimulationState, initial_energy: float, initial_energy_scale: float) -> dict:
    current_energy = total_energy(state)
    absolute_deviation = abs(current_energy - initial_energy)
    relative_error = (
        absolute_deviation / abs(initial_energy)
        if initial_energy != 0.0
        else None
    )
    scaled_error = (
        absolute_deviation / initial_energy_scale
        if initial_energy_scale > 0.0
        else None
    )

    return {
        "kinetic_energy": kinetic_energy(state),
        "potential_energy": potential_energy(state),
        "total_energy": current_energy,
        "absolute_energy_deviation": absolute_deviation,
        "relative_energy_error": relative_error,
        "scaled_energy_error": scaled_error,
    }


def momentum_metrics(state: SimulationState, initial_momentum: np.ndarray) -> dict:
    current_momentum = linear_momentum(state)
    momentum_deviation = current_momentum - initial_momentum

    return {
        "linear_momentum": current_momentum.tolist(),
        "linear_momentum_deviation": momentum_deviation.tolist(),
        "angular_momentum": angular_momentum(state),
    }
