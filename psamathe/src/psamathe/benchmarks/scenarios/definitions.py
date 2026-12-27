from dataclasses import dataclass
from math import pi, sqrt
from typing import Callable

import numpy as np


G_SI = 6.67430e-11
M_SUN = 1.98847e30
M_EARTH = 5.9722e24
AU = 1.495978707e11


@dataclass(frozen=True)
class BenchmarkScenario:
    scenario_id: str
    name: str
    masses: np.ndarray
    positions: np.ndarray
    velocities: np.ndarray
    gravitational_constant: float
    units: str
    duration: float
    dt: float
    reference_type: str
    description: str

    @property
    def n_bodies(self) -> int:
        return len(self.masses)

    def initial_conditions(self) -> dict:
        return {
            "scenario_id": self.scenario_id,
            "name": self.name,
            "masses": self.masses.tolist(),
            "positions": self.positions.tolist(),
            "velocities": self.velocities.tolist(),
            "gravitational_constant": self.gravitational_constant,
            "units": self.units,
            "duration": self.duration,
            "dt": self.dt,
            "reference_type": self.reference_type,
        }


def _com_frame(masses, positions, velocities):
    masses = np.asarray(masses, dtype=np.float64)
    positions = np.asarray(positions, dtype=np.float64)
    velocities = np.asarray(velocities, dtype=np.float64)
    total_mass = masses.sum()
    positions = positions - np.sum(masses[:, None] * positions, axis=0) / total_mass
    velocities = velocities - np.sum(masses[:, None] * velocities, axis=0) / total_mass
    return masses, positions, velocities


def _two_body_from_relative(m1, m2, relative_position, relative_velocity):
    total = m1 + m2
    positions = np.array([
        -m2 / total * np.asarray(relative_position, dtype=float),
        m1 / total * np.asarray(relative_position, dtype=float),
    ])
    velocities = np.array([
        -m2 / total * np.asarray(relative_velocity, dtype=float),
        m1 / total * np.asarray(relative_velocity, dtype=float),
    ])
    return np.array([m1, m2], dtype=float), positions, velocities


def _scenario(sid, name, masses, positions, velocities, g, units, duration, dt, ref, description):
    masses, positions, velocities = _com_frame(masses, positions, velocities)
    return BenchmarkScenario(
        scenario_id=sid,
        name=name,
        masses=masses,
        positions=positions,
        velocities=velocities,
        gravitational_constant=float(g),
        units=units,
        duration=float(duration),
        dt=float(dt),
        reference_type=ref,
        description=description,
    )


def n01_earth_sun():
    e = 0.0167
    a = AU
    total = M_SUN + M_EARTH
    rp = a * (1 - e)
    vp = sqrt(G_SI * total * (1 + e) / (a * (1 - e)))
    masses, positions, velocities = _two_body_from_relative(
        M_SUN, M_EARTH, [rp, 0.0], [0.0, vp]
    )
    period = 2 * pi * sqrt(a**3 / (G_SI * total))
    return _scenario(
        "N01", "Earth-Sun eccentric two-body orbit", masses, positions, velocities,
        G_SI, "SI", 10 * period, period / 200, "analytical_kepler",
        "Earth-like orbit initialized at perihelion with eccentricity 0.0167.",
    )


def n02_circular_binary():
    m, a, g = 1.0, 1.0, 1.0
    speed = sqrt(g * m / (2 * a))
    masses = [m, m]
    positions = [[-a / 2, 0], [a / 2, 0]]
    velocities = [[0, -speed], [0, speed]]
    period = 2 * pi * sqrt(a**3 / (g * (2 * m)))
    return _scenario(
        "N02", "Circular equal-mass binary", masses, positions, velocities,
        g, "normalized", 20 * period, period / 200, "analytical_kepler",
        "Equal-mass circular binary with unit separation.",
    )


def n03_eccentric_binary():
    m1, m2, a, e, g = 1.5, 0.5, 1.0, 0.6, 1.0
    rp = a * (1 - e)
    vp = sqrt(g * (m1 + m2) * (1 + e) / (a * (1 - e)))
    masses, positions, velocities = _two_body_from_relative(
        m1, m2, [rp, 0.0], [0.0, vp]
    )
    period = 2 * pi * sqrt(a**3 / (g * (m1 + m2)))
    return _scenario(
        "N03", "Eccentric unequal-mass binary", masses, positions, velocities,
        g, "normalized", 20 * period, period / 500, "analytical_kepler",
        "Unequal-mass Kepler ellipse initialized at periapsis, e=0.6.",
    )


def n04_figure_eight():
    masses = [1, 1, 1]
    positions = [
        [-0.97000436, 0.24308753],
        [0.97000436, -0.24308753],
        [0, 0],
    ]
    velocities = [
        [0.466203685, 0.43236573],
        [0.466203685, 0.43236573],
        [-0.93240737, -0.86473146],
    ]
    period = 6.32591398
    return _scenario(
        "N04", "Three-body Figure Eight", masses, positions, velocities,
        1.0, "normalized", 20 * period, period / 500, "converged_amuse",
        "Equal-mass periodic figure-eight orbit using established initial conditions.",
    )


def n05_hierarchical_triple():
    g = 1.0
    m1 = m2 = 1.0
    m3 = 0.1
    inner_a = 1.0
    outer_a = 5.0
    outer_e = 0.1
    inner_speed = sqrt(g * (m1 + m2) / inner_a)
    inner_positions = np.array([[-0.5, 0.0], [0.5, 0.0]])
    inner_velocities = np.array([[0.0, -inner_speed / 2], [0.0, inner_speed / 2]])
    outer_r = outer_a * (1 - outer_e)
    outer_v = sqrt(g * (m1 + m2 + m3) * (1 + outer_e) / (outer_a * (1 - outer_e)))
    total = m1 + m2 + m3
    inner_com_r = -m3 / total * np.array([outer_r, 0.0])
    outer_r_vec = (m1 + m2) / total * np.array([outer_r, 0.0])
    inner_com_v = -m3 / total * np.array([0.0, outer_v])
    outer_v_vec = (m1 + m2) / total * np.array([0.0, outer_v])
    positions = inner_positions + inner_com_r
    velocities = inner_velocities + inner_com_v
    positions = np.vstack([positions, outer_r_vec])
    velocities = np.vstack([velocities, outer_v_vec])
    inner_period = 2 * pi * sqrt(inner_a**3 / (g * (m1 + m2)))
    return _scenario(
        "N05", "Hierarchical triple system", [m1, m2, m3], positions, velocities,
        g, "normalized", 50 * inner_period, inner_period / 500, "converged_amuse",
        "Circular equal-mass inner binary with eccentric outer Jacobi orbit at periapsis.",
    )


def n06_unequal_mass_four_body():
    masses = np.array([10.0, 1.0, 0.5, 0.1])
    positions = np.array([[-1, 0], [1, 0], [0, 1.5], [0, -2]], dtype=float)
    velocities = np.array([[0, 0.1], [0, -0.5], [-0.4, 0], [2, 0]], dtype=float)
    total_mass = masses.sum()
    dyn_time = sqrt(1.0 / total_mass)
    return _scenario(
        "N06", "Unequal-mass four-body system", masses, positions, velocities,
        1.0, "normalized", 100 * dyn_time, dyn_time / 200, "converged_amuse",
        "Asymmetric synthetic stress configuration with frozen raw velocities and COM correction.",
    )


def n07_close_encounter():
    masses, positions, velocities = _two_body_from_relative(
        1.0, 1.0, [-10.0, 0.1], [1.0, 0.0]
    )
    return _scenario(
        "N07", "Close gravitational encounter", masses, positions, velocities,
        1.0, "normalized", 25.0, 0.005, "analytical_kepler",
        "Hyperbolic two-body encounter with unit incoming speed and impact parameter 0.1.",
    )


def n08_binary_single_scattering():
    g = 1.0
    binary_speed = sqrt(g / 2)
    masses = np.array([1.0, 1.0, 1.0])
    positions = np.array([[-0.5, 0.0], [0.5, 0.0], [-10.0, 2.0]])
    velocities = np.array([[0.0, -binary_speed], [0.0, binary_speed], [1.0, 0.0]])
    return _scenario(
        "N08", "Binary-single scattering", masses, positions, velocities,
        g, "normalized", 30.0, 0.01, "converged_amuse",
        "Circular equal-mass binary and incoming unit-mass intruder; frozen binary phase and impact parameter.",
    )


def n09_near_collision():
    masses, positions, velocities = _two_body_from_relative(
        1.0, 1.0, [-5.0, 1e-3], [0.2, 0.0]
    )
    return _scenario(
        "N09", "Near-radial bound-encounter stress test", masses, positions, velocities,
        1.0, "normalized", 20.0, 0.0005, "analytical_kepler",
        "Unsoftened near-radial bound two-body encounter with impact parameter 1e-3; retained as a numerical stress test. Initial conditions are unchanged.",
    )


def n10_perturbed_figure_eight():
    base = n04_figure_eight()
    velocities = base.velocities.copy()
    velocities[0] += np.array([0.0, 1e-4])
    masses, positions, velocities = _com_frame(
        base.masses, base.positions, velocities
    )
    return _scenario(
        "N10", "Perturbed three-body Figure Eight", masses, positions, velocities,
        1.0, "normalized", base.duration, base.dt, "converged_perturbed",
        "Figure-eight initial state with a 1e-4 velocity perturbation and COM momentum correction.",
    )


_SCENARIO_BUILDERS: dict[str, Callable[[], BenchmarkScenario]] = {
    "N01": n01_earth_sun,
    "N02": n02_circular_binary,
    "N03": n03_eccentric_binary,
    "N04": n04_figure_eight,
    "N05": n05_hierarchical_triple,
    "N06": n06_unequal_mass_four_body,
    "N07": n07_close_encounter,
    "N08": n08_binary_single_scattering,
    "N09": n09_near_collision,
    "N10": n10_perturbed_figure_eight,
}


def get_scenario(scenario_id: str) -> BenchmarkScenario:
    try:
        return _SCENARIO_BUILDERS[scenario_id.upper()]()
    except KeyError as exc:
        raise ValueError(f"Unknown benchmark scenario: {scenario_id}") from exc


def get_all_scenarios() -> list[BenchmarkScenario]:
    return [builder() for builder in _SCENARIO_BUILDERS.values()]
