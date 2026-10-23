import numpy as np

from psamathe.core.state import SimulationState
from psamathe.integrators.verlet import VelocityVerletIntegrator


def zero_acceleration(state):
    return np.zeros_like(state.position)


def test_verlet_preserves_constant_velocity_when_acceleration_is_zero():
    state = SimulationState(
        mass=np.array([1.0, 2.0]),
        position=np.array([[0.0, 0.0], [1.0, 1.0]]),
        velocity=np.array([[2.0, 3.0], [-1.0, 4.0]]),
        time=0.0,
    )

    dt = 0.5
    result = VelocityVerletIntegrator().step(
        state, dt, zero_acceleration
    )

    np.testing.assert_allclose(
        result.position,
        state.position + state.velocity * dt,
    )
    np.testing.assert_allclose(result.velocity, state.velocity)
    assert result.time == dt

    # The original state must remain unchanged.
    np.testing.assert_allclose(
        state.position,
        np.array([[0.0, 0.0], [1.0, 1.0]]),
    )
