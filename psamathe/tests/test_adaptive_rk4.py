import numpy as np
import pytest

from psamathe.core.state import SimulationState
from psamathe.integrators import AdaptiveRK4Integrator


def zero_acceleration(state):
    return np.zeros_like(state.position)


def make_state():
    return SimulationState(
        mass=np.array([1.0, 2.0]),
        position=np.array([[0.0, 0.0], [1.0, 1.0]]),
        velocity=np.array([[2.0, 3.0], [-1.0, 4.0]]),
        time=0.0,
    )


def test_adaptive_rk4_preserves_constant_velocity():
    state = make_state()
    original_position = state.position.copy()
    original_velocity = state.velocity.copy()

    integrator = AdaptiveRK4Integrator()
    result = integrator.step(state, 0.5, zero_acceleration)

    np.testing.assert_allclose(
        result.position,
        original_position + original_velocity * 0.5,
    )
    np.testing.assert_allclose(result.velocity, original_velocity)
    assert result.time == pytest.approx(0.5)
    assert integrator.last_error_norm == 0.0
    assert integrator.last_suggested_dt is not None


def test_adaptive_rk4_rejects_invalid_timestep():
    integrator = AdaptiveRK4Integrator()

    with pytest.raises(ValueError):
        integrator.step(make_state(), 0.0, zero_acceleration)


def test_adaptive_rk4_does_not_modify_input_state():
    state = make_state()
    original_position = state.position.copy()
    original_velocity = state.velocity.copy()

    AdaptiveRK4Integrator().step(state, 0.25, zero_acceleration)

    np.testing.assert_array_equal(state.position, original_position)
    np.testing.assert_array_equal(state.velocity, original_velocity)
    assert state.time == 0.0
