import numpy as np

from psamathe.core.state import SimulationState
from psamathe.integrators.verlet import VelocityVerletIntegrator
from psamathe.simulation.engine import SimulationEngine


def zero_acceleration(state):
    return np.zeros_like(state.position)


def test_engine_records_fixed_step_timestamps():
    state = SimulationState(
        mass=np.array([1.0, 2.0]),
        position=np.array([[0.0, 0.0], [1.0, 1.0]]),
        velocity=np.array([[2.0, 0.0], [0.0, 1.0]]),
        time=0.0,
    )

    engine = SimulationEngine(
        state=state,
        integrator=VelocityVerletIntegrator(),
        acceleration_function=zero_acceleration,
        dt=0.25,
    )

    result = engine.run(4, record_history=True)

    np.testing.assert_allclose(
        result.time,
        np.array([0.0, 0.25, 0.50, 0.75, 1.0]),
    )
    np.testing.assert_allclose(
        result.position[-1],
        state.position + state.velocity * 1.0,
    )


def test_adaptive_engine_reaches_exact_final_time():
    from psamathe.integrators import AdaptiveRK4Integrator

    state = SimulationState(
        mass=np.array([1.0, 2.0]),
        position=np.array([[0.0, 0.0], [1.0, 1.0]]),
        velocity=np.array([[2.0, 0.0], [0.0, 1.0]]),
        time=0.0,
    )
    engine = SimulationEngine(
        state=state,
        integrator=AdaptiveRK4Integrator(),
        acceleration_function=zero_acceleration,
        dt=0.3,
    )

    result = engine.run_adaptive(1.0, record_history=True)

    assert result.time[0] == 0.0
    assert result.time[-1] == 1.0
    assert np.all(np.diff(result.time) > 0)
    np.testing.assert_allclose(
        result.position[-1],
        state.position + state.velocity * 1.0,
    )


def test_adaptive_engine_rejects_fixed_step_integrator():
    engine = SimulationEngine(
        state=SimulationState(
            mass=np.array([1.0, 2.0]),
            position=np.array([[0.0, 0.0], [1.0, 1.0]]),
            velocity=np.array([[1.0, 0.0], [0.0, 1.0]]),
            time=0.0,
        ),
        integrator=VelocityVerletIntegrator(),
        acceleration_function=zero_acceleration,
        dt=0.1,
    )

    import pytest

    with pytest.raises(TypeError):
        engine.run_adaptive(1.0)
