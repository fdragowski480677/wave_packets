import numpy as np

from wave_packets.polarization import Polarization


def test_rotate_about_axis_by_pi_flips_perpendicular_vector():
    vec = np.array([1.0, 0.0, 0.0])
    axis = np.array([0.0, 0.0, 1.0])

    rotated = Polarization.rotate_about_axis(vec, axis, np.pi)

    assert np.allclose(rotated, np.array([-1.0, 0.0, 0.0]), atol=1e-12)


def test_rotate_about_axis_by_pi_preserves_axis_parallel_component():
    vec = np.array([0.0, 0.0, 2.5])
    axis = np.array([0.0, 0.0, 1.0])

    rotated = Polarization.rotate_about_axis(vec, axis, np.pi)

    assert np.allclose(rotated, vec, atol=1e-12)


def test_rotate_about_axis_rejects_zero_axis():
    vec = np.array([1.0, 0.0, 0.0])

    try:
        Polarization.rotate_about_axis(vec, np.array([0.0, 0.0, 0.0]), np.pi)
    except ValueError as exc:
        assert "Oś obrotu" in str(exc)
    else:
        raise AssertionError("Expected ValueError for zero rotation axis")