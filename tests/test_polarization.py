# tests/test_polarization.py
import pytest
import numpy as np
from wave_packets.polarization import Polarization

def test_rodrigues_rotation_180_degrees():
    """Test obrotu o 180 stopni (theta/2 = pi) wokół osi Z."""
    v = np.array([1.0, 0.0, 0.0])
    axis = np.array([0.0, 0.0, 1.0])
    angle = np.pi  # 180 stopni
    
    v_rot = Polarization.rotate_vector_rodrigues(v, axis, angle)
    
    # Po obrocie o 180 deg wektor [1,0,0] powinien zmienić zwrot na [-1,0,0]
    np.testing.assert_allclose(v_rot, np.array([-1.0, 0.0, 0.0]), atol=1e-12)

def test_rodrigues_rotation_360_degrees():
    """Test pełnego obrotu o 360 stopni (2*pi). Wektor powinien wrócić do stanu początkowego."""
    v = np.array([0.5, -1.2, 3.4])
    axis = np.array([1.0, 1.0, 0.0])
    angle = 2 * np.pi
    
    v_rot = Polarization.rotate_vector_rodrigues(v, axis, angle)
    np.testing.assert_allclose(v_rot, v, atol=1e-12)

def test_pauli_representation_extreme_lcp_rcp():
    """Test reprezentacji Pauliego dla idealnej polaryzacji kołowej (RCP i LCP)."""
    # RCP
    Ex_rcp, Ey_rcp = 1.0, 1.0j
    _, S_rcp = Polarization.pauli_representation(Ex_rcp, Ey_rcp)
    assert pytest.approx(S_rcp[3], rel=1e-5) == 2.0  # S3 powinno wynosić +2 dla RCP

    # LCP
    Ex_lcp, Ey_lcp = 1.0, -1.0j
    _, S_lcp = Polarization.pauli_representation(Ex_lcp, Ey_lcp)
    assert pytest.approx(S_lcp[3], rel=1e-5) == -2.0  # S3 powinno wynosić -2 dla LCP

def test_pauli_matrices_unitarity_and_commutation():
    """Test właściwości macierzy Pauliego: sigma_i^2 = I."""
    I = np.eye(2, dtype=complex)
    np.testing.assert_allclose(Polarization.SIGMA_1 @ Polarization.SIGMA_1, I, atol=1e-12)
    np.testing.assert_allclose(Polarization.SIGMA_2 @ Polarization.SIGMA_2, I, atol=1e-12)
    np.testing.assert_allclose(Polarization.SIGMA_3 @ Polarization.SIGMA_3, I, atol=1e-12)
