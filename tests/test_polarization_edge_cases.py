import numpy as np
import pytest
from wave_packets.polarization import Polarization

def test_rotation_180_stability():
    """
    Test stability and correctness of polarization basis and 
    state generation for wave vectors and rotations that might 
    hit edge cases (like 180 degrees).
    """
    # Case 1: Wave vector along Z
    k_z = np.array([0.0, 0.0, 1.0])
    pol_rcp_z = Polarization.RCP(k_z)
    
    # Case 2: Wave vector along -Z (effectively a 180 degree rotation)
    k_minus_z = np.array([0.0, 0.0, -1.0])
    pol_rcp_minus_z = Polarization.RCP(k_minus_z)
    
    # For RCP, the basis should flip such that the helicity is preserved
    # Check that they are normalized (sum of squares of absolute components = 1)
    assert np.isclose(np.sum(np.abs(pol_rcp_z)**2), 1.0)
    assert np.isclose(np.sum(np.abs(pol_rcp_minus_z)**2), 1.0)
    
    # The states should be orthogonal to their respective k vectors
    assert np.isclose(np.real(np.vdot(pol_rcp_z, k_z)), 0.0, atol=1e-12)
    assert np.isclose(np.real(np.vdot(pol_rcp_minus_z, k_minus_z)), 0.0, atol=1e-12)

def test_basis_consistency_near_poles():
    """
    Test that build_basis doesn't collapse when k is very close 
    to the reference vector (the 'pole' problem).
    """
    # k very close to [0,0,1]
    k_near_z = np.array([1e-9, 0.0, 1.0])
    try:
        e1, e2, k_hat = Polarization.build_basis(k_near_z)
    except Exception as e:
        pytest.fail(f"build_basis failed near pole: {e}")
        
    # Basis must be orthonormal
    assert np.isclose(np.linalg.norm(e1), 1.0)
    assert np.isclose(np.linalg.norm(e2), 1.0)
    assert np.isclose(np.dot(e1, e2), 0.0, atol=1e-12)
    assert np.isclose(np.dot(e1, k_hat), 0.0, atol=1e-12)
    assert np.isclose(np.dot(e2, k_hat), 0.0, atol=1e-12)

def test_rcp_lcp_orthogonality():
    """
    RCP and LCP for the same k should be orthogonal in the complex sense.
    """
    k = np.array([1.0, 2.0, 3.0])
    rcp = Polarization.RCP(k)
    lcp = Polarization.LCP(k)
    
    # complex dot product <rcp|lcp> = 0
    assert np.isclose(np.vdot(rcp, lcp), 0.0, atol=1e-12)
