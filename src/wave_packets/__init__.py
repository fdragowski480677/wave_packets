"""
Core library for Electromagnetic Wave Packet Simulation.
"""

from . import constants
from .wavepacket import PlaneWavePacket, SpaceTimeGrid
from .interference import Interference
from .polarization import Polarization
from .physics.poynting import Poynting
from .physics.rs_vector import RiemannSilberstein

__all__ = [
    "constants",
    "SpaceTimeGrid",
    "Interference",
    "Polarization",
    "Poynting",
    "RiemannSilberstein",
    "PlaneWavePacket",
]
