"""
Core library for Electromagnetic Wave Packet Simulation.
"""

from . import constants
from .analysis import SpaceTimeGrid
from .interference import Interference
from .polarization import Polarization
from .poynting import Poynting
from .riemann_silberstein import RiemannSilberstein
from .wavepacket import PlaneWavePacket

__all__ = [
    "constants",
    "SpaceTimeGrid",
    "Interference",
    "Polarization",
    "Poynting",
    "RiemannSilberstein",
    "PlaneWavePacket",
]
