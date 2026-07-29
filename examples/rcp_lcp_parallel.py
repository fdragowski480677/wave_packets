import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from wave_packets.constants import K0
from wave_packets.polarization import Polarization
from wave_packets.wavepacket import PlaneWavePacket
from wave_packets.interference import Interference
from wave_packets.analysis import SpaceTimeGrid
from wave_packets.visualization import WaveVisualizer

def run():
    print("--- Analiza 7a: Kolinearne RCP + LCP (Superpozycja do polaryzacji liniowej) ---")
    r, X, Z = SpaceTimeGrid.create_2d_xz_grid(x_max=4e-6, z_max=4e-6, size=60)
    k_vec = np.array([0, 0, K0])
    
    pol_rcp = Polarization.RCP(k_vec)
    pol_lcp = Polarization.LCP(k_vec)
    
    p1 = PlaneWavePacket(k_vec, pol_rcp, sigma=10e-6)
    p2 = PlaneWavePacket(k_vec, pol_lcp, sigma=10e-6)
    
    interf = Interference([p1, p2])
    E, B, _ = interf.field(r, t=0)
    
    Ex, Ey = E[0, :, :], E[1, :, :]
    visualizer = WaveVisualizer(X, Z)
    visualizer.plot_polarization_map(Ex, Ey, step=5, title="Polaryzacja wypadkowa dla kolinearnych RCP + LCP")

if __name__ == "__main__":
    run()
