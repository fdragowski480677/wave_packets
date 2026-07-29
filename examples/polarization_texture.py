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
    print("--- Analiza 8: Mapy parametrów Stokesa dla pola interferencyjnego ---")
    r, X, Z = SpaceTimeGrid.create_2d_xz_grid(x_max=6e-6, z_max=6e-6, size=100)
    theta = np.deg2rad(25)
    
    k1 = np.array([K0 * np.sin(theta), 0, K0 * np.cos(theta)])
    k2 = np.array([-K0 * np.sin(theta), 0, K0 * np.cos(theta)])
    
    pol1 = Polarization.RCP(k1)
    pol2 = Polarization.LCP(k2)
    
    p1 = PlaneWavePacket(k1, pol1, sigma=10e-6)
    p2 = PlaneWavePacket(k2, pol2, sigma=10e-6)
    
    interf = Interference([p1, p2])
    E, _, _ = interf.field(r, t=0)
    
    Ex, Ey = E[0, :, :], E[1, :, :]
    S0, S1, S2, S3 = Polarization.stokes_parameters(Ex, Ey)
    
    visualizer = WaveVisualizer(X, Z)
    visualizer.plot_stokes_maps(S0, S1, S2, S3)

if __name__ == "__main__":
    run()
