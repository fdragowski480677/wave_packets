import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from wave_packets.constants import K0, C
from wave_packets.polarization import Polarization
from wave_packets.wavepacket import PlaneWavePacket
from wave_packets.analysis import SpaceTimeGrid
from wave_packets.poynting import Poynting
from wave_packets.visualization import WaveVisualizer

def run():
    print("--- Obwiednia Gaussowska w ewolucji czasowej ---")
    r, X, Z = SpaceTimeGrid.create_2d_xz_grid(x_max=20e-6, z_max=20e-6, size=120)
    k_vec = np.array([0, 0, K0])
    pol = Polarization.linear(k_vec, alpha=0)
    
    packet = PlaneWavePacket(k_vec, pol, sigma=2e-6, r0=np.array([0, 0, -5e-6]))
    
    visualizer = WaveVisualizer(X, Z)
    for t_step in [0, 15e-15, 30e-15]:
        E, B = packet.field(r, t=t_step)
        intensity = Poynting.intensity(E, B)
        visualizer.plot_intensity(intensity, title=f"Propagacja pakietu dla t = {t_step*1e15:.1f} fs")

if __name__ == "__main__":
    run()
