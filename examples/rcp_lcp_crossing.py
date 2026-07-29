import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from wave_packets.constants import K0
from wave_packets.polarization import Polarization
from wave_packets.wavepacket import PlaneWavePacket
from wave_packets.interference import Interference
from wave_packets.analysis import SpaceTimeGrid
from wave_packets.poynting import Poynting
from wave_packets.visualization import WaveVisualizer

def run():
    print("--- Analiza 7b: Przecięcie wiązek RCP i LCP (Tekstury polaryzacji) ---")
    # Zmniejszamy obszar, by dokładnie widzieć pojedyncze elipsy
    r, X, Z = SpaceTimeGrid.create_2d_xz_grid(x_max=4e-6, z_max=4e-6, size=80)
    
    theta = np.deg2rad(20)
    k1 = np.array([K0 * np.sin(theta), 0, K0 * np.cos(theta)])
    k2 = np.array([-K0 * np.sin(theta), 0, K0 * np.cos(theta)])
    
    # Dynamicznie generowane bazy i stany!
    pol1 = Polarization.RCP(k1)
    pol2 = Polarization.LCP(k2)
    
    packet1 = PlaneWavePacket(k1, pol1, sigma=10e-6)
    packet2 = PlaneWavePacket(k2, pol2, sigma=10e-6)
    
    interference = Interference([packet1, packet2])
    
    E, B, _ = interference.field(r, t=0)
    
    # Składowe E na płaszczyźnie do rysowania elips
    Ex, Ey = E[0, :, :], E[1, :, :]

    # Natężenie (prawie jednorodne, brak klasycznych prążków w typowym sensie!)
    intensity = Poynting.intensity(E, B)
    
    visualizer = WaveVisualizer(X, Z)
    visualizer.plot_intensity(intensity, title="Natężenie RCP + LCP (Zanikanie klasycznych prążków)")
    visualizer.plot_polarization_map(Ex, Ey, step=6, title="Przestrzenna tekstura polaryzacji (RCP + LCP)")

if __name__ == "__main__":
    run()
