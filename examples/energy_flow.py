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
from wave_packets.riemann_silberstein import RiemannSilberstein
from wave_packets.visualization import WaveVisualizer

def run():
    print("--- Analiza 9 i 10: Przepływ energii i gęstość Riemanna-Silbersteina ---")
    r, X, Z = SpaceTimeGrid.create_2d_xz_grid(x_max=6e-6, z_max=6e-6, size=100)
    
    # Interferencja z asymetrią (różne amplitudy) dla ciekawszego przepływu energii
    theta = np.deg2rad(25)
    k1 = np.array([K0 * np.sin(theta), 0, K0 * np.cos(theta)])
    k2 = np.array([-K0 * np.sin(theta), 0, K0 * np.cos(theta)])
    
    pol1 = Polarization.linear(k1, alpha=np.pi/4) # Liniowa pod kątem
    pol2 = Polarization.RCP(k2)                   # Kołowa
    
    packet1 = PlaneWavePacket(k1, pol1, amplitude=1.0, sigma=5e-6)
    packet2 = PlaneWavePacket(k2, pol2, amplitude=0.8, sigma=5e-6)
    
    interference = Interference([packet1, packet2])
    E, B, F_rs = interference.field(r, t=0)
    
    # Gęstość Riemanna-Silbersteina
    rs_density = RiemannSilberstein.energy_density(F_rs)
    visualizer = WaveVisualizer(X, Z)
    visualizer.plot_rs_density(rs_density)
    
    # Wektor Poyntinga (uśredniony w czasie)
    S = Poynting.vector(E, B, time_averaged=True)
    Sx, Sz = S[0, :, :], S[2, :, :]
    intensity = Poynting.intensity(E, B)
    
    visualizer.plot_poynting(Sx, Sz, intensity, title="Strumień Wektora Poyntinga (Linie przepływu energii)")

if __name__ == "__main__":
    run()
