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
    print("--- Analiza 3 i 4: Interferencja dwóch fal (prążki) ---")
    r, X, Z = SpaceTimeGrid.create_2d_xz_grid(x_max=10e-6, z_max=10e-6, size=200)
    
    # Kąt przecięcia wiązek (+- 15 stopni)
    theta = np.deg2rad(15)
    
    k1 = np.array([K0 * np.sin(theta), 0, K0 * np.cos(theta)])
    k2 = np.array([-K0 * np.sin(theta), 0, K0 * np.cos(theta)])
    
    # Obie fale spolaryzowane liniowo prostopadle do płaszczyzny XZ (wzdłuż Y) 
    # To daje maksymalny kontrast prążków interferencyjnych
    pol1 = np.array([0, 1, 0])
    pol2 = np.array([0, 1, 0])
    
    # Szerokie pakiety, by zachowywały się jak fale płaskie
    packet1 = PlaneWavePacket(k1, pol1, sigma=10e-6)
    packet2 = PlaneWavePacket(k2, pol2, sigma=10e-6)
    
    interference = Interference([packet1, packet2])
    
    E, B, _ = interference.field(r, t=0)
    intensity = Poynting.intensity(E, B)
    
    # Faza całkowita (dla składowej Ey)
    Ey = E[1, :, :]
    
    visualizer = WaveVisualizer(X, Z)
    visualizer.plot_intensity(intensity, title="Interferencja wiązek niekolinearnych - Prążki")
    visualizer.plot_phase(Ey, title="Mapa fazy w obszarze interferencji")

if __name__ == "__main__":
    run()
