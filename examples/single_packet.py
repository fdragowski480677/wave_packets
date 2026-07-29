import numpy as np
import sys
import os

# Dodanie ścieżki nadrzędnej, aby importy działały przy uruchamianiu bezpośrednim
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from wave_packets.constants import K0
from wave_packets.polarization import Polarization
from wave_packets.wavepacket import PlaneWavePacket
from wave_packets.analysis import SpaceTimeGrid
from wave_packets.poynting import Poynting
from wave_packets.visualization import WaveVisualizer

def run():
    print("--- Analiza 1 i 2: Pojedynczy pakiet Gaussowski ---")
    r, X, Z = SpaceTimeGrid.create_2d_xz_grid(size=150)
    
    # K wzdłuż osi Z
    k_vec = np.array([0, 0, K0])
    
    # Polaryzacja liniowa (Ex)
    pol = Polarization.linear(k_vec, alpha=0)
    
    # Pakiet falowy (skupiony przestrzennie)
    packet = PlaneWavePacket(k_vec, pol, amplitude=1.0, sigma=2e-6)
    
    # Czas t = 0 (centrum propagacji)
    E, B = packet.field(r, t=0)
    
    # Obliczenie natężenia i fazy
    intensity = Poynting.intensity(E, B)
    
    # Wyciągamy składową Ex do wizualizacji fazy
    Ex = E[0, :, :]
    
    visualizer = WaveVisualizer(X, Z)
    visualizer.plot_intensity(intensity, title="Pakiet Gaussowski - Natężenie (t=0)")
    visualizer.plot_phase(Ex, title="Pakiet Gaussowski - Faza Re(Ex)")
    visualizer.plot_3d_surface(intensity, title="Pakiet Gaussowski - Profil Natężenia (t=0)")

if __name__ == "__main__":
    run()
