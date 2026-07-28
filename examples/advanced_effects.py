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
from wave_packets.visualization import (
    plot_poincare_sphere, 
    plot_energy_backflow, 
    plot_spin_density
)

def run():
    print("--- Analiza Zaawansowana: Sfera Poincarégo, Spin SAM i Energy Backflow ---")
    r, X, Z = SpaceTimeGrid.create_2d_xz_grid(x_max=6e-6, z_max=6e-6, size=120)
    
    # Przecięcie dwóch fal pod dużym kątem (dla silnych efektów podłużnych)
    theta = np.deg2rad(35)
    k1 = np.array([K0 * np.sin(theta), 0, K0 * np.cos(theta)])
    k2 = np.array([-K0 * np.sin(theta), 0, K0 * np.cos(theta)])
    
    pol1 = Polarization.RCP(k1)
    pol2 = Polarization.LCP(k2)
    
    packet1 = PlaneWavePacket(k1, pol1, amplitude=1.0, sigma=4e-6)
    packet2 = PlaneWavePacket(k2, pol2, amplitude=0.9, sigma=4e-6)
    
    interference = Interference([packet1, packet2])
    E, B, F_rs = interference.field(r, t=0)
    
    # 1. Obliczenie parametrów Stokesa i wizualizacja na Sferze Poincarégo
    Ex, Ey = E[0, :, :], E[1, :, :]
    S0, S1, S2, S3 = Polarization.stokes_parameters(Ex, Ey)
    # Pobieramy przekrój wzdłuż osi X dla z=0
    mid_z = S0.shape[1] // 2
    plot_poincare_sphere(S1[:, mid_z], S2[:, mid_z], S3[:, mid_z])
    
    # 2. Obliczenie Wektora Poyntinga i szukanie obszarów z Sz < 0
    S = Poynting.vector(E, B, time_averaged=False)  # Chwilowy wektor Poyntinga
    Sz = S[2, :, :]
    plot_energy_backflow(X, Z, Sz)
    
    # 3. Gęstość Spinu Opticznego z formalizmu Riemanna-Silbersteina
    spin = RiemannSilberstein.spin_density(F_rs)
    spin_z = spin[2, :, :]
    plot_spin_density(X, Z, spin_z)

if __name__ == "__main__":
    run()
