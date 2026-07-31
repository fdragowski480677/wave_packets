# %% Imports
import numpy as np
import matplotlib.pyplot as plt
from wave_packets.constants import K0
from wave_packets.polarization import Polarization
from wave_packets.wavepacket import PlaneWavePacket
from wave_packets.interference import Interference
from wave_packets.analysis import SpaceTimeGrid
from wave_packets.poynting import Poynting
from wave_packets.visualization import WaveVisualizer

# %% Parameters
t_fs = 0.0          # Time [fs]
theta_deg = 15.0    # Angle [deg]
sigma_um = 10.0     # Beam width [um]
tau_fs = 10.0       # Pulse duration [fs]

# %% Simulation Setup
r, X, Z = SpaceTimeGrid.create_2d_xz_grid(x_max=1e-05, z_max=1e-05, size=200)
visualizer = WaveVisualizer(X, Z)

# %% Compute Fields
t_s = t_fs * 1e-15
theta = np.deg2rad(theta_deg)
k1 = np.array([K0 * np.sin(theta), 0, K0 * np.cos(theta)])
k2 = np.array([-K0 * np.sin(theta), 0, K0 * np.cos(theta)])

# Using y-polarization as in original script
pol1 = np.array([0, 1, 0])
pol2 = np.array([0, 1, 0])

sigma_m = sigma_um * 1e-06
tau_s = tau_fs * 1e-15

packet1 = PlaneWavePacket(k1, pol1, sigma=sigma_m, tau=tau_s)
packet2 = PlaneWavePacket(k2, pol2, sigma=sigma_m, tau=tau_s)
interference = Interference([packet1, packet2])

E, B, _ = interference.field(r, t=t_s)
intensity = Poynting.intensity(E, B)
Ey = E[1, :, :]

# %% Visualization: Intensity (Fringes)
plt.figure(figsize=(8, 6))
visualizer.plot_intensity(
    intensity, title="Interferencja wiazek niekolinearnych - Prazki", show=False
)
plt.show()

# %% Visualization: Phase Map
plt.figure(figsize=(8, 6))
visualizer.plot_phase(
    Ey, title="Rozklad czola fali Ey", show=False
)
plt.show()

# %%
