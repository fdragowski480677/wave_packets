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
sigma_um = 10.0     # Beam width [um]
tau_fs = 10.0       # Pulse duration [fs]

# %% Simulation Setup
r, X, Z = SpaceTimeGrid.create_2d_xz_grid(x_max=1e-05, z_max=1e-05, size=100)
k_vec = np.array([0, 0, K0])
visualizer = WaveVisualizer(X, Z)

# %% Compute Fields
t_s = t_fs * 1e-15
sigma_m = sigma_um * 1e-06
tau_s = tau_fs * 1e-15

pol1 = Polarization.RCP(k_vec)
pol2 = Polarization.LCP(k_vec)

packet1 = PlaneWavePacket(k_vec, pol1, sigma=sigma_m, tau=tau_s)
packet2 = PlaneWavePacket(k_vec, pol2, sigma=sigma_m, tau=tau_s)
interference = Interference([packet1, packet2])

E, B, _ = interference.field(r, t=t_s)
Ex, Ey = E[0, :, :], E[1, :, :]
intensity = Poynting.intensity(E, B)

# %% Visualization: Intensity
plt.figure(figsize=(8, 6))
visualizer.plot_intensity(
    intensity, title="Natezenie RCP + LCP kolinearne", show=False
)
plt.show()

# %% Visualization: Polarization Map
plt.figure(figsize=(8, 6))
visualizer.plot_polarization_map(
    Ex, Ey, step=5, title="Polaryzacja (Liniowa jako RCP+LCP)", show=False
)
plt.show()

# %%
