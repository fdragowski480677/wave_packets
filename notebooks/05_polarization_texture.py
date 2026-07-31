# %% Imports
import numpy as np
import matplotlib.pyplot as plt
from wave_packets.constants import K0
from wave_packets.polarization import Polarization
from wave_packets.wavepacket import PlaneWavePacket
from wave_packets.interference import Interference
from wave_packets.analysis import SpaceTimeGrid
from wave_packets.visualization import WaveVisualizer

# %% Parameters
t_fs = 0.0          # Time [fs]
theta_deg = 20.0    # Angle [deg]
sigma_um = 10.0     # Beam width [um]
tau_fs = 10.0       # Pulse duration [fs]

# %% Simulation Setup
r, X, Z = SpaceTimeGrid.create_2d_xz_grid(x_max=4e-06, z_max=4e-06, size=80)
visualizer = WaveVisualizer(X, Z)

# %% Compute Stokes Parameters
t_s = t_fs * 1e-15
theta = np.deg2rad(theta_deg)
k1 = np.array([K0 * np.sin(theta), 0, K0 * np.cos(theta)])
k2 = np.array([-K0 * np.sin(theta), 0, K0 * np.cos(theta)])

pol1 = Polarization.RCP(k1)
pol2 = Polarization.LCP(k2)

sigma_m = sigma_um * 1e-06
tau_s = tau_fs * 1e-15

packet1 = PlaneWavePacket(k1, pol1, sigma=sigma_m, tau=tau_s)
packet2 = PlaneWavePacket(k2, pol2, sigma=sigma_m, tau=tau_s)
interference = Interference([packet1, packet2])

E, _, _ = interference.field(r, t=t_s)
Ex, Ey = E[0, :, :], E[1, :, :]
S0, S1, S2, S3 = Polarization.stokes_parameters(Ex, Ey)

# %% Visualization: Stokes Maps
plt.figure(figsize=(12, 10))
visualizer.plot_stokes_maps(S0, S1, S2, S3, show=False)
plt.show()

# %%
