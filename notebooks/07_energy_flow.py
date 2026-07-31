# %% Imports
import numpy as np
import matplotlib.pyplot as plt
from wave_packets.constants import K0, C
from wave_packets.polarization import Polarization
from wave_packets.wavepacket import PlaneWavePacket
from wave_packets.interference import Interference
from wave_packets.analysis import SpaceTimeGrid
from wave_packets.poynting import Poynting
from wave_packets.visualization import WaveVisualizer

# %% Parameters
t_fs = 0.0          # Time [fs]
theta_deg = 20.0    # Angle [deg]
sigma_um = 10.0     # Beam width [um]
tau_fs = 10.0       # Pulse duration [fs]

# %% Simulation Setup
r, X, Z = SpaceTimeGrid.create_2d_xz_grid(x_max=4e-06, z_max=4e-06, size=60)
visualizer = WaveVisualizer(X, Z)

# %% Compute Fields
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

E, B, _ = interference.field(r, t=t_s)
S = Poynting.vector(E, B)
Sx, Sz = S[0, :, :], S[2, :, :]

# Riemann-Silberstein energy density calculation
# |F|^2 proportional to (epsilon0|E|^2 + |B|^2/mu0)
F_sq_density = np.sum(np.abs(E)**2, axis=0) + C**2 * np.sum(np.abs(B)**2, axis=0)

# %% Visualization: RS Density
plt.figure(figsize=(8, 6))
visualizer.plot_intensity(
    F_sq_density, title="Gestosc Riemanna-Silbersteina |F|^2 (Optyczna Chiralnosc)", show=False
)
plt.show()

# %% Visualization: Poynting Flow
plt.figure(figsize=(8, 6))
ax_flow = plt.gca()
ax_flow.quiver(visualizer.X_um, visualizer.Z_um, Sx, Sz, color="yellow")
ax_flow.set_facecolor("black")
ax_flow.set_title("Wektor Poyntinga (Przeplyw Energii)")
ax_flow.set_xlabel("x [um]")
ax_flow.set_ylabel("z [um]")
plt.show()

# %%
