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
t_fs = 0.0             # Time [fs]
theta_deg = 20.0       # Angle [deg]
sigma_um = 10.0        # Beam width [um]
tau_fs = 10.0          # Pulse duration [fs]
amp1 = 1.0             # Amplitude 1
amp2 = 1.0             # Amplitude 2
omega_ratio = 1.0      # Omega ratio w2/w1

# %% Simulation Setup
r, X, Z = SpaceTimeGrid.create_2d_xz_grid(x_max=4e-06, z_max=4e-06, size=80)
visualizer = WaveVisualizer(X, Z)

# %% Compute Fields
t_s = t_fs * 1e-15
theta = np.deg2rad(theta_deg)
k1 = np.array([K0 * np.sin(theta), 0, K0 * np.cos(theta)])
k2 = np.array([-K0 * np.sin(theta), 0, K0 * np.cos(theta)])
k2_scaled = k2 * omega_ratio

pol1 = Polarization.RCP(k1)
pol2 = Polarization.LCP(k2_scaled)

sigma_m = sigma_um * 1e-06
tau_s = tau_fs * 1e-15

packet1 = PlaneWavePacket(k1, pol1, amplitude=amp1, sigma=sigma_m, tau=tau_s)
packet2 = PlaneWavePacket(k2_scaled, pol2, amplitude=amp2, sigma=sigma_m, tau=tau_s)

interference = Interference([packet1, packet2])
E, B, _ = interference.field(r, t=t_s)
Ex, Ey = E[0, :, :], E[1, :, :]
intensity = Poynting.intensity(E, B)

# %% Visualization: Intensity
plt.figure(figsize=(8, 6))
visualizer.plot_intensity(
    intensity, 
    title="Natezenie RCP + LCP (Brak klasycznych prazków – polaryzacje ortogonalne)", 
    show=False
)
plt.show()

# %% Visualization: Polarization Map
plt.figure(figsize=(8, 6))
visualizer.plot_polarization_map(
    Ex, Ey, step=6, title="Przestrzenna tekstura polaryzacji (RCP + LCP)", show=False
)
plt.show()

# %% Visualization: Phase Maps
plt.figure(figsize=(8, 6))
visualizer.plot_phase(
    Ex, title="Rozklad czola fali skladowej Ex (RCP + LCP)", show=False
)
plt.show()

plt.figure(figsize=(8, 6))
visualizer.plot_phase(
    Ey, title="Rozklad czola fali skladowej Ey (RCP + LCP)", show=False
)
plt.show()

# %%
