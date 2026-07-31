# %% Imports
import numpy as np
import matplotlib.pyplot as plt
from wave_packets.constants import K0
from wave_packets.polarization import Polarization
from wave_packets.wavepacket import PlaneWavePacket
from wave_packets.analysis import SpaceTimeGrid
from wave_packets.poynting import Poynting
from wave_packets.visualization import WaveVisualizer

# %% Parameters
# These parameters replace the legacy Matplotlib sliders. 
# Change them and run the cell to update the simulation.
t_fs = 0.0          # Time [fs]
sigma_um = 2.0      # Transverse width [um]
tau_fs = 10.0       # Pulse duration [fs]

# %% Simulation Setup
r, X, Z = SpaceTimeGrid.create_2d_xz_grid(size=150)
k_vec = np.array([0, 0, K0])
pol = Polarization.linear(k_vec, alpha=0)
visualizer = WaveVisualizer(X, Z)

# %% Compute Fields
sigma_m = sigma_um * 1e-06
tau_s = tau_fs * 1e-15
t_s = t_fs * 1e-15

packet = PlaneWavePacket(k_vec, pol, amplitude=1.0, sigma=sigma_m, tau=tau_s)
E, B = packet.field(r, t=t_s)
intensity = Poynting.intensity(E, B)
Ex = E[0, :, :]

# %% Visualization: Phase Map
plt.figure(figsize=(8, 6))
visualizer.plot_phase(
    Ex, title="Rozklad przestrzenny czola fali Re(Ex)", show=False
)
plt.show()

# %% Visualization: 3D Intensity Profile
fig_3d = plt.figure(figsize=(10, 7))
ax_3d = fig_3d.add_subplot(111, projection="3d")
intensity_sq = np.squeeze(intensity)
surf = ax_3d.plot_surface(
    visualizer.X_um, visualizer.Z_um, intensity_sq, cmap="inferno", edgecolor="none"
)
fig_3d.colorbar(surf, ax=ax_3d, label="Natezenie [W/m^2]")
ax_3d.set_title("Pakiet Gaussowski - Profil Natezenia 3D")
ax_3d.set_xlabel("x [um]")
ax_3d.set_ylabel("z [um]")
plt.tight_layout()
plt.show()

# %%
