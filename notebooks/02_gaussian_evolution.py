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
t_fs = 0.0          # Time [fs]
sigma_um = 2.0      # Transverse width [um]
tau_fs = 10.0       # Pulse duration [fs]

# %% Simulation Setup
r, X, Z = SpaceTimeGrid.create_2d_xz_grid(x_max=2e-05, z_max=2e-05, size=150)
k_vec = np.array([0, 0, K0])
pol = Polarization.linear(k_vec, alpha=0)
visualizer = WaveVisualizer(X, Z)

# %% Compute Fields
sigma_m = sigma_um * 1e-06
tau_s = tau_fs * 1e-15
t_s = t_fs * 1e-15

packet = PlaneWavePacket(
    k_vec, pol, sigma=sigma_m, tau=tau_s, r0=np.array([0, 0, -5e-06])
)
E, B = packet.field(r, t=t_s)
intensity = Poynting.intensity(E, B)

# %% Visualization
plt.figure(figsize=(8, 6))
visualizer.plot_intensity(
    intensity, title="Propagacja pakietu Gaussowskiego", show=False
)
plt.show()

# %%
