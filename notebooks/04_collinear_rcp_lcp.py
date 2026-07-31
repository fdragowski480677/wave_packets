# %% Imports
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display, Math
import ipywidgets as widgets
from wave_packets.constants import K0
from wave_packets.polarization import Polarization
from wave_packets.wavepacket import PlaneWavePacket, SpaceTimeGrid
from wave_packets.interference import Interference
from wave_packets.physics.poynting import Poynting
from wave_packets.visualization import WaveVisualizer

# %% Simulation Setup
r, X, Z = SpaceTimeGrid.create_2d_xz_grid(x_max=1e-05, z_max=1e-05, size=100)
k_vec = np.array([0, 0, K0])
visualizer = WaveVisualizer(X, Z)

# %% Theory
display(Math(r'''
\mathbf{E}_{tot} = \mathbf{E}_{RCP} + \mathbf{E}_{LCP} \implies \text{Linear Polarization}
''' ))

# %% Interactive Visualization
def interactive_plot(t_fs=0.0, sigma_um=10.0, tau_fs=10.0):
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
    
    visualizer.plot_intensity(intensity, title="Natezenie RCP + LCP kolinearne", show=False)
    visualizer.plot_polarization_map(Ex, Ey, step=5, title="Polaryzacja (Liniowa jako RCP+LCP)", show=False)
    plt.show()

widgets.interact(
    interactive_plot, 
    t_fs=widgets.FloatSlider(min=-50.0, max=50.0, step=0.1, value=0.0),
    sigma_um=widgets.FloatSlider(min=0.1, max=20.0, step=0.1, value=10.0),
    tau_fs=widgets.FloatSlider(min=1.0, max=50.0, step=0.1, value=10.0)
);

