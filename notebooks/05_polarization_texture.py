# %% Imports
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display, Math
import ipywidgets as widgets
from wave_packets.constants import K0
from wave_packets.polarization import Polarization
from wave_packets.wavepacket import PlaneWavePacket, SpaceTimeGrid
from wave_packets.interference import Interference
from wave_packets.visualization import WaveVisualizer

# %% Simulation Setup
r, X, Z = SpaceTimeGrid.create_2d_xz_grid(x_max=4e-06, z_max=4e-06, size=80)
visualizer = WaveVisualizer(X, Z)

# %% Theory
display(Math(r'''
S_0 = |E_x|^2 + |E_y|^2, \quad S_1 = |E_x|^2 - |E_y|^2, \quad S_2 = 2\text{Re}(E_x E_y^*), \quad S_3 = 2\text{Im}(E_x E_y^*)
''' ))

# %% Interactive Visualization
def interactive_plot(t_fs=0.0, theta_deg=20.0, sigma_um=10.0, tau_fs=10.0):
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
    
    visualizer.plot_stokes_maps(S0, S1, S2, S3, show=False)
    plt.show()

widgets.interact(
    interactive_plot, 
    t_fs=widgets.FloatSlider(min=-50.0, max=50.0, step=0.1, value=0.0),
    theta_deg=widgets.FloatSlider(min=0.1, max=89.0, step=0.1, value=20.0),
    sigma_um=widgets.FloatSlider(min=0.1, max=20.0, step=0.1, value=10.0),
    tau_fs=widgets.FloatSlider(min=1.0, max=50.0, step=0.1, value=10.0)
);

