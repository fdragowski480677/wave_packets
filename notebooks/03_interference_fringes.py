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
r, X, Z = SpaceTimeGrid.create_2d_xz_grid(x_max=1e-05, z_max=1e-05, size=200)
visualizer = WaveVisualizer(X, Z)

# %% Theory
display(Math(r'''
\Lambda = \frac{\lambda_0}{2 \sin \theta}
''' ))

# %% Interactive Visualization
def interactive_plot(t_fs=0.0, theta_deg=15.0, sigma_um=10.0, tau_fs=10.0):
    t_s = t_fs * 1e-15
    theta = np.deg2rad(theta_deg)
    k1 = np.array([K0 * np.sin(theta), 0, K0 * np.cos(theta)])
    k2 = np.array([-K0 * np.sin(theta), 0, K0 * np.cos(theta)])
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
    
    visualizer.plot_intensity(intensity, title="Interferencja wiazek niekolinearnych - Prazki", show=False)
    visualizer.plot_phase(Ey, title="Rozklad czola fali Ey", show=False)
    plt.show()

widgets.interact(
    interactive_plot, 
    t_fs=widgets.FloatSlider(min=-50.0, max=50.0, step=0.1, value=0.0),
    theta_deg=widgets.FloatSlider(min=0.1, max=89.0, step=0.1, value=15.0),
    sigma_um=widgets.FloatSlider(min=0.1, max=20.0, step=0.1, value=10.0),
    tau_fs=widgets.FloatSlider(min=1.0, max=50.0, step=0.1, value=10.0)
);

