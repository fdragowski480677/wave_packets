# %% Imports
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display, Math
import ipywidgets as widgets
from wave_packets.constants import K0, C
from wave_packets.polarization import Polarization
from wave_packets.wavepacket import PlaneWavePacket, SpaceTimeGrid
from wave_packets.interference import Interference
from wave_packets.physics.poynting import Poynting
from wave_packets.visualization import WaveVisualizer

# %% Simulation Setup
r, X, Z = SpaceTimeGrid.create_2d_xz_grid(x_max=4e-06, z_max=4e-06, size=60)
visualizer = WaveVisualizer(X, Z)

# %% Theory
display(Math(r'''
\mathbf{S} = \frac{1}{2} \text{Re}(\mathbf{E} \times \mathbf{H}^*), \quad \mathcal{E} = \frac{1}{4} \left( \epsilon_0 |\mathbf{E}|^2 + \frac{1}{\mu_0} |\mathbf{B}|^2 \right)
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
    E, B, _ = interference.field(r, t=t_s)
    S = Poynting.vector(E, B)
    Sx, Sz = S[0, :, :], S[2, :, :]
    F_sq_density = np.sum(np.abs(E)**2, axis=0) + C**2 * np.sum(np.abs(B)**2, axis=0)
    
    visualizer.plot_intensity(F_sq_density, title="Gestosc Riemanna-Silbersteina |F|^2", show=False)
    
    # Custom quiver plot for Poynting flow
    plt.figure(figsize=(8, 6))
    ax_flow = plt.gca()
    ax_flow.quiver(visualizer.X_um, visualizer.Z_um, Sx, Sz, color="yellow")
    ax_flow.set_facecolor("black")
    ax_flow.set_title("Wektor Poyntinga (Przeplyw Energii)")
    ax_flow.set_xlabel("x [um]")
    ax_flow.set_ylabel("z [um]")
    plt.show()

widgets.interact(
    interactive_plot, 
    t_fs=widgets.FloatSlider(min=-50.0, max=50.0, step=0.1, value=0.0),
    theta_deg=widgets.FloatSlider(min=0.1, max=89.0, step=0.1, value=20.0),
    sigma_um=widgets.FloatSlider(min=0.1, max=20.0, step=0.1, value=10.0),
    tau_fs=widgets.FloatSlider(min=1.0, max=50.0, step=0.1, value=10.0)
);

