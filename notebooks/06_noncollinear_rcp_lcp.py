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
r, X, Z = SpaceTimeGrid.create_2d_xz_grid(x_max=4e-06, z_max=4e-06, size=80)
visualizer = WaveVisualizer(X, Z)

# %% Theory
display(Math(r'''
\mathbf{E}_{RCP} \perp \mathbf{E}_{LCP} \implies I_{tot} = I_{RCP} + I_{LCP} \quad (\text{no interference fringes})
''' ))

# %% Interactive Visualization
def interactive_plot(t_fs=0.0, theta_deg=20.0, sigma_um=10.0, tau_fs=10.0, amp1=1.0, amp2=1.0, omega_ratio=1.0):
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
    
    visualizer.plot_intensity(intensity, title="Natezenie RCP + LCP (Brak klasycznych prazków)", show=False)
    visualizer.plot_polarization_map(Ex, Ey, step=6, title="Przestrzenna tekstura polaryzacji", show=False)
    visualizer.plot_phase(Ex, title="Rozklad czola fali Ex", show=False)
    visualizer.plot_phase(Ey, title="Rozklad czola fali Ey", show=False)
    plt.show()

widgets.interact(
    interactive_plot, 
    t_fs=widgets.FloatSlider(min=-50.0, max=50.0, step=0.1, value=0.0),
    theta_deg=widgets.FloatSlider(min=0.1, max=89.0, step=0.1, value=20.0),
    sigma_um=widgets.FloatSlider(min=0.1, max=20.0, step=0.1, value=10.0),
    tau_fs=widgets.FloatSlider(min=1.0, max=50.0, step=0.1, value=10.0),
    amp1=widgets.FloatSlider(min=0.1, max=2.0, step=0.1, value=1.0),
    amp2=widgets.FloatSlider(min=0.1, max=2.0, step=0.1, value=1.0),
    omega_ratio=widgets.FloatSlider(min=0.5, max=1.5, step=0.01, value=1.0)
);

