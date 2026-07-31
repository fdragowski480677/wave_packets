# %% Imports
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display, Math
import ipywidgets as widgets
from wave_packets.constants import K0
from wave_packets.polarization import Polarization
from wave_packets.wavepacket import PlaneWavePacket, SpaceTimeGrid
from wave_packets.physics.poynting import Poynting
from wave_packets.visualization import WaveVisualizer

# %% Simulation Setup
r, X, Z = SpaceTimeGrid.create_2d_xz_grid(size=150)
k_vec = np.array([0, 0, K0])
pol = Polarization.linear(k_vec, alpha=0)
visualizer = WaveVisualizer(X, Z)

# %% Theory
display(Math(r'''
\text{Wave Packet Field: } \mathbf{E}(\mathbf{r}, t) = A \cdot \exp\left(-\frac{r_\perp^2}{2\sigma^2}\right) \exp\left(-\frac{(z-ct)^2}{2(c\tau)^2}\right) e^{i(\mathbf{k}\cdot\mathbf{r} - \omega t + \phi)} \mathbf{\hat{e}}
''' ))

# %% Interactive Visualization
def interactive_plot(t_fs=0.0, sigma_um=2.0, tau_fs=10.0):
    sigma_m = sigma_um * 1e-06
    tau_s = tau_fs * 1e-15
    t_s = t_fs * 1e-15
    
    packet = PlaneWavePacket(k_vec, pol, amplitude=1.0, sigma=sigma_m, tau=tau_s)
    E, B = packet.field(r, t=t_s)
    intensity = Poynting.intensity(E, B)
    Ex = E[0, :, :]
    
    fig_phase, ax_phase, cp_phase = visualizer.plot_phase(
        Ex, title="Rozklad przestrzenny czola fali Re(Ex)", show=False
    )
    plt.show()

widgets.interact(
    interactive_plot, 
    t_fs=widgets.FloatSlider(min=-50.0, max=50.0, step=0.1, value=0.0),
    sigma_um=widgets.FloatSlider(min=0.5, max=20.0, step=0.1, value=2.0),
    tau_fs=widgets.FloatSlider(min=1.0, max=50.0, step=0.1, value=10.0)
);

