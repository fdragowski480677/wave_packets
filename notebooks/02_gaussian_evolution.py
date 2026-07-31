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
r, X, Z = SpaceTimeGrid.create_2d_xz_grid(x_max=2e-05, z_max=2e-05, size=150)
k_vec = np.array([0, 0, K0])
pol = Polarization.linear(k_vec, alpha=0)
visualizer = WaveVisualizer(X, Z)

# %% Theory
display(Math(r'''
\text{Envelope: } f(\mathbf{r}, t) = \exp\left(-\frac{r_\perp^2}{2\sigma^2}\right) \exp\left(-\frac{(z - z_0 - ct)^2}{2(c\tau)^2}\right)
''' ))

# %% Interactive Visualization
def interactive_plot(t_fs=0.0, sigma_um=2.0, tau_fs=10.0):
    sigma_m = sigma_um * 1e-06
    tau_s = tau_fs * 1e-15
    t_s = t_fs * 1e-15
    
    packet = PlaneWavePacket(
        k_vec, pol, sigma=sigma_m, tau=tau_s, r0=np.array([0, 0, -5e-06])
    )
    E, B = packet.field(r, t=t_s)
    intensity = Poynting.intensity(E, B)
    
    visualizer.plot_intensity(
        intensity, title="Propagacja pakietu Gaussowskiego", show=False
    )
    plt.show()

widgets.interact(
    interactive_plot, 
    t_fs=widgets.FloatSlider(min=0.0, max=100.0, step=0.1, value=0.0),
    sigma_um=widgets.FloatSlider(min=0.5, max=20.0, step=0.1, value=2.0),
    tau_fs=widgets.FloatSlider(min=1.0, max=50.0, step=0.1, value=10.0)
);


# %%
