# %% Imports
import numpy as np
import matplotlib
try:
    import PyQt5  # type: ignore
    matplotlib.use("QtAgg", force=True)
except Exception:
    try:
        import PySide2  # type: ignore
        matplotlib.use("QtAgg", force=True)
    except Exception:
        matplotlib.use("TkAgg", force=True)
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from IPython.display import display, Math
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
def build_interactive_view():
    fig = plt.figure(figsize=(9, 8))
    ax_intensity = fig.add_axes([0.10, 0.32, 0.84, 0.62])
    slider_t = fig.add_axes([0.15, 0.20, 0.68, 0.03])
    slider_sigma = fig.add_axes([0.15, 0.15, 0.68, 0.03])
    slider_tau = fig.add_axes([0.15, 0.10, 0.68, 0.03])
    sliders = {
        "t_fs": Slider(slider_t, "t [fs]", 0.0, 100.0, valinit=0.0, valstep=0.1),
        "sigma_um": Slider(
            slider_sigma, "sigma [um]", 0.5, 20.0, valinit=2.0, valstep=0.1
        ),
        "tau_fs": Slider(slider_tau, "tau [fs]", 1.0, 50.0, valinit=10.0, valstep=0.1),
    }

    def refresh(_=None):
        sigma_m = sliders["sigma_um"].val * 1e-06
        tau_s = sliders["tau_fs"].val * 1e-15
        t_s = sliders["t_fs"].val * 1e-15
        packet = PlaneWavePacket(
            k_vec, pol, sigma=sigma_m, tau=tau_s, r0=np.array([0, 0, -5e-06])
        )
        E, B = packet.field(r, t=t_s)
        intensity = Poynting.intensity(E, B)
        visualizer.plot_intensity(
            intensity,
            title="Propagacja pakietu Gaussowskiego",
            show=False,
            ax=ax_intensity,
            colorbar=False,
        )
        fig.canvas.draw_idle()

    for slider in sliders.values():
        slider.on_changed(refresh)

    refresh()
    fig._wave_sliders = sliders
    fig._wave_refresh = refresh
    return fig


build_interactive_view()
plt.show(block=True)


# %%
