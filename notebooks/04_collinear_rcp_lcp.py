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
def build_interactive_view():
    fig = plt.figure(figsize=(12, 8))
    ax_intensity = fig.add_axes([0.08, 0.34, 0.40, 0.58])
    ax_polarization = fig.add_axes([0.54, 0.34, 0.40, 0.58])
    slider_t = fig.add_axes([0.15, 0.22, 0.70, 0.03])
    slider_sigma = fig.add_axes([0.15, 0.17, 0.70, 0.03])
    slider_tau = fig.add_axes([0.15, 0.12, 0.70, 0.03])
    sliders = {
        "t_fs": Slider(slider_t, "t [fs]", -50.0, 50.0, valinit=0.0, valstep=0.1),
        "sigma_um": Slider(
            slider_sigma, "sigma [um]", 0.1, 20.0, valinit=10.0, valstep=0.1
        ),
        "tau_fs": Slider(slider_tau, "tau [fs]", 1.0, 50.0, valinit=10.0, valstep=0.1),
    }

    def refresh(_=None):
        t_s = sliders["t_fs"].val * 1e-15
        sigma_m = sliders["sigma_um"].val * 1e-06
        tau_s = sliders["tau_fs"].val * 1e-15
        pol1 = Polarization.RCP(k_vec)
        pol2 = Polarization.LCP(k_vec)
        packet1 = PlaneWavePacket(k_vec, pol1, sigma=sigma_m, tau=tau_s)
        packet2 = PlaneWavePacket(k_vec, pol2, sigma=sigma_m, tau=tau_s)
        interference = Interference([packet1, packet2])
        E, B, _ = interference.field(r, t=t_s)
        Ex, Ey = E[0, :, :], E[1, :, :]
        intensity = Poynting.intensity(E, B)
        visualizer.plot_intensity(
            intensity,
            title="Natezenie RCP + LCP kolinearne",
            show=False,
            ax=ax_intensity,
            colorbar=False,
        )
        visualizer.plot_polarization_map(
            Ex,
            Ey,
            step=5,
            title="Polaryzacja (Liniowa jako RCP+LCP)",
            show=False,
            ax=ax_polarization,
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

