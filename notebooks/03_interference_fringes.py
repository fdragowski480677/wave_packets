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
r, X, Z = SpaceTimeGrid.create_2d_xz_grid(x_max=1e-05, z_max=1e-05, size=200)
visualizer = WaveVisualizer(X, Z)

# %% Theory
display(Math(r'''
\Lambda = \frac{\lambda_0}{2 \sin \theta}
''' ))

# %% Interactive Visualization
def build_interactive_view():
    fig = plt.figure(figsize=(12, 8))
    ax_intensity = fig.add_axes([0.08, 0.34, 0.40, 0.58])
    ax_phase = fig.add_axes([0.54, 0.34, 0.40, 0.58])
    slider_t = fig.add_axes([0.15, 0.22, 0.70, 0.03])
    slider_theta = fig.add_axes([0.15, 0.17, 0.70, 0.03])
    slider_sigma = fig.add_axes([0.15, 0.12, 0.70, 0.03])
    slider_tau = fig.add_axes([0.15, 0.07, 0.70, 0.03])
    sliders = {
        "t_fs": Slider(slider_t, "t [fs]", -50.0, 50.0, valinit=0.0, valstep=0.1),
        "theta_deg": Slider(
            slider_theta, "theta [deg]", 0.1, 89.0, valinit=15.0, valstep=0.1
        ),
        "sigma_um": Slider(
            slider_sigma, "sigma [um]", 0.1, 20.0, valinit=10.0, valstep=0.1
        ),
        "tau_fs": Slider(slider_tau, "tau [fs]", 1.0, 50.0, valinit=10.0, valstep=0.1),
    }

    def refresh(_=None):
        t_s = sliders["t_fs"].val * 1e-15
        theta = np.deg2rad(sliders["theta_deg"].val)
        k1 = np.array([K0 * np.sin(theta), 0, K0 * np.cos(theta)])
        k2 = np.array([-K0 * np.sin(theta), 0, K0 * np.cos(theta)])
        pol1 = np.array([0, 1, 0])
        pol2 = np.array([0, 1, 0])
        sigma_m = sliders["sigma_um"].val * 1e-06
        tau_s = sliders["tau_fs"].val * 1e-15
        packet1 = PlaneWavePacket(k1, pol1, sigma=sigma_m, tau=tau_s)
        packet2 = PlaneWavePacket(k2, pol2, sigma=sigma_m, tau=tau_s)
        interference = Interference([packet1, packet2])
        E, B, _ = interference.field(r, t=t_s)
        intensity = Poynting.intensity(E, B)
        Ey = E[1, :, :]
        visualizer.plot_intensity(
            intensity,
            title="Interferencja wiazek niekolinearnych - Prazki",
            show=False,
            ax=ax_intensity,
            colorbar=False,
        )
        visualizer.plot_phase(
            Ey,
            title="Rozklad czola fali Ey",
            show=False,
            ax=ax_phase,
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

