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
r, X, Z = SpaceTimeGrid.create_2d_xz_grid(x_max=4e-06, z_max=4e-06, size=80)
visualizer = WaveVisualizer(X, Z)

# %% Theory
display(Math(r'''
\mathbf{E}_{RCP} \perp \mathbf{E}_{LCP} \implies I_{tot} = I_{RCP} + I_{LCP} \quad (\text{no interference fringes})
''' ))

# %% Interactive Visualization
def build_interactive_view():
    fig = plt.figure(figsize=(14, 10))
    ax_intensity = fig.add_axes([0.06, 0.55, 0.42, 0.38])
    ax_texture = fig.add_axes([0.53, 0.55, 0.42, 0.38])
    ax_phase_x = fig.add_axes([0.06, 0.18, 0.42, 0.28])
    ax_phase_y = fig.add_axes([0.53, 0.18, 0.42, 0.28])
    slider_t = fig.add_axes([0.12, 0.12, 0.76, 0.02])
    slider_theta = fig.add_axes([0.12, 0.09, 0.76, 0.02])
    slider_sigma = fig.add_axes([0.12, 0.06, 0.76, 0.02])
    slider_tau = fig.add_axes([0.12, 0.03, 0.76, 0.02])
    sliders = {
        "t_fs": Slider(slider_t, "t [fs]", -50.0, 50.0, valinit=0.0, valstep=0.1),
        "theta_deg": Slider(
            slider_theta, "theta [deg]", 0.1, 89.0, valinit=20.0, valstep=0.1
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
        k2_scaled = k2 * 1.0
        pol1 = Polarization.RCP(k1)
        pol2 = Polarization.LCP(k2_scaled)
        sigma_m = sliders["sigma_um"].val * 1e-06
        tau_s = sliders["tau_fs"].val * 1e-15
        packet1 = PlaneWavePacket(k1, pol1, amplitude=1.0, sigma=sigma_m, tau=tau_s)
        packet2 = PlaneWavePacket(k2_scaled, pol2, amplitude=1.0, sigma=sigma_m, tau=tau_s)
        interference = Interference([packet1, packet2])
        E, B, _ = interference.field(r, t=t_s)
        Ex, Ey = E[0, :, :], E[1, :, :]
        intensity = Poynting.intensity(E, B)
        visualizer.plot_intensity(
            intensity,
            title="Natezenie RCP + LCP (Brak klasycznych prazków)",
            show=False,
            ax=ax_intensity,
            colorbar=False,
        )
        visualizer.plot_polarization_map(
            Ex,
            Ey,
            step=6,
            title="Przestrzenna tekstura polaryzacji",
            show=False,
            ax=ax_texture,
        )
        visualizer.plot_phase(
            Ex, title="Rozklad czola fali Ex", show=False, ax=ax_phase_x, colorbar=False
        )
        visualizer.plot_phase(
            Ey, title="Rozklad czola fali Ey", show=False, ax=ax_phase_y, colorbar=False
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

