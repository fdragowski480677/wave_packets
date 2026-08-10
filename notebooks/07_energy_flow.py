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
def build_interactive_view():
    fig = plt.figure(figsize=(10, 8))
    ax_flow = fig.add_axes([0.10, 0.30, 0.84, 0.60])
    slider_t = fig.add_axes([0.15, 0.20, 0.68, 0.03])
    slider_theta = fig.add_axes([0.15, 0.15, 0.68, 0.03])
    slider_sigma = fig.add_axes([0.15, 0.10, 0.68, 0.03])
    slider_tau = fig.add_axes([0.15, 0.05, 0.68, 0.03])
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
        pol1 = Polarization.RCP(k1)
        pol2 = Polarization.LCP(k2)
        sigma_m = sliders["sigma_um"].val * 1e-06
        tau_s = sliders["tau_fs"].val * 1e-15
        packet1 = PlaneWavePacket(k1, pol1, sigma=sigma_m, tau=tau_s)
        packet2 = PlaneWavePacket(k2, pol2, sigma=sigma_m, tau=tau_s)
        interference = Interference([packet1, packet2])
        E, B, _ = interference.field(r, t=t_s)
        S = Poynting.vector(E, B)
        Sx, Sz = S[0, :, :], S[2, :, :]
        F_sq_density = np.sum(np.abs(E)**2, axis=0) + C**2 * np.sum(np.abs(B)**2, axis=0)
        visualizer.plot_intensity(
            F_sq_density,
            title="Gestosc Riemanna-Silbersteina |F|^2",
            show=False,
            ax=ax_flow,
            colorbar=False,
        )
        ax_flow.quiver(visualizer.X_um, visualizer.Z_um, Sx, Sz, color="yellow")
        ax_flow.set_facecolor("black")
        ax_flow.set_title("Wektor Poyntinga (Przeplyw Energii)")
        ax_flow.set_xlabel("x [um]")
        ax_flow.set_ylabel("z [um]")
        fig.canvas.draw_idle()

    for slider in sliders.values():
        slider.on_changed(refresh)

    refresh()
    fig._wave_sliders = sliders
    fig._wave_refresh = refresh
    return fig


build_interactive_view()
plt.show(block=True)

