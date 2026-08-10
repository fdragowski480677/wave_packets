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
from wave_packets.visualization import WaveVisualizer

# %% Simulation Setup
r, X, Z = SpaceTimeGrid.create_2d_xz_grid(x_max=4e-06, z_max=4e-06, size=80)
visualizer = WaveVisualizer(X, Z)

# %% Theory
display(Math(r'''
S_0 = |E_x|^2 + |E_y|^2, \quad S_1 = |E_x|^2 - |E_y|^2, \quad S_2 = 2\text{Re}(E_x E_y^*), \quad S_3 = 2\text{Im}(E_x E_y^*)
''' ))

# %% Interactive Visualization
def build_interactive_view():
    fig = plt.figure(figsize=(12, 10))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.95, bottom=0.26, wspace=0.25, hspace=0.35)
    axes = fig.subplots(2, 2)
    slider_t = fig.add_axes([0.15, 0.19, 0.70, 0.025])
    slider_theta = fig.add_axes([0.15, 0.15, 0.70, 0.025])
    slider_sigma = fig.add_axes([0.15, 0.11, 0.70, 0.025])
    slider_tau = fig.add_axes([0.15, 0.07, 0.70, 0.025])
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
        E, _, _ = interference.field(r, t=t_s)
        Ex, Ey = E[0, :, :], E[1, :, :]
        S0, S1, S2, S3 = Polarization.stokes_parameters(Ex, Ey)
        S3_clean = np.where(np.abs(S3) < 1e-12, 0.0, S3)
        stokes = [S0, S1, S2, S3_clean]
        titles = [
            "S0 (Natezenie)",
            "S1 (Polaryzacja H/V)",
            "S2 (Polaryzacja +45/-45)",
            "S3 (Polaryzacja kolowa)",
        ]
        for ax, S, title in zip(axes.flat, stokes, titles):
            ax.clear()
            S_sq = np.squeeze(S)
            vmax = np.max(np.abs(S_sq)) if np.max(np.abs(S_sq)) > 1e-12 else 1.0
            vmin = -vmax if title != "S0 (Natezenie)" else np.min(S_sq)
            ax.pcolormesh(
                visualizer.X_um,
                visualizer.Z_um,
                S_sq,
                cmap="seismic",
                vmin=vmin,
                vmax=vmax,
                shading="auto",
            )
            ax.set_title(title)
            ax.set_xlabel("x [um]")
            ax.set_ylabel("z [um]")
        fig.canvas.draw_idle()

    for slider in sliders.values():
        slider.on_changed(refresh)

    refresh()
    fig._wave_sliders = sliders
    fig._wave_refresh = refresh
    return fig


build_interactive_view()
plt.show(block=True)

