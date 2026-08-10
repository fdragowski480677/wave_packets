import sys
from pathlib import Path

import matplotlib
try:
    import PyQt5  # type: ignore
    matplotlib.use("QtAgg")
except Exception:
    try:
        import PySide2  # type: ignore
        matplotlib.use("QtAgg")
    except Exception:
        matplotlib.use("TkAgg")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wave_packets.constants import K0
from wave_packets.polarization import Polarization
from wave_packets.wavepacket import PlaneWavePacket, SpaceTimeGrid
from wave_packets.interference import Interference
from wave_packets.visualization import WaveVisualizer
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider


def run():
    print(
        "--- Analiza 8: Mapowanie parametrow Stokesa i Sfery Poincarego (Interaktywne) ---"
    )
    r, X, Z = SpaceTimeGrid.create_2d_xz_grid(x_max=4e-06, z_max=4e-06, size=80)
    t_init = 0.0
    theta_init = 20.0
    sigma_init = 10.0
    tau_init = 10.0

    def calc_fields(t_fs, theta_deg, sigma_um, tau_fs):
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
        E, _, _ = interference.field(r, t=t_s)
        Ex, Ey = (E[0, :, :], E[1, :, :])
        return Polarization.stokes_parameters(Ex, Ey)

    S0, S1, S2, S3 = calc_fields(t_init, theta_init, sigma_init, tau_init)
    visualizer = WaveVisualizer(X, Z)
    fig_stokes, axs_stokes, cps = visualizer.plot_stokes_maps(S0, S1, S2, S3, show=False)
    cp_S0, cp_S1, cp_S2, cp_S3 = cps
    fig_stokes.subplots_adjust(bottom=0.35)
    ax_slider_t = fig_stokes.add_axes([0.2, 0.25, 0.6, 0.03])
    ax_slider_theta = fig_stokes.add_axes([0.2, 0.18, 0.6, 0.03])
    ax_slider_sigma = fig_stokes.add_axes([0.2, 0.11, 0.6, 0.03])
    ax_slider_tau = fig_stokes.add_axes([0.2, 0.04, 0.6, 0.03])
    slider_t = Slider(ax_slider_t, "Czas $t$ [fs]", -50.0, 50.0, valinit=t_init)
    slider_theta = Slider(
        ax_slider_theta, "Kat $\\theta$ [deg]", 0.0, 90.0, valinit=theta_init
    )
    slider_sigma = Slider(
        ax_slider_sigma, "Szerokosc $\\sigma$ [um]", 0.1, 20.0, valinit=sigma_init
    )
    slider_tau = Slider(
        ax_slider_tau, "Dlugosc pulsu $\\tau$ [fs]", 1.0, 50.0, valinit=tau_init
    )

    def update(val):
        S0_n, S1_n, S2_n, S3_n = calc_fields(
            slider_t.val, slider_theta.val, slider_sigma.val, slider_tau.val
        )
        cp_S0.set_array(S0_n.ravel())
        cp_S1.set_array(S1_n.ravel())
        cp_S2.set_array(S2_n.ravel())
        cp_S3.set_array(S3_n.ravel())
        cp_S0.autoscale()
        cp_S1.autoscale()
        cp_S2.autoscale()
        cp_S3.autoscale()
        fig_stokes.canvas.draw_idle()

    slider_t.on_changed(update)
    slider_theta.on_changed(update)
    slider_sigma.on_changed(update)
    slider_tau.on_changed(update)
    plt.show(block=True)


if __name__ == "__main__":
    run()
