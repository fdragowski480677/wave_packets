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

from wave_packets.constants import K0, C, MU0
from wave_packets.polarization import Polarization
from wave_packets.wavepacket import PlaneWavePacket, SpaceTimeGrid
from wave_packets.interference import Interference
from wave_packets.physics.poynting import Poynting
from wave_packets.visualization import WaveVisualizer
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider


def run():
    print(
        "--- Analiza 9 & 10: Przeplyw energii Poyntinga i gestosc RS (Interaktywna) ---"
    )
    r, X, Z = SpaceTimeGrid.create_2d_xz_grid(x_max=4e-06, z_max=4e-06, size=60)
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
        E, B, _ = interference.field(r, t=t_s)
        S = Poynting.vector(E, B)
        Sx, Sz = (S[0, :, :], S[2, :, :])
        F_sq_density = np.sum(np.abs(E) ** 2, axis=0) + C**2 * np.sum(
            np.abs(B) ** 2, axis=0
        )
        return (Sx, Sz, F_sq_density)

    Sx, Sz, F_sq_density = calc_fields(t_init, theta_init, sigma_init, tau_init)
    visualizer = WaveVisualizer(X, Z)
    fig_rs, ax_rs, cp_rs = visualizer.plot_intensity(
        F_sq_density,
        title="Gestosc Riemanna-Silbersteina |F|^2 (Optyczna Chiralnosc)",
        show=False,
    )
    fig_flow, ax_flow = plt.subplots(figsize=(8, 6))
    q_flow = ax_flow.quiver(visualizer.X_um, visualizer.Z_um, Sx, Sz, color="yellow")
    ax_flow.set_facecolor("black")
    ax_flow.set_title("Wektor Poyntinga (Przeplyw Energii)")
    ax_flow.set_xlabel("x [um]")
    ax_flow.set_ylabel("z [um]")
    fig_rs.subplots_adjust(bottom=0.35)
    ax_slider_t = fig_rs.add_axes([0.2, 0.25, 0.6, 0.03])
    ax_slider_theta = fig_rs.add_axes([0.2, 0.18, 0.6, 0.03])
    ax_slider_sigma = fig_rs.add_axes([0.2, 0.11, 0.6, 0.03])
    ax_slider_tau = fig_rs.add_axes([0.2, 0.04, 0.6, 0.03])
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
        new_Sx, new_Sz, new_F = calc_fields(
            slider_t.val, slider_theta.val, slider_sigma.val, slider_tau.val
        )
        cp_rs.set_array(new_F.ravel())
        cp_rs.autoscale()
        q_flow.set_UVC(new_Sx, new_Sz)
        fig_rs.canvas.draw_idle()
        fig_flow.canvas.draw_idle()

    slider_t.on_changed(update)
    slider_theta.on_changed(update)
    slider_sigma.on_changed(update)
    slider_tau.on_changed(update)
    plt.show(block=True)


if __name__ == "__main__":
    run()
