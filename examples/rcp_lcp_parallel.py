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
from wave_packets.physics.poynting import Poynting
from wave_packets.visualization import WaveVisualizer
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider


def run():
    print(
        "--- Analiza 7a: Superpozycja wiazek RCP i LCP kolinearnych (Interaktywna) ---"
    )
    r, X, Z = SpaceTimeGrid.create_2d_xz_grid(x_max=1e-05, z_max=1e-05, size=100)
    t_init = 0.0
    sigma_init = 10.0
    tau_init = 10.0
    k_vec = np.array([0, 0, K0])

    def calc_fields(t_fs, sigma_um, tau_fs):
        t_s = t_fs * 1e-15
        sigma_m = sigma_um * 1e-06
        tau_s = tau_fs * 1e-15
        pol1 = Polarization.RCP(k_vec)
        pol2 = Polarization.LCP(k_vec)
        packet1 = PlaneWavePacket(k_vec, pol1, sigma=sigma_m, tau=tau_s)
        packet2 = PlaneWavePacket(k_vec, pol2, sigma=sigma_m, tau=tau_s)
        interference = Interference([packet1, packet2])
        E, B, _ = interference.field(r, t=t_s)
        Ex, Ey = (E[0, :, :], E[1, :, :])
        intensity = Poynting.intensity(E, B)
        return (intensity, Ex, Ey)

    intensity, Ex, Ey = calc_fields(t_init, sigma_init, tau_init)
    visualizer = WaveVisualizer(X, Z)
    fig_int, ax_int, cp_int = visualizer.plot_intensity(
        intensity, title="Natezenie RCP + LCP kolinearne", show=False
    )
    fig_pol, ax_pol, _ = visualizer.plot_polarization_map(
        Ex, Ey, step=5, title="Polaryzacja (Liniowa jako RCP+LCP)", show=False
    )
    fig_int.subplots_adjust(bottom=0.35)
    ax_slider_t = fig_int.add_axes([0.2, 0.2, 0.6, 0.03])
    ax_slider_sigma = fig_int.add_axes([0.2, 0.12, 0.6, 0.03])
    ax_slider_tau = fig_int.add_axes([0.2, 0.04, 0.6, 0.03])
    slider_t = Slider(ax_slider_t, "Czas $t$ [fs]", -50.0, 50.0, valinit=t_init)
    slider_sigma = Slider(
        ax_slider_sigma, "Szerokosc $\\sigma$ [um]", 0.1, 20.0, valinit=sigma_init
    )
    slider_tau = Slider(
        ax_slider_tau, "Dlugosc pulsu $\\tau$ [fs]", 1.0, 50.0, valinit=tau_init
    )
    t_vals = np.linspace(0, 2 * np.pi, 50)
    dx_um = (
        visualizer.X_um[1, 0] - visualizer.X_um[0, 0]
        if visualizer.X_um.shape[0] > 1
        else 0.1
    )

    def update(val):
        new_int, new_ex, new_ey = calc_fields(
            slider_t.val, slider_sigma.val, slider_tau.val
        )
        cp_int.set_array(new_int.ravel())
        cp_int.autoscale()
        lines = []
        step = 5
        for i in range(0, visualizer.X_um.shape[0], step):
            for j in range(0, visualizer.X_um.shape[1], step):
                ex, ey = (new_ex[i, j], new_ey[i, j])
                Ex_t = np.real(ex * np.exp(-1j * t_vals))
                Ey_t = np.real(ey * np.exp(-1j * t_vals))
                max_amp = max(np.abs(ex), np.abs(ey)) + 1e-15
                scale = 0.4 * dx_um * step / max_amp
                x_pos = visualizer.X_um[i, j] + Ex_t * scale
                y_pos = visualizer.Z_um[i, j] + Ey_t * scale
                lines.append(np.column_stack([x_pos, y_pos]))
        ax_pol.collections[0].set_segments(lines)
        fig_int.canvas.draw_idle()
        fig_pol.canvas.draw_idle()

    slider_t.on_changed(update)
    slider_sigma.on_changed(update)
    slider_tau.on_changed(update)
    plt.show(block=True)


if __name__ == "__main__":
    run()
