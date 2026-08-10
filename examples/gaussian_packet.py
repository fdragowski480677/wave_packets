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

from wave_packets.constants import K0, C
from wave_packets.polarization import Polarization
from wave_packets.wavepacket import PlaneWavePacket, SpaceTimeGrid
from wave_packets.physics.poynting import Poynting
from wave_packets.visualization import WaveVisualizer
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider


def run():
    print("--- Obwiednia Gaussowska w ewolucji czasowej (Interaktywna) ---")
    r, X, Z = SpaceTimeGrid.create_2d_xz_grid(x_max=2e-05, z_max=2e-05, size=150)
    t_init = 0.0
    sigma_init = 2.0
    tau_init = 10.0
    k_vec = np.array([0, 0, K0])
    pol = Polarization.linear(k_vec, alpha=0)

    def calc_fields(t_fs, sigma_um, tau_fs):
        sigma_m = sigma_um * 1e-06
        tau_s = tau_fs * 1e-15
        t_s = t_fs * 1e-15
        packet = PlaneWavePacket(
            k_vec, pol, sigma=sigma_m, tau=tau_s, r0=np.array([0, 0, -5e-06])
        )
        E, B = packet.field(r, t=t_s)
        intensity = Poynting.intensity(E, B)
        return intensity

    intensity = calc_fields(t_init, sigma_init, tau_init)
    visualizer = WaveVisualizer(X, Z)
    fig_int, ax_int, cp_int = visualizer.plot_intensity(
        intensity, title="Propagacja pakietu Gaussowskiego", show=False
    )
    fig_int.subplots_adjust(bottom=0.35)
    ax_slider_t = fig_int.add_axes([0.2, 0.2, 0.6, 0.03])
    ax_slider_sigma = fig_int.add_axes([0.2, 0.12, 0.6, 0.03])
    ax_slider_tau = fig_int.add_axes([0.2, 0.04, 0.6, 0.03])
    slider_t = Slider(ax_slider_t, "Czas $t$ [fs]", 0.0, 100.0, valinit=t_init)
    slider_sigma = Slider(
        ax_slider_sigma,
        "Szer. poprzeczna $\\sigma$ [um]",
        0.5,
        20.0,
        valinit=sigma_init,
    )
    slider_tau = Slider(
        ax_slider_tau, "Szer. czasowa $\\tau$ [fs]", 1.0, 50.0, valinit=tau_init
    )

    def update(val):
        new_int = calc_fields(slider_t.val, slider_sigma.val, slider_tau.val)
        cp_int.set_array(new_int.ravel())
        cp_int.autoscale()
        fig_int.canvas.draw_idle()

    slider_t.on_changed(update)
    slider_sigma.on_changed(update)
    slider_tau.on_changed(update)
    plt.show(block=True)


if __name__ == "__main__":
    run()
