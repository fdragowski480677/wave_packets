import numpy as np
import matplotlib.pyplot as plt
import sys
import os

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from wave_packets.constants import K0
from wave_packets.polarization import Polarization
from wave_packets.wavepacket import PlaneWavePacket
from wave_packets.interference import Interference
from wave_packets.analysis import SpaceTimeGrid
from wave_packets.poynting import Poynting
from wave_packets.riemann_silberstein import RiemannSilberstein
from wave_packets.visualization import WaveVisualizer
from matplotlib.widgets import Slider


def run_with_params(params):
    theta_rad = np.radians(params["theta_deg"])
    sigma = params["sigma_um"] * 1e-06
    tau = params["tau_fs"] * 1e-15
    x_max = params["x_max_um"] * 1e-06
    z_max = params["z_max_um"] * 1e-06
    grid_N = int(params["grid_size"])
    amp1 = params["amp1"]
    amp2 = params["amp2"]
    phase1 = np.radians(params["phase1_deg"])
    phase2 = np.radians(params["phase2_deg"])
    r, X, Z = SpaceTimeGrid.create_2d_xz_grid(x_max=x_max, z_max=z_max, size=grid_N)
    half_theta = theta_rad / 2.0
    k1 = K0 * np.array([np.sin(half_theta), 0.0, np.cos(half_theta)])
    k2 = K0 * np.array([-np.sin(half_theta), 0.0, np.cos(half_theta)])
    pol1 = Polarization.RCP(k1)
    pol2 = Polarization.LCP(k2)
    packet1 = PlaneWavePacket(
        k1, pol1, amplitude=amp1, phase=phase1, sigma=sigma, tau=tau
    )
    packet2 = PlaneWavePacket(
        k2, pol2, amplitude=amp2, phase=phase2, sigma=sigma, tau=tau
    )
    interf = Interference([packet1, packet2])
    E, B, F_rs = interf.field(r, t=0.0)
    S = Poynting.vector(E, B, time_averaged=False)
    Sx = S[0, :, :]
    Sz = S[2, :, :]
    F_sq = RiemannSilberstein.energy_density(F_rs)
    fig, ax = plt.subplots(figsize=(8, 6))
    im0 = ax.pcolormesh(
        X * 1000000.0, Z * 1000000.0, F_sq, shading="auto", cmap="magma"
    )
    plt.colorbar(im0, ax=ax, label="$|\\mathbf{F}_{RS}|^2$")
    x_1d = X[:, 0] * 1000000.0
    z_1d = Z[0, :] * 1000000.0
    ax.streamplot(
        x_1d, z_1d, Sx.T, Sz.T, color="white", density=1.2, linewidth=0.8, arrowsize=1.0
    )
    ax.set_title(f"Pole RS i Linie Poyntinga (theta = {params['theta_deg']})")
    ax.set_xlabel("x [um]")
    ax.set_ylabel("z [um]")
    plt.tight_layout()
    plt.show()


def run():
    print(
        "--- Analiza Zaawansowana: Sfera Poincarego, Spin (SAM) i Linie Poyntinga (Interaktywna) ---"
    )
    r, X, Z = SpaceTimeGrid.create_2d_xz_grid(x_max=4e-06, z_max=4e-06, size=80)
    t_init = 0.0
    theta_init = 30.0
    sigma_init = 4.0
    tau_init = 10.0
    amp1_init = 1.0
    amp2_init = 1.0
    phase1_init = 0.0
    phase2_init = 0.0

    def calc_fields(
        t_fs, theta_deg, sigma_um, tau_fs, amp1, amp2, phase1_deg, phase2_deg
    ):
        t_s = t_fs * 1e-15
        sigma_m = sigma_um * 1e-06
        tau_s = tau_fs * 1e-15
        theta = np.deg2rad(theta_deg)
        ph1 = np.deg2rad(phase1_deg)
        ph2 = np.deg2rad(phase2_deg)
        k1 = K0 * np.array([np.sin(theta), 0.0, np.cos(theta)])
        k2 = K0 * np.array([-np.sin(theta), 0.0, np.cos(theta)])
        pol1 = Polarization.RCP(k1)
        pol2 = Polarization.LCP(k2)
        p1 = PlaneWavePacket(
            k1, pol1, amplitude=amp1, phase=ph1, sigma=sigma_m, tau=tau_s
        )
        p2 = PlaneWavePacket(
            k2, pol2, amplitude=amp2, phase=ph2, sigma=sigma_m, tau=tau_s
        )
        interf = Interference([p1, p2])
        E, B, F_rs = interf.field(r, t=t_s)
        S_vec = Poynting.vector(E, B, time_averaged=False)
        Sx = S_vec[0, :, :]
        Sz = S_vec[2, :, :]
        F_sq = RiemannSilberstein.energy_density(F_rs)
        spin = RiemannSilberstein.spin_density(F_rs)
        spin_z = np.squeeze(spin[2])
        Ex, Ey = (E[0, :, :], E[1, :, :])
        S0, S1, S2, S3 = Polarization.stokes_parameters(Ex, Ey)
        return (F_sq, Sx, Sz, spin_z, S1, S2, S3)

    F_sq, Sx0, Sz0, spin_z, S1, S2, S3 = calc_fields(
        t_init,
        theta_init,
        sigma_init,
        tau_init,
        amp1_init,
        amp2_init,
        phase1_init,
        phase2_init,
    )
    visualizer = WaveVisualizer(X, Z)
    fig_rs, ax_rs = visualizer.plot_intensity(
        F_sq,
        title="Gestość energii RS |F|² + Linie Poyntinga (dwie wiązki)",
        show=False,
    )
    cp_rs = ax_rs.collections[0]
    x_1d = visualizer.X_um[:, 0]
    z_1d = visualizer.Z_um[0, :]
    stream_obj = ax_rs.streamplot(
        x_1d,
        z_1d,
        Sx0.T,
        Sz0.T,
        color="white",
        density=1.2,
        linewidth=0.8,
        arrowsize=1.0,
    )
    fig_spin, ax_spin = visualizer.plot_intensity(
        spin_z, title="Gestość spinu optycznego (SAM) – skladowa z", show=False
    )
    cp_spin = ax_spin.collections[0]
    fig_poincare = plt.figure(figsize=(9, 8))
    ax_p = fig_poincare.add_subplot(111, projection="3d")

    def draw_poincare(ax_p, S1, S2, S3):
        ax_p.cla()
        u = np.linspace(0, 2 * np.pi, 50)
        v = np.linspace(0, np.pi, 50)
        xs = np.outer(np.cos(u), np.sin(v))
        ys = np.outer(np.sin(u), np.sin(v))
        zs = np.outer(np.ones(50), np.cos(v))
        ax_p.plot_surface(xs, ys, zs, color="gray", alpha=0.12, edgecolor="none")
        for a, b, c in (
            ([-1, 1], [0, 0], [0, 0]),
            ([0, 0], [-1, 1], [0, 0]),
            ([0, 0], [0, 0], [-1, 1]),
        ):
            ax_p.plot(a, b, c, "k--", alpha=0.4)
        ax_p.text(1.15, 0, 0, "S1 (H/V)", fontsize=8)
        ax_p.text(0, 1.15, 0, "S2 (+45/-45)", fontsize=8)
        ax_p.text(0, 0, 1.15, "S3 (RCP)", fontsize=8)
        S_norm = np.sqrt(S1**2 + S2**2 + S3**2).ravel()
        S_norm[S_norm == 0] = 1.0
        s1 = S1.ravel() / S_norm
        s2 = S2.ravel() / S_norm
        s3 = S3.ravel() / S_norm
        step = max(1, len(s1) // 600)
        idx = np.arange(len(s1[::step]))
        ax_p.scatter(
            s1[::step], s2[::step], s3[::step], c=idx, cmap="jet", s=18, alpha=0.8
        )
        ax_p.set_xlabel("S1")
        ax_p.set_ylabel("S2")
        ax_p.set_zlabel("S3")
        ax_p.set_title("Sfera Poincarego – Rozklad stanow polaryzacji")
        ax_p.set_box_aspect([1, 1, 1])

    draw_poincare(ax_p, S1, S2, S3)
    fig_rs.subplots_adjust(bottom=0.62)

    def mka(y):
        return fig_rs.add_axes([0.12, y, 0.76, 0.025])

    sl_t = Slider(mka(0.52), "Czas $t$ [fs]", -50.0, 50.0, valinit=t_init)
    sl_theta = Slider(mka(0.45), "Kat $\\theta$ [deg]", 0.1, 89.9, valinit=theta_init)
    sl_sigma = Slider(mka(0.38), "Szer. $\\sigma$ [um]", 0.5, 10.0, valinit=sigma_init)
    sl_tau = Slider(mka(0.31), "Dlug. $\\tau$ [fs]", 1.0, 50.0, valinit=tau_init)
    sl_amp1 = Slider(mka(0.24), "Amplituda A1", 0.0, 3.0, valinit=amp1_init)
    sl_amp2 = Slider(mka(0.17), "Amplituda A2", 0.0, 3.0, valinit=amp2_init)
    sl_phase1 = Slider(mka(0.1), "Faza phi1 [deg]", 0.0, 360.0, valinit=phase1_init)
    sl_phase2 = Slider(mka(0.03), "Faza phi2 [deg]", 0.0, 360.0, valinit=phase2_init)

    def update(val):
        new_F, new_Sx, new_Sz, new_spin, new_S1, new_S2, new_S3 = calc_fields(
            sl_t.val,
            sl_theta.val,
            sl_sigma.val,
            sl_tau.val,
            sl_amp1.val,
            sl_amp2.val,
            sl_phase1.val,
            sl_phase2.val,
        )
        cp_rs.set_array(new_F.ravel())
        cp_rs.autoscale()
        for coll in list(ax_rs.collections):
            if coll != cp_rs:
                coll.remove()
        for patch in list(ax_rs.patches):
            patch.remove()
        ax_rs.streamplot(
            x_1d,
            z_1d,
            new_Sx.T,
            new_Sz.T,
            color="white",
            density=1.2,
            linewidth=0.8,
            arrowsize=1.0,
        )
        cp_spin.set_array(new_spin.ravel())
        cp_spin.autoscale()
        draw_poincare(ax_p, new_S1, new_S2, new_S3)
        fig_rs.canvas.draw_idle()
        fig_spin.canvas.draw_idle()
        fig_poincare.canvas.draw_idle()

    for sl in (
        sl_t,
        sl_theta,
        sl_sigma,
        sl_tau,
        sl_amp1,
        sl_amp2,
        sl_phase1,
        sl_phase2,
    ):
        sl.on_changed(update)
    visualizer.show()


if __name__ == "__main__":
    run()
