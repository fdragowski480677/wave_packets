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
from wave_packets.physics.rs_vector import RiemannSilberstein
from wave_packets.visualization import WaveVisualizer

# %% Theory
display(Math(r'''
\mathbf{F} = \sqrt{\frac{\epsilon_0}{2}} \left( \mathbf{E} + i c \mathbf{B} \right), \quad \rho_{spin} = \text{Im}(\mathbf{F}^* \times \mathbf{F})
''' ))

# %% Simulation Setup
r, X, Z = SpaceTimeGrid.create_2d_xz_grid(x_max=4e-06, z_max=4e-06, size=80)
visualizer = WaveVisualizer(X, Z)

# %% Interactive Visualization
def build_interactive_view():
    fig = plt.figure(figsize=(15, 12))
    ax_rs = fig.add_axes([0.05, 0.60, 0.40, 0.33], projection=None)
    ax_spin = fig.add_axes([0.55, 0.60, 0.40, 0.33])
    ax_poincare = fig.add_axes([0.30, 0.23, 0.40, 0.30], projection="3d")
    slider_specs = [
        ("t_fs", "t [fs]", -50.0, 50.0, 0.0, 0.1),
        ("theta_deg", "theta [deg]", 0.1, 89.0, 30.0, 0.1),
        ("sigma_um", "sigma [um]", 0.1, 20.0, 4.0, 0.1),
        ("tau_fs", "tau [fs]", 1.0, 50.0, 10.0, 0.1),
        ("amp1", "amp1", 0.1, 2.0, 1.0, 0.1),
        ("amp2", "amp2", 0.1, 2.0, 1.0, 0.1),
        ("phase1_deg", "phase1 [deg]", 0.0, 360.0, 0.0, 1.0),
        ("phase2_deg", "phase2 [deg]", 0.0, 360.0, 0.0, 1.0),
    ]
    sliders = {}
    for index, (name, label, minimum, maximum, value, step) in enumerate(slider_specs):
        bottom = 0.16 - index * 0.018
        slider_axes = fig.add_axes([0.12, bottom, 0.76, 0.015])
        sliders[name] = Slider(slider_axes, label, minimum, maximum, valinit=value, valstep=step)

    def refresh(_=None):
        t_s = sliders["t_fs"].val * 1e-15
        sigma_m = sliders["sigma_um"].val * 1e-06
        tau_s = sliders["tau_fs"].val * 1e-15
        theta = np.deg2rad(sliders["theta_deg"].val)
        ph1 = np.deg2rad(sliders["phase1_deg"].val)
        ph2 = np.deg2rad(sliders["phase2_deg"].val)
        k1 = K0 * np.array([np.sin(theta), 0.0, np.cos(theta)])
        k2 = K0 * np.array([-np.sin(theta), 0.0, np.cos(theta)])
        pol1 = Polarization.RCP(k1)
        pol2 = Polarization.LCP(k2)
        p1 = PlaneWavePacket(k1, pol1, amplitude=sliders["amp1"].val, phase=ph1, sigma=sigma_m, tau=tau_s)
        p2 = PlaneWavePacket(k2, pol2, amplitude=sliders["amp2"].val, phase=ph2, sigma=sigma_m, tau=tau_s)
        interf = Interference([p1, p2])
        E, B, F_rs = interf.field(r, t=t_s)
        S_vec = Poynting.vector(E, B, time_averaged=False)
        Sx, Sz = S_vec[0, :, :], S_vec[2, :, :]
        F_sq = RiemannSilberstein.energy_density(F_rs)
        spin = RiemannSilberstein.spin_density(F_rs)
        spin_z = np.squeeze(spin[2])
        Ex, Ey = E[0, :, :], E[1, :, :]
        S0, S1, S2, S3 = Polarization.stokes_parameters(Ex, Ey)

        visualizer.plot_intensity(
            F_sq,
            title="Gestość energii RS |F|² + Linie Poyntinga",
            show=False,
            ax=ax_rs,
            colorbar=False,
        )
        x_1d = visualizer.X_um[:, 0]
        z_1d = visualizer.Z_um[0, :]
        ax_rs.streamplot(x_1d, z_1d, Sx.T, Sz.T, color="white", density=1.2, linewidth=0.8, arrowsize=1.0)
        ax_rs.set_facecolor("black")
        ax_rs.set_title("Gestość energii RS |F|² + Linie Poyntinga")
        ax_rs.set_xlabel("x [um]")
        ax_rs.set_ylabel("z [um]")

        visualizer.plot_spin_density(
            spin_z,
            title="Gestość spinu optycznego (SAM) – skladowa z",
            show=False,
            ax=ax_spin,
            colorbar=False,
        )

        visualizer.plot_poincare_sphere(
            S1,
            S2,
            S3,
            title="Sfera Poincarego – Rozklad stanow polaryzacji",
            show=False,
            ax=ax_poincare,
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
