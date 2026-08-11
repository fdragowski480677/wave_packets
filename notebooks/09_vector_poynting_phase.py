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

# %% Theory
display(Math(r'''
\mathbf{S} = \frac{1}{2\mu_0}\Re(\mathbf{E}\times\mathbf{B}^*)
'''))

# %% Simulation Setup
r, X, Z = SpaceTimeGrid.create_2d_xz_grid(x_max=4e-06, z_max=4e-06, size=72)
visualizer = WaveVisualizer(X, Z)

# %% Interactive Visualization
def build_interactive_view():
    fig = plt.figure(figsize=(15, 11))
    ax_energy = fig.add_axes([0.05, 0.60, 0.40, 0.32])
    ax_vectors = fig.add_axes([0.55, 0.60, 0.40, 0.32])
    ax_poynting = fig.add_axes([0.05, 0.18, 0.90, 0.32])

    slider_specs = [
        ("t_fs", "t [fs]", -40.0, 40.0, 0.0, 0.1),
        ("theta_deg", "theta [deg]", 0.1, 89.0, 25.0, 0.1),
        ("sigma_um", "sigma [um]", 0.1, 20.0, 8.0, 0.1),
        ("tau_fs", "tau [fs]", 1.0, 50.0, 10.0, 0.1),
        ("amp1", "amp1", 0.0, 2.5, 1.0, 0.05),
        ("amp2", "amp2", 0.0, 2.5, 1.0, 0.05),
        ("phase1_deg", "phase1 [deg]", 0.0, 360.0, 0.0, 1.0),
        ("phase2_deg", "phase2 [deg]", 0.0, 360.0, 90.0, 1.0),
    ]
    sliders = {}
    for index, (name, label, minimum, maximum, value, step) in enumerate(slider_specs):
        bottom = 0.14 - index * 0.0175
        slider_axes = fig.add_axes([0.12, bottom, 0.76, 0.014])
        sliders[name] = Slider(
            slider_axes, label, minimum, maximum, valinit=value, valstep=step
        )

    quiv_E = None
    quiv_B = None
    quiv_S = None

    def refresh(_=None):
        nonlocal quiv_E, quiv_B, quiv_S
        t_s = sliders["t_fs"].val * 1e-15
        theta = np.deg2rad(sliders["theta_deg"].val)
        sigma_m = sliders["sigma_um"].val * 1e-06
        tau_s = sliders["tau_fs"].val * 1e-15
        phase1 = np.deg2rad(sliders["phase1_deg"].val)
        phase2 = np.deg2rad(sliders["phase2_deg"].val)
        k1 = K0 * np.array([np.sin(theta), 0.0, np.cos(theta)])
        k2 = K0 * np.array([-np.sin(theta), 0.0, np.cos(theta)])
        pol1 = Polarization.RCP(k1)
        pol2 = Polarization.LCP(k2)
        packet1 = PlaneWavePacket(
            k1,
            pol1,
            amplitude=sliders["amp1"].val,
            phase=phase1,
            sigma=sigma_m,
            tau=tau_s,
        )
        packet2 = PlaneWavePacket(
            k2,
            pol2,
            amplitude=sliders["amp2"].val,
            phase=phase2,
            sigma=sigma_m,
            tau=tau_s,
        )
        interference = Interference([packet1, packet2])
        E, B, _ = interference.field(r, t=t_s)
        S = Poynting.vector(E, B, time_averaged=False)
        Sx = np.squeeze(S[0, :, :])
        Sz = np.squeeze(S[2, :, :])
        Ex = np.real(np.squeeze(E[0, :, :]))
        Ez = np.real(np.squeeze(E[2, :, :]))
        Bx = np.real(np.squeeze(B[0, :, :]))
        Bz = np.real(np.squeeze(B[2, :, :]))
        intensity = Poynting.intensity(E, B)

        ax_energy.clear()
        visualizer.plot_intensity(
            intensity,
            title="Natężenie pola (E i B) w płaszczyźnie x-z",
            show=False,
            ax=ax_energy,
            colorbar=False,
        )
        ax_energy.set_xlabel("x [um]")
        ax_energy.set_ylabel("z [um]")

        ax_vectors.clear()
        ax_vectors.set_facecolor("black")
        ax_vectors.pcolormesh(
            visualizer.X_um,
            visualizer.Z_um,
            np.squeeze(intensity),
            cmap="inferno",
            shading="auto",
            alpha=0.35,
        )
        ax_vectors.set_aspect("equal", adjustable="box")
        step = 10
        e_mag = np.max(np.sqrt(Ex**2 + Ez**2)) if np.max(np.sqrt(Ex**2 + Ez**2)) > 1e-15 else 1.0
        b_mag = np.max(np.sqrt(Bx**2 + Bz**2)) if np.max(np.sqrt(Bx**2 + Bz**2)) > 1e-15 else 1.0
        
        ax_vectors.quiver(
            visualizer.X_um[::step, ::step],
            visualizer.Z_um[::step, ::step],
            Ex[::step, ::step] / e_mag,
            Ez[::step, ::step] / e_mag,
            color="cyan",
            alpha=0.85,
            pivot="mid",
            scale_units="xy",
            angles="xy",
            scale=0.5,
            width=0.006,
            zorder=6,
            label="E",
        )
        ax_vectors.quiver(
            visualizer.X_um[::step, ::step],
            visualizer.Z_um[::step, ::step],
            Bx[::step, ::step] / b_mag,
            Bz[::step, ::step] / b_mag,
            color="orange",
            alpha=0.7,
            pivot="mid",
            scale_units="xy",
            angles="xy",
            scale=0.5,
            width=0.005,
            zorder=7,
            label="B",
        )
        ax_vectors.set_title("Wektory E i B w przekroju x-z")
        ax_vectors.set_xlabel("x [um]")
        ax_vectors.set_ylabel("z [um]")
        ax_vectors.legend(loc="upper right")

        ax_poynting.clear()
        ax_poynting.set_facecolor("black")
        ax_poynting.pcolormesh(
            visualizer.X_um,
            visualizer.Z_um,
            np.squeeze(intensity),
            cmap="Greys_r",
            alpha=0.25,
            shading="auto",
        )
        ax_poynting.streamplot(
            visualizer.X_um[:, 0],
            visualizer.Z_um[0, :],
            Sx.T,
            Sz.T,
            color="cyan",
            density=1.2,
            linewidth=1.0,
            arrowsize=1.1,
        )
        ax_poynting.set_title("Wektor Poyntinga w płaszczyźnie x-z")
        ax_poynting.set_xlabel("x [um]")
        ax_poynting.set_ylabel("z [um]")

        fig.canvas.draw_idle()

    for slider in sliders.values():
        slider.on_changed(refresh)

    refresh()
    fig._wave_sliders = sliders
    fig._wave_refresh = refresh
    return fig


build_interactive_view()
plt.show(block=True)

# %%
