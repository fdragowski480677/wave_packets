# %% Imports
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display, Math
import ipywidgets as widgets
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

# %% Interactive Visualization
def interactive_plot(t_fs=0.0, theta_deg=30.0, sigma_um=4.0, tau_fs=10.0, amp1=1.0, amp2=1.0, phase1_deg=0.0, phase2_deg=0.0):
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
    p1 = PlaneWavePacket(k1, pol1, amplitude=amp1, phase=ph1, sigma=sigma_m, tau=tau_s)
    p2 = PlaneWavePacket(k2, pol2, amplitude=amp2, phase=ph2, sigma=sigma_m, tau=tau_s)
    interf = Interference([p1, p2])
    E, B, F_rs = interf.field(r, t=t_s)
    S_vec = Poynting.vector(E, B, time_averaged=False)
    Sx, Sz = S_vec[0, :, :], S_vec[2, :, :]
    F_sq = RiemannSilberstein.energy_density(F_rs)
    spin = RiemannSilberstein.spin_density(F_rs)
    spin_z = np.squeeze(spin[2])
    Ex, Ey = E[0, :, :], E[1, :, :]
    S0, S1, S2, S3 = Polarization.stokes_parameters(Ex, Ey)
    
    # Plot 1: RS Energy Density and Poynting Lines
    plt.figure(figsize=(8, 6))
    visualizer.plot_intensity(F_sq, title="Gestość energii RS |F|² + Linie Poyntinga", show=False)
    ax_rs = plt.gca()
    x_1d = visualizer.X_um[:, 0]
    z_1d = visualizer.Z_um[0, :]
    ax_rs.streamplot(x_1d, z_1d, Sx.T, Sz.T, color="white", density=1.2, linewidth=0.8, arrowsize=1.0)
    plt.show()

    # Plot 2: Spin Density
    plt.figure(figsize=(8, 6))
    visualizer.plot_intensity(spin_z, title="Gestość spinu optycznego (SAM) – skladowa z", show=False)
    plt.show()

    # Plot 3: Poincare Sphere
    fig_poincare = plt.figure(figsize=(9, 8))
    ax_p = fig_poincare.add_subplot(111, projection="3d")
    u, v = np.linspace(0, 2 * np.pi, 50), np.linspace(0, np.pi, 50)
    xs = np.outer(np.cos(u), np.sin(v))
    ys = np.outer(np.sin(u), np.sin(v))
    zs = np.outer(np.ones(50), np.cos(v))
    ax_p.plot_surface(xs, ys, zs, color="gray", alpha=0.12, edgecolor="none")
    for a, b, c in ([(-1, 1), (0, 0), (0, 0)], ([0, 0], (-1, 1), [0, 0]), ([0, 0], [0, 0], (-1, 1))):
        ax_p.plot(a, b, c, "k--", alpha=0.4)
    ax_p.text(1.15, 0, 0, "S1 (H/V)", fontsize=8)
    ax_p.text(0, 1.15, 0, "S2 (+45/-45)", fontsize=8)
    ax_p.text(0, 0, 1.15, "S3 (RCP)", fontsize=8)
    S_norm = np.sqrt(S1**2 + S2**2 + S3**2).ravel()
    S_norm[S_norm == 0] = 1.0
    s1, s2, s3 = S1.ravel()/S_norm, S2.ravel()/S_norm, S3.ravel()/S_norm
    step = max(1, len(s1) // 600)
    idx = np.arange(len(s1[::step]))
    ax_p.scatter(s1[::step], s2[::step], s3[::step], c=idx, cmap="jet", s=18, alpha=0.8)
    ax_p.set_xlabel("S1"); ax_p.set_ylabel("S2"); ax_p.set_zlabel("S3")
    ax_p.set_title("Sfera Poincarego – Rozklad stanow polaryzacji")
    ax_p.set_box_aspect([1, 1, 1])
    plt.show()

widgets.interact(
    interactive_plot, 
    t_fs=widgets.FloatSlider(min=-50.0, max=50.0, step=0.1, value=0.0),
    theta_deg=widgets.FloatSlider(min=0.1, max=89.0, step=0.1, value=30.0),
    sigma_um=widgets.FloatSlider(min=0.1, max=20.0, step=0.1, value=4.0),
    tau_fs=widgets.FloatSlider(min=1.0, max=50.0, step=0.1, value=10.0),
    amp1=widgets.FloatSlider(min=0.1, max=2.0, step=0.1, value=1.0),
    amp2=widgets.FloatSlider(min=0.1, max=2.0, step=0.1, value=1.0),
    phase1_deg=widgets.FloatSlider(min=0.0, max=360.0, step=1.0, value=0.0),
    phase2_deg=widgets.FloatSlider(min=0.0, max=360.0, step=1.0, value=0.0)
);
