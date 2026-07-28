import numpy as np
import matplotlib.pyplot as plt

from wave_packets.constants import K0
from wave_packets.polarization import Polarization
from wave_packets.wavepacket import PlaneWavePacket
from wave_packets.interference import Interference
from wave_packets.analysis import SpaceTimeGrid
from wave_packets.poynting import Poynting
from wave_packets.riemann_silberstein import RiemannSilberstein


def run_with_params(params):
    """
    Uruchamia symulację zaawansowaną z parametrami przekazanymi dynamicznie z GUI.
    """
    theta_rad = np.radians(params["theta_deg"])
    sigma = params["sigma_um"] * 1e-6
    tau = params["tau_fs"] * 1e-15
    
    x_max = params["x_max_um"] * 1e-6
    z_max = params["z_max_um"] * 1e-6
    grid_N = int(params["grid_size"])
    
    amp1 = params["amp1"]
    amp2 = params["amp2"]
    phase1 = np.radians(params["phase1_deg"])
    phase2 = np.radians(params["phase2_deg"])

    # Tworzenie siatki czasoprzestrzennej
    r, X, Z = SpaceTimeGrid.create_2d_xz_grid(x_max=x_max, z_max=z_max, size=grid_N)

    # Wektory falowe
    half_theta = theta_rad / 2.0
    k1 = K0 * np.array([np.sin(half_theta), 0.0, np.cos(half_theta)])
    k2 = K0 * np.array([-np.sin(half_theta), 0.0, np.cos(half_theta)])

    # Polaryzacje
    pol1 = Polarization.RCP(k1)
    pol2 = Polarization.LCP(k2)

    # Pakiety falowe
    packet1 = PlaneWavePacket(k1, pol1, amplitude=amp1, phase=phase1, sigma=sigma, tau=tau)
    packet2 = PlaneWavePacket(k2, pol2, amplitude=amp2, phase=phase2, sigma=sigma, tau=tau)

    # Interference
    interf = Interference([packet1, packet2])
    E, B, F_rs = interf.field(r, t=0.0)

    # Obliczenia wielkości fizycznych
    S = Poynting.vector(E, B, time_averaged=False)
    Sx, Sz = S[0, :, :], S[2, :, :]
    F_sq = RiemannSilberstein.energy_density(F_rs)

    # Wykresy
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    im0 = axes[0].pcolormesh(X * 1e6, Z * 1e6, F_sq, shading='auto', cmap='magma')
    plt.colorbar(im0, ax=axes[0], label=r'$|\mathbf{F}_{RS}|^2 \quad [\mathrm{J/m^3}]$')
    axes[0].streamplot(
        X[:, 0] * 1e6, Z[0, :] * 1e6, Sx.T, Sz.T, 
        color='white', density=1.2, linewidth=0.8, arrowsize=1.0
    )
    axes[0].set_title(f"Pole RS i Linie Poyntinga (θ = {params['theta_deg']}°)")
    axes[0].set_xlabel("x [μm]")
    axes[0].set_ylabel("z [μm]")

    backflow_mask = np.where(Sz < 0, Sz, 0)
    im1 = axes[1].pcolormesh(X * 1e6, Z * 1e6, backflow_mask, shading='auto', cmap='coolwarm')
    plt.colorbar(im1, ax=axes[1], label=r'$S_z < 0 \quad [\mathrm{W/m^2}]$')
    axes[1].set_title("Obszary Przepływu Wstecznego Energii ($S_z < 0$)")
    axes[1].set_xlabel("x [μm]")
    axes[1].set_ylabel("z [μm]")

    plt.tight_layout()
    plt.show()

def run():
    """
    Standardowy punkt wejścia wywoływany z konsolowego menu main.py.
    Uruchamia symulację z domyślnym zestawem parametrów.
    """
    default_params = {
        "theta_deg": 30.0,
        "sigma_um": 4.0,
        "tau_fs": 10.0,
        "amp1": 1.0,
        "amp2": 1.0,
        "phase1_deg": 0.0,
        "phase2_deg": 0.0,
        "grid_size": 100,
        "x_max_um": 10.0,
        "z_max_um": 10.0,
    }
    run_with_params(default_params)


if __name__ == "__main__":
    run()
