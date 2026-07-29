"""
polarization_texture.py  –  Analiza 7
========================================
Mapowanie przestrzenne parametrów Stokesa i wizualizacja sfery Poincarégo
dla superpozycji dwóch niekolinearnych wiązek RCP i LCP.

Fizyka:
  Dwie wiązki (RCP i LCP) schodzące się pod kątem ±θ tworzą w obszarze
  nakładania przestrzennie zmienną polaryzację – "teksturę polaryzacji".
  Każdy punkt siatki ma inny lokalny stan polaryzacji (inny punkt na sferze Poincarégo).

  Parametry Stokesa:
    S0 = |Ex|² + |Ey|²  – natężenie (zawsze > 0)
    S1 = |Ex|² − |Ey|²  – dominacja H (>0) vs V (<0)
    S2 = 2Re(ExEy*)      – dominacja +45° (>0) vs -45° (<0)
    S3 = 2Im(ExEy*)      – dominacja LCP (>0) vs RCP (<0)

Okno:
  1. Cztery podwykresy S0, S1, S2, S3 (mapa 2×2) ze suwakami

Suwaki:
  • t [fs]   – czas
  • θ [deg]  – kąt między wiązkami
  • σ [μm]   – szerokość wiązki
  • τ [fs]   – czas trwania impulsu
"""
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from wave_packets.constants import K0
from wave_packets.polarization import Polarization
from wave_packets.wavepacket import PlaneWavePacket
from wave_packets.interference import Interference
from wave_packets.analysis import SpaceTimeGrid
from wave_packets.visualization import WaveVisualizer

import matplotlib.pyplot as plt
from matplotlib.widgets import Slider


def run():
    print("--- Analiza 8: Mapowanie parametrow Stokesa i Sfery Poincarego (Interaktywne) ---")

    # Obszar 4×4 μm – maly, zeby tekstura polaryzacji byla dobrze widoczna
    r, X, Z = SpaceTimeGrid.create_2d_xz_grid(x_max=4e-6, z_max=4e-6, size=80)

    # Wartosci poczatkowe suwaków
    t_init     = 0.0
    theta_init = 20.0  # kat miedzy wiazkami [deg]
    sigma_init = 10.0  # [um]
    tau_init   = 10.0  # [fs]

    def calc_fields(t_fs, theta_deg, sigma_um, tau_fs):
        """
        Oblicza parametry Stokesa dla superpozycji RCP+LCP (niekolinearnych).

        Wiazka 1 (RCP): k1 = K0·(sin θ, 0, cos θ)
        Wiazka 2 (LCP): k2 = K0·(-sin θ, 0, cos θ)

        Zwraca czworke (S0, S1, S2, S3) – skalarne mapy na siatce (Nx, Nz).
        """
        t_s   = t_fs   * 1e-15
        theta = np.deg2rad(theta_deg)

        # Wektory falowe pod katem theta
        k1 = np.array([K0 * np.sin(theta), 0, K0 * np.cos(theta)])
        k2 = np.array([-K0 * np.sin(theta), 0, K0 * np.cos(theta)])

        # Ortogonalne stany kołowe
        pol1 = Polarization.RCP(k1)
        pol2 = Polarization.LCP(k2)

        sigma_m = sigma_um * 1e-6
        tau_s   = tau_fs   * 1e-15

        packet1 = PlaneWavePacket(k1, pol1, sigma=sigma_m, tau=tau_s)
        packet2 = PlaneWavePacket(k2, pol2, sigma=sigma_m, tau=tau_s)

        # Superpozycja: E_total = E_RCP + E_LCP
        interference = Interference([packet1, packet2])
        E, _, _ = interference.field(r, t=t_s)

        # Obliczenie parametrów Stokesa z lokalnych Ex, Ey
        Ex, Ey = E[0, :, :], E[1, :, :]
        return Polarization.stokes_parameters(Ex, Ey)

    # Obliczenia dla wartosci domyslnych
    S0, S1, S2, S3 = calc_fields(t_init, theta_init, sigma_init, tau_init)

    visualizer = WaveVisualizer(X, Z)

    # ── Wykres: 4 mapy Stokesa (uklad 2x2) ───────────────────────────────────
    fig_stokes, axs_stokes = visualizer.plot_stokes_maps(S0, S1, S2, S3, show=False)

    # Pobieramy obiekty QuadMesh z każdego subpanelu do pozniejszej aktualizacji
    cp_S0 = axs_stokes[0, 0].collections[0]
    cp_S1 = axs_stokes[0, 1].collections[0]
    cp_S2 = axs_stokes[1, 0].collections[0]
    cp_S3 = axs_stokes[1, 1].collections[0]

    # ── Suwaki ────────────────────────────────────────────────────────────────
    fig_stokes.subplots_adjust(bottom=0.35)
    ax_slider_t     = fig_stokes.add_axes([0.2, 0.25, 0.6, 0.03])
    ax_slider_theta = fig_stokes.add_axes([0.2, 0.18, 0.6, 0.03])
    ax_slider_sigma = fig_stokes.add_axes([0.2, 0.11, 0.6, 0.03])
    ax_slider_tau   = fig_stokes.add_axes([0.2, 0.04, 0.6, 0.03])

    slider_t     = Slider(ax_slider_t,     'Czas $t$ [fs]',             -50.0, 50.0,  valinit=t_init)
    slider_theta = Slider(ax_slider_theta, 'Kat $\\theta$ [deg]',         0.0,  90.0,  valinit=theta_init)
    slider_sigma = Slider(ax_slider_sigma, 'Szerokosc $\\sigma$ [um]',    0.1,  20.0,  valinit=sigma_init)
    slider_tau   = Slider(ax_slider_tau,   'Dlugosc pulsu $\\tau$ [fs]',  1.0,  50.0,  valinit=tau_init)

    def update(val):
        """Przelicza parametry Stokesa i aktualizuje cztery mapy."""
        S0_n, S1_n, S2_n, S3_n = calc_fields(
            slider_t.val, slider_theta.val, slider_sigma.val, slider_tau.val)

        cp_S0.set_array(S0_n.ravel())
        cp_S1.set_array(S1_n.ravel())
        cp_S2.set_array(S2_n.ravel())
        cp_S3.set_array(S3_n.ravel())

        # Autoscale dla kazdej mapy osobno (S0 moze byc znacznie wieksze od S1..S3)
        cp_S0.autoscale()
        cp_S1.autoscale()
        cp_S2.autoscale()
        cp_S3.autoscale()

        fig_stokes.canvas.draw_idle()

    slider_t.on_changed(update)
    slider_theta.on_changed(update)
    slider_sigma.on_changed(update)
    slider_tau.on_changed(update)

    visualizer.show()


if __name__ == "__main__":
    run()
