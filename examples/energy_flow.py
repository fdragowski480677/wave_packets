"""
energy_flow.py  –  Analiza 9 & 10
=====================================
Wizualizacja przepływu energii (wektora Poyntinga) i gęstości energii
Riemanna-Silbersteina dla superpozycji wiązek RCP i LCP.

Fizyka:
  Wektor Poyntinga S(x,z) = (1/μ₀)·Re(E)×Re(B)  [W/m²]
  pokazuje lokalny kierunek i szybkość transportu energii.
  Linie strumienia S (streamlines) owijają się wokół obszarów dużej gęstości,
  ujawniając cyrkulacje i wiry charakterystyczne dla interferencji wiązek kołowych.

  Gęstość RS: |F|² = ε₀/2·|E|² + 1/(2μ₀)·|B|²
  jest proporcjonalna do gęstości energii EM i pokazuje obszary dużego natężenia.

  Wykres quiver (strzałki) wektora Poyntinga: każda strzałka pokazuje kierunek
  i (częściowo) moduł przepływu energii w danym punkcie.

Okna:
  1. Mapa gęstości RS |F|² (tle) ze suwakami
  2. Quiver wektora Poyntinga (S_x, S_z) – strzałki przepływu energii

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

from wave_packets.constants import K0, C, MU0
from wave_packets.polarization import Polarization
from wave_packets.wavepacket import PlaneWavePacket
from wave_packets.interference import Interference
from wave_packets.analysis import SpaceTimeGrid
from wave_packets.poynting import Poynting
from wave_packets.visualization import WaveVisualizer

import matplotlib.pyplot as plt
from matplotlib.widgets import Slider


def run():
    print("--- Analiza 9 & 10: Przeplyw energii Poyntinga i gestosc RS (Interaktywna) ---")

    # Obszar 4×4 μm; mniejszy rozmiar = lepiej widoczne wiry Poyntinga
    r, X, Z = SpaceTimeGrid.create_2d_xz_grid(x_max=4e-6, z_max=4e-6, size=60)

    # Wartosci poczatkowe
    t_init     = 0.0
    theta_init = 20.0  # kat miedzy wiazkami [deg]
    sigma_init = 10.0  # [um]
    tau_init   = 10.0  # [fs]

    def calc_fields(t_fs, theta_deg, sigma_um, tau_fs):
        """
        Oblicza wektor Poyntinga i gestosc RS dla superpozycji RCP+LCP.

        Zwraca:
          Sx, Sz     – skladowe wektora Poyntinga [W/m²]
          F_sq_density – gestosc energii RS |F|² [J/m³]
        """
        t_s   = t_fs   * 1e-15
        theta = np.deg2rad(theta_deg)

        # Wektory falowe symetrycznie rozchylone
        k1 = np.array([K0 * np.sin(theta), 0, K0 * np.cos(theta)])
        k2 = np.array([-K0 * np.sin(theta), 0, K0 * np.cos(theta)])

        pol1 = Polarization.RCP(k1)
        pol2 = Polarization.LCP(k2)

        sigma_m = sigma_um * 1e-6
        tau_s   = tau_fs   * 1e-15

        packet1 = PlaneWavePacket(k1, pol1, sigma=sigma_m, tau=tau_s)
        packet2 = PlaneWavePacket(k2, pol2, sigma=sigma_m, tau=tau_s)

        # Superpozycja dwoch wiazek
        interference = Interference([packet1, packet2])
        E, B, _ = interference.field(r, t=t_s)

        # Chwilowy wektor Poyntinga (nie uśredniony – widoczne detale cyrkulacji)
        S = Poynting.vector(E, B)
        Sx, Sz = S[0, :, :], S[2, :, :]

        # Gestosc RS: proporcjonalna do sumy |E|² i |B|², czynnik C^2 normalizuje jednostki
        F_sq_density = (np.sum(np.abs(E) ** 2, axis=0) +
                        (C ** 2) * np.sum(np.abs(B) ** 2, axis=0))
        return Sx, Sz, F_sq_density

    # Obliczenia poczatkowe
    Sx, Sz, F_sq_density = calc_fields(t_init, theta_init, sigma_init, tau_init)

    visualizer = WaveVisualizer(X, Z)

    # ── Wykres 1: Gestosc RS (tlo) ────────────────────────────────────────────
    fig_rs, ax_rs = visualizer.plot_intensity(
        F_sq_density,
        title="Gestosc Riemanna-Silbersteina |F|^2 (Optyczna Chiralnosc)",
        show=False)

    # ── Wykres 2: Quiver wektora Poyntinga ───────────────────────────────────
    fig_flow, ax_flow = plt.subplots(figsize=(8, 6))
    q_flow = ax_flow.quiver(visualizer.X_um, visualizer.Z_um, Sx, Sz, color='yellow')
    ax_flow.set_facecolor('black')   # ciemne tlo dla lepszej widocznosci zoltych strzalek
    ax_flow.set_title("Wektor Poyntinga (Przeplyw Energii)")
    ax_flow.set_xlabel('x [um]')
    ax_flow.set_ylabel('z [um]')

    cp_rs = ax_rs.collections[0]   # QuadMesh do aktualizacji

    # ── Suwaki (w oknie RS) ───────────────────────────────────────────────────
    fig_rs.subplots_adjust(bottom=0.35)
    ax_slider_t     = fig_rs.add_axes([0.2, 0.25, 0.6, 0.03])
    ax_slider_theta = fig_rs.add_axes([0.2, 0.18, 0.6, 0.03])
    ax_slider_sigma = fig_rs.add_axes([0.2, 0.11, 0.6, 0.03])
    ax_slider_tau   = fig_rs.add_axes([0.2, 0.04, 0.6, 0.03])

    slider_t     = Slider(ax_slider_t,     'Czas $t$ [fs]',             -50.0, 50.0,  valinit=t_init)
    slider_theta = Slider(ax_slider_theta, 'Kat $\\theta$ [deg]',         0.0,  90.0,  valinit=theta_init)
    slider_sigma = Slider(ax_slider_sigma, 'Szerokosc $\\sigma$ [um]',    0.1,  20.0,  valinit=sigma_init)
    slider_tau   = Slider(ax_slider_tau,   'Dlugosc pulsu $\\tau$ [fs]',  1.0,  50.0,  valinit=tau_init)

    def update(val):
        """Przelicza i aktualizuje oba wykresy po zmianie suwaka."""
        new_Sx, new_Sz, new_F = calc_fields(
            slider_t.val, slider_theta.val, slider_sigma.val, slider_tau.val)

        # Aktualizacja mapy RS
        cp_rs.set_array(new_F.ravel())
        cp_rs.autoscale()

        # Aktualizacja quiver: nowe skladowe wektora Poyntinga
        q_flow.set_UVC(new_Sx, new_Sz)

        fig_rs.canvas.draw_idle()
        fig_flow.canvas.draw_idle()

    slider_t.on_changed(update)
    slider_theta.on_changed(update)
    slider_sigma.on_changed(update)
    slider_tau.on_changed(update)

    visualizer.show()


if __name__ == "__main__":
    run()
