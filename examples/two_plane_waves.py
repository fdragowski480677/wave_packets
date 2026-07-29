"""
two_plane_waves.py  –  Analiza 4 & 5
======================================
Interferencja dwóch fal płaskich o tej samej polaryzacji (liniowej wzdłuż y),
propagujących symetrycznie pod kątem ±θ do osi z.

Fizyka:
  Dwie fale koherentne nakładają się tworząc prążki interferencyjne.
  Prążki widoczne są w natężeniu I(x,z) i w mapie fazy Ey(x,z).
  Okres prążków: Λ = λ / (2·sin θ)

  Zmiana kąta θ → zmiana okresu prążków (szerzej rozstawione przy małym θ).
  Zmiana czasu t → przesuwa prążki (ruch czoła fali).
  Zmiana σ/τ → zmiana zasięgu obszaru interferencji.

Okna:
  1. Mapa natężenia I(x,z) – prążki interferencyjne
  2. Mapa fazy Ey(x,z) – czoło fali superpozycji

Suwaki:
  • t [fs]   – czas
  • θ [deg]  – kąt rozwarcia (połowa kąta między wiązkami)
  • σ [μm]   – szerokość poprzeczna każdej wiązki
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
from wave_packets.poynting import Poynting
from wave_packets.visualization import WaveVisualizer

import matplotlib.pyplot as plt
from matplotlib.widgets import Slider


def run():
    print("--- Analiza 3 i 4: Interferencja dwoch fal (prazki)")

    # Obszar 10×10 μm, gęstsza siatka dla lepszej rozdzielczości prążków
    r, X, Z = SpaceTimeGrid.create_2d_xz_grid(x_max=10e-6, z_max=10e-6, size=200)

    # Wartosci poczatkowe
    t_init     = 0.0
    theta_init = 15.0  # kat rozwarcia [deg]; male katy → szerokie prązki
    sigma_init = 10.0  # [um]
    tau_init   = 10.0  # [fs]

    def calc_fields(t_fs, theta_deg, sigma_um, tau_fs):
        """
        Oblicza pole superpozycji dwoch identycznie spolaryzowanych fal.

        Wiazka 1: k1 = K0·(sin θ, 0, cos θ)  – kat +θ od osi z
        Wiazka 2: k2 = K0·(-sin θ, 0, cos θ) – kat -θ od osi z
        Obie maja polaryzacje liniowa wzdluz y (pol=[0,1,0]).

        Zwraca: intensity (natezenie), Ey (skladowa y do mapy fazy)
        """
        t_s   = t_fs   * 1e-15
        theta = np.deg2rad(theta_deg)

        # Wektory falowe rozchodzace sie symetrycznie pod katem theta od osi z
        k1 = np.array([K0 * np.sin(theta), 0, K0 * np.cos(theta)])
        k2 = np.array([-K0 * np.sin(theta), 0, K0 * np.cos(theta)])

        # Polaryzacja liniowa wzdluz y – obie wiazki moga interferowac
        pol1 = np.array([0, 1, 0])
        pol2 = np.array([0, 1, 0])

        sigma_m = sigma_um * 1e-6
        tau_s   = tau_fs * 1e-15

        packet1 = PlaneWavePacket(k1, pol1, sigma=sigma_m, tau=tau_s)
        packet2 = PlaneWavePacket(k2, pol2, sigma=sigma_m, tau=tau_s)

        # Superpozycja liniowa: E_total = E1 + E2
        interference = Interference([packet1, packet2])
        E, B, _ = interference.field(r, t=t_s)

        intensity = Poynting.intensity(E, B)
        Ey = E[1, :, :]   # skladowa y (wspólna dla obu wiazek)
        return intensity, Ey

    # Obliczenia dla wartosci domyslnych
    intensity, Ey = calc_fields(t_init, theta_init, sigma_init, tau_init)

    visualizer = WaveVisualizer(X, Z)

    # ── Wykres 1: Prązki interferencyjne (natezenie) ─────────────────────────
    fig_int, ax_int = visualizer.plot_intensity(
        intensity, title="Interferencja wiazek niekolinearnych - Prazki", show=False)

    # ── Wykres 2: Mapa fazy Ey ────────────────────────────────────────────────
    fig_phase, ax_phase = visualizer.plot_phase(
        Ey, title="Rozklad czola fali Ey", show=False)

    cp_int   = ax_int.collections[0]
    cp_phase = ax_phase.collections[0]

    # ── Suwaki (w oknie natezenia) ────────────────────────────────────────────
    fig_int.subplots_adjust(bottom=0.35)
    ax_slider_t     = fig_int.add_axes([0.2, 0.25, 0.6, 0.03])
    ax_slider_theta = fig_int.add_axes([0.2, 0.18, 0.6, 0.03])
    ax_slider_sigma = fig_int.add_axes([0.2, 0.11, 0.6, 0.03])
    ax_slider_tau   = fig_int.add_axes([0.2, 0.04, 0.6, 0.03])

    slider_t     = Slider(ax_slider_t,     'Czas $t$ [fs]',           -50.0, 50.0,  valinit=t_init)
    slider_theta = Slider(ax_slider_theta, 'Kat $\\theta$ [deg]',       0.0,  90.0,  valinit=theta_init)
    slider_sigma = Slider(ax_slider_sigma, 'Szerokosc $\\sigma$ [um]',  0.1,  20.0,  valinit=sigma_init)
    slider_tau   = Slider(ax_slider_tau,   'Dlugosc pulsu $\\tau$ [fs]', 1.0, 50.0,  valinit=tau_init)

    def update(val):
        """Przelicza i aktualizuje oba wykresy."""
        new_int, new_phase = calc_fields(
            slider_t.val, slider_theta.val, slider_sigma.val, slider_tau.val)

        cp_int.set_array(new_int.ravel())
        cp_int.autoscale()

        cp_phase.set_array(np.angle(np.squeeze(new_phase)).ravel())
        # Faza nie wymaga autoscale – zakres jest zawsze (−π, π)

        fig_int.canvas.draw_idle()
        fig_phase.canvas.draw_idle()

    slider_t.on_changed(update)
    slider_theta.on_changed(update)
    slider_sigma.on_changed(update)
    slider_tau.on_changed(update)

    visualizer.show()


if __name__ == "__main__":
    run()
