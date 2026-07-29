"""
rcp_lcp_parallel.py  –  Analiza 6
====================================
Superpozycja kolinearna dwóch pakietów o polaryzacji kołowej: RCP i LCP,
propagujących wzdłuż tej samej osi z (k1 = k2 = K0·ẑ).

Fizyka:
  RCP: E ~ (x̂ + iŷ)/√2   (skręt prawoskrętny)
  LCP: E ~ (x̂ − iŷ)/√2   (skręt lewoskrętny)

  Superpozycja RCP + LCP = √2·x̂  → polaryzacja liniowa wzdłuż x!
  Jest to fundamentalny wynik: każda polaryzacja liniowa daje się rozłożyć
  na dwie spójne polaryzacje kołowe o równych amplitudach.

  Przy nierównych amplitudach (A1 ≠ A2) superpozycja daje polaryzację eliptyczną.

Okna:
  1. Mapa natężenia I(x,z): jednorodna (brak prążków – brak interferencji kąta)
  2. Mapa elips polaryzacji: wszystkie elipsy mają ten sam kształt (linie)

Suwaki:
  • t [fs]   – czas (obserwacja obrotu elipsy w czasie)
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
from wave_packets.poynting import Poynting
from wave_packets.visualization import WaveVisualizer

import matplotlib.pyplot as plt
from matplotlib.widgets import Slider


def run():
    print("--- Analiza 7a: Superpozycja wiazek RCP i LCP kolinearnych (Interaktywna) ---")

    # Siatka 10×10 μm, 100×100 punktow
    r, X, Z = SpaceTimeGrid.create_2d_xz_grid(x_max=10e-6, z_max=10e-6, size=100)

    # Wartosci poczatkowe
    t_init     = 0.0
    sigma_init = 10.0  # [um]
    tau_init   = 10.0  # [fs]

    # Wspólny wektor falowy dla obu wiazek (propagacja kolinearna wzdluz z)
    k_vec = np.array([0, 0, K0])

    def calc_fields(t_fs, sigma_um, tau_fs):
        """
        Oblicza superpozycje RCP + LCP i zwraca natezenie oraz skladowe Ex, Ey.
        Przy równych amplitudach wynikowa polaryzacja jest liniowa wzdluz x.
        """
        t_s     = t_fs     * 1e-15
        sigma_m = sigma_um * 1e-6
        tau_s   = tau_fs   * 1e-15

        # Wektory polaryzacji kołowej dla tego samego k
        pol1 = Polarization.RCP(k_vec)
        pol2 = Polarization.LCP(k_vec)

        packet1 = PlaneWavePacket(k_vec, pol1, sigma=sigma_m, tau=tau_s)
        packet2 = PlaneWavePacket(k_vec, pol2, sigma=sigma_m, tau=tau_s)

        # Superpozycja (interferencja kolinearna)
        interference = Interference([packet1, packet2])
        E, B, _ = interference.field(r, t=t_s)

        Ex, Ey    = E[0, :, :], E[1, :, :]
        intensity = Poynting.intensity(E, B)
        return intensity, Ex, Ey

    # Obliczenia dla wartosci domyslnych
    intensity, Ex, Ey = calc_fields(t_init, sigma_init, tau_init)

    visualizer = WaveVisualizer(X, Z)

    # ── Wykres 1: Natezenie ──────────────────────────────────────────────────
    fig_int, ax_int = visualizer.plot_intensity(
        intensity, title="Natezenie RCP + LCP kolinearne", show=False)

    # ── Wykres 2: Mapa elips polaryzacji ─────────────────────────────────────
    fig_pol, ax_pol = visualizer.plot_polarization_map(
        Ex, Ey, step=5, title="Polaryzacja (Liniowa jako RCP+LCP)", show=False)

    cp_int = ax_int.collections[0]

    # ── Suwaki ────────────────────────────────────────────────────────────────
    fig_int.subplots_adjust(bottom=0.35)
    ax_slider_t     = fig_int.add_axes([0.2, 0.20, 0.6, 0.03])
    ax_slider_sigma = fig_int.add_axes([0.2, 0.12, 0.6, 0.03])
    ax_slider_tau   = fig_int.add_axes([0.2, 0.04, 0.6, 0.03])

    slider_t     = Slider(ax_slider_t,     'Czas $t$ [fs]',             -50.0, 50.0,  valinit=t_init)
    slider_sigma = Slider(ax_slider_sigma, 'Szerokosc $\\sigma$ [um]',   0.1,  20.0,  valinit=sigma_init)
    slider_tau   = Slider(ax_slider_tau,   'Dlugosc pulsu $\\tau$ [fs]',  1.0,  50.0,  valinit=tau_init)

    # Parametry do rysowania elips (const podczas calej sesji)
    t_vals = np.linspace(0, 2 * np.pi, 50)
    dx_um  = visualizer.X_um[1, 0] - visualizer.X_um[0, 0] if visualizer.X_um.shape[0] > 1 else 0.1

    def update(val):
        """Aktualizuje mape natezenia i elipsy polaryzacji po zmianie suwaka."""
        new_int, new_ex, new_ey = calc_fields(slider_t.val, slider_sigma.val, slider_tau.val)

        # Aktualizacja mapy natezenia
        cp_int.set_array(new_int.ravel())
        cp_int.autoscale()

        # Przeliczenie trajektorii elips i aktualizacja LineCollection
        lines = []
        step = 5
        for i in range(0, visualizer.X_um.shape[0], step):
            for j in range(0, visualizer.X_um.shape[1], step):
                ex, ey = new_ex[i, j], new_ey[i, j]

                # Trajektoria Re(E) przez jeden okres: E(t) = Re(E_complex · e^{-iωt})
                Ex_t = np.real(ex * np.exp(-1j * t_vals))
                Ey_t = np.real(ey * np.exp(-1j * t_vals))

                max_amp = max(np.abs(ex), np.abs(ey)) + 1e-15
                scale   = 0.4 * dx_um * step / max_amp
                x_pos   = visualizer.X_um[i, j] + Ex_t * scale
                y_pos   = visualizer.Z_um[i, j] + Ey_t * scale
                lines.append(np.column_stack([x_pos, y_pos]))

        # Aktualizacja segmentów LineCollection (szybsze niz pelne przerysowanie)
        ax_pol.collections[0].set_segments(lines)

        fig_int.canvas.draw_idle()
        fig_pol.canvas.draw_idle()

    slider_t.on_changed(update)
    slider_sigma.on_changed(update)
    slider_tau.on_changed(update)

    visualizer.show()


if __name__ == "__main__":
    run()
