"""
gaussian_packet.py  –  Analiza 3
===================================
Wizualizacja ewolucji czasowej gaussowskiego pakietu falowego.

Pakiet startuje z pozycji z₀ = −5 μm i propaguje w kierunku +z.
W t=0 centrum pakietu jest w z₀; przy t>0 przesuwa się do z₀ + c·t.

Okno:
  1. Mapa natężenia I(x,z,t): kolorowa mapa 2D natężenia pola EM

Suwaki:
  • t [fs]   – czas (0..100 fs); przesuwa pakiet w górę wzdłuż z
  • σ [μm]   – szerokość poprzeczna wiązki
  • τ [fs]   – czas trwania impulsu (węższy τ = krótszy pakiet w przestrzeni)

Fizyczna interpretacja:
  Gaussowska obwiednia porusza się z prędkością grupową v_g = c (próżnia),
  nie rozpraszając się (brak dyspersji w modelu fali płaskiej).
"""
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from wave_packets.constants import K0, C
from wave_packets.polarization import Polarization
from wave_packets.wavepacket import PlaneWavePacket
from wave_packets.analysis import SpaceTimeGrid
from wave_packets.poynting import Poynting
from wave_packets.visualization import WaveVisualizer

import matplotlib.pyplot as plt
from matplotlib.widgets import Slider


def run():
    print("--- Obwiednia Gaussowska w ewolucji czasowej (Interaktywna) ---")

    # Duzy obszar 20×20 μm, zeby caly pakiet zmieszcil sie w róznych chwilach czasu
    r, X, Z = SpaceTimeGrid.create_2d_xz_grid(x_max=20e-6, z_max=20e-6, size=150)

    # Wartosci poczatkowe
    t_init     = 0.0   # czas [fs]
    sigma_init = 2.0   # szerokosc poprzeczna [um]
    tau_init   = 10.0  # czas trwania impulsu [fs]

    # Propagacja wzdluz osi z, polaryzacja liniowa
    k_vec = np.array([0, 0, K0])
    pol   = Polarization.linear(k_vec, alpha=0)

    def calc_fields(t_fs, sigma_um, tau_fs):
        """
        Tworzy pakiet z przesuniętym centrum (r0=[0,0,-5μm]) i oblicza natezenie.
        Przesuniecie r0 sprawia, ze pakiet w t=0 jest na lewym skraju obszaru
        i mozna obserwowac jego wjazd i przejscie przez obszar symulacji.
        """
        sigma_m = sigma_um * 1e-6
        tau_s   = tau_fs * 1e-15
        t_s     = t_fs   * 1e-15

        # r0=[0,0,-5e-6]: centrum pakietu w z=-5 μm przy t=0
        packet    = PlaneWavePacket(k_vec, pol, sigma=sigma_m, tau=tau_s,
                                    r0=np.array([0, 0, -5e-6]))
        E, B      = packet.field(r, t=t_s)
        intensity = Poynting.intensity(E, B)
        return intensity

    # Obliczenia dla wartosci domyslnych
    intensity = calc_fields(t_init, sigma_init, tau_init)

    visualizer = WaveVisualizer(X, Z)

    # ── Wykres: Mapa natezenia ────────────────────────────────────────────────
    fig_int, ax_int = visualizer.plot_intensity(
        intensity, title="Propagacja pakietu Gaussowskiego", show=False)
    cp_int = ax_int.collections[0]   # QuadMesh do aktualizacji

    # ── Suwaki ───────────────────────────────────────────────────────────────
    fig_int.subplots_adjust(bottom=0.35)
    ax_slider_t     = fig_int.add_axes([0.2, 0.20, 0.6, 0.03])
    ax_slider_sigma = fig_int.add_axes([0.2, 0.12, 0.6, 0.03])
    ax_slider_tau   = fig_int.add_axes([0.2, 0.04, 0.6, 0.03])

    # Czas od 0 do 100 fs – pakiet startuje na dole, konczy na gorze obszaru
    slider_t     = Slider(ax_slider_t,     'Czas $t$ [fs]',                   0.0, 100.0, valinit=t_init)
    slider_sigma = Slider(ax_slider_sigma, 'Szer. poprzeczna $\\sigma$ [um]',  0.5,  20.0, valinit=sigma_init)
    slider_tau   = Slider(ax_slider_tau,   'Szer. czasowa $\\tau$ [fs]',       1.0,  50.0, valinit=tau_init)

    def update(val):
        """Przelicza natezenie i aktualizuje mape kolorow."""
        new_int = calc_fields(slider_t.val, slider_sigma.val, slider_tau.val)
        cp_int.set_array(new_int.ravel())
        cp_int.autoscale()   # automatyczne skalowanie zakresu kolorow
        fig_int.canvas.draw_idle()

    slider_t.on_changed(update)
    slider_sigma.on_changed(update)
    slider_tau.on_changed(update)

    visualizer.show()


if __name__ == "__main__":
    run()
