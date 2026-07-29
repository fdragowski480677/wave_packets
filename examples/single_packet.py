"""
single_packet.py  –  Analiza 1 & 2
====================================
Wizualizacja pojedynczego gaussowskiego pakietu fali płaskiej
z polaryzacją liniową wzdłuż osi x, propagującego w kierunku z.

Okna:
  1. Czoło fali (faza Ex): mapa kolorów φ(x,z) = arg(Ex) ∈ (−π, π]
     → pokazuje położenie grzbietów i dolin fali w przestrzeni
  2. Profil natężenia 3D: powierzchnia I(x,z) = |⟨S⟩|
     → wizualizuje gaussowski kształt obwiedni

Suwaki (w oknie fazy):
  • t [fs]   – czas; przesuwa obwiednię wzdłuż z (propagacja)
  • σ [μm]   – szerokość poprzeczna wiązki (grubość promienia)
  • τ [fs]   – czas trwania impulsu (długość przestrzennego pakietu = c·τ)
"""
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from wave_packets.constants import K0
from wave_packets.polarization import Polarization
from wave_packets.wavepacket import PlaneWavePacket
from wave_packets.analysis import SpaceTimeGrid
from wave_packets.poynting import Poynting
from wave_packets.visualization import WaveVisualizer

import matplotlib.pyplot as plt
from matplotlib.widgets import Slider


def run():
    print("--- Analiza 1 i 2: Pojedynczy pakiet Gaussowski (Interaktywny) ---")

    # Siatka 2D 150×150 punktow w obszarze 10×10 μm (domyslne wartosci X_MAX, Z_MAX)
    r, X, Z = SpaceTimeGrid.create_2d_xz_grid(size=150)

    # Wartosci poczatkowe suwaków
    t_init     = 0.0   # czas [fs]
    sigma_init = 2.0   # szerokosc poprzeczna [um]
    tau_init   = 10.0  # czas trwania impulsu [fs]

    # Fala plaska w kierunku z, polaryzacja liniowa wzdluz x (alpha=0 → e1)
    k_vec = np.array([0, 0, K0])
    pol   = Polarization.linear(k_vec, alpha=0)

    def calc_fields(t_fs, sigma_um, tau_fs):
        """
        Tworzy pakiet z aktualnymi parametrami i zwraca:
          intensity – natezenie |<S>| do wykresu 3D
          Ex        – skladowa x pola E (do mapy fazy)
        """
        sigma_m = sigma_um * 1e-6   # um -> m
        tau_s   = tau_fs * 1e-15    # fs -> s
        t_s     = t_fs   * 1e-15    # fs -> s

        packet    = PlaneWavePacket(k_vec, pol, amplitude=1.0, sigma=sigma_m, tau=tau_s)
        E, B      = packet.field(r, t=t_s)
        intensity = Poynting.intensity(E, B)
        Ex        = E[0, :, :]  # skladowa Ex (prostopadle do plaszczyzny XZ)
        return intensity, Ex

    # Obliczenia dla wartosci domyslnych
    intensity, Ex = calc_fields(t_init, sigma_init, tau_init)

    visualizer = WaveVisualizer(X, Z)

    # ── Wykres 1: Czoło fali (mapa fazy Ex) ─────────────────────────────────
    fig_phase, ax_phase = visualizer.plot_phase(
        Ex, title="Rozklad przestrzenny czola fali Re(Ex)", show=False)
    cp_phase = ax_phase.collections[0]   # QuadMesh do pozniejszej aktualizacji

    # ── Wykres 2: Profil natezenia 3D ────────────────────────────────────────
    intensity_sq = np.squeeze(intensity)
    fig_3d = plt.figure(figsize=(10, 7))
    ax_3d  = fig_3d.add_subplot(111, projection='3d')
    surf = ax_3d.plot_surface(
        visualizer.X_um, visualizer.Z_um, intensity_sq,
        cmap='inferno', edgecolor='none')
    fig_3d.colorbar(surf, ax=ax_3d, label='Natezenie [W/m^2]')
    ax_3d.set_title("Pakiet Gaussowski - Profil Natezenia 3D")
    ax_3d.set_xlabel('x [um]')
    ax_3d.set_ylabel('z [um]')
    plt.tight_layout()

    # ── Suwaki (w oknie fazy) ─────────────────────────────────────────────────
    fig_phase.subplots_adjust(bottom=0.35)
    ax_slider_t     = fig_phase.add_axes([0.2, 0.20, 0.6, 0.03])
    ax_slider_sigma = fig_phase.add_axes([0.2, 0.12, 0.6, 0.03])
    ax_slider_tau   = fig_phase.add_axes([0.2, 0.04, 0.6, 0.03])

    slider_t     = Slider(ax_slider_t,     'Czas $t$ [fs]',                  -50.0, 50.0,  valinit=t_init)
    slider_sigma = Slider(ax_slider_sigma, 'Szer. poprzeczna $\\sigma$ [um]',  0.5,  20.0, valinit=sigma_init)
    slider_tau   = Slider(ax_slider_tau,   'Szer. czasowa $\\tau$ [fs]',       1.0,  50.0, valinit=tau_init)

    def update(val):
        """Przelicza pola i aktualizuje oba wykresy po zmianie suwaka."""
        new_int, new_ex = calc_fields(slider_t.val, slider_sigma.val, slider_tau.val)

        # Aktualizacja mapy fazy (QuadMesh.set_array przyjmuje spłaszczoną tablicę)
        cp_phase.set_array(np.angle(np.squeeze(new_ex)).ravel())
        fig_phase.canvas.draw_idle()

        # Wykres 3D wymaga pełnego przerysowania (plot_surface nie ma set_array)
        ax_3d.clear()
        ax_3d.plot_surface(
            visualizer.X_um, visualizer.Z_um, np.squeeze(new_int),
            cmap='inferno', edgecolor='none')
        ax_3d.set_title("Pakiet Gaussowski - Profil Natezenia 3D")
        ax_3d.set_xlabel('x [um]')
        ax_3d.set_ylabel('z [um]')
        fig_3d.canvas.draw_idle()

    slider_t.on_changed(update)
    slider_sigma.on_changed(update)
    slider_tau.on_changed(update)

    visualizer.show()


if __name__ == "__main__":
    run()
