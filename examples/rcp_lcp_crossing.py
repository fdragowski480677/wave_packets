"""
rcp_lcp_crossing.py  –  Analiza 8
====================================
Niekolinearne przecięcie wiązki RCP i LCP z możliwością regulacji
stosunku częstotliwości (ω₂/ω₁) – obserwacja tekstury polaryzacji
i czoł falowych.

Fizyka:
  Dwie wiązki o ortogonalnej polaryzacji kołowej schodzą się pod kątem ±θ.
  Przy ortogonalnych polaryzacjach (RCP i LCP) nie ma klasycznych prążków
  jasno-ciemnych w natężeniu – intensywność jest quasi-jednorodna.
  Widoczne jest za to bogactwo w rozkładzie polaryzacji: układ elips zmienia się
  przestrzennie w sposób charakterystyczny dla "tekstury C-point" i "L-line".

  Dodatkowy parametr: stosunek ω₂/ω₁ (inaczej: skalowanie |k₂|) pozwala
  obserwować efekty quasi-periodyczne i brak degeneracji interferencji.

Okna:
  1. Natężenie I(x,z)
  2. Mapa elips polaryzacji
  3. Mapa fazy Ex (czoło fali składowej x)
  4. Mapa fazy Ey (czoło fali składowej y)
  + osobne małe okienko z suwakiem stosunku ω₂/ω₁

Suwaki:
  • t [fs]         – czas
  • θ [deg]        – kąt między wiązkami
  • σ [μm]         – szerokość wiązki
  • τ [fs]         – czas trwania impulsu
  • A1             – amplituda wiązki RCP
  • A2             – amplituda wiązki LCP
  • ω₂/ω₁          – stosunek częstotliwości (zmiana |k₂|)
"""
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from wave_packets.constants import K0, C
from wave_packets.polarization import Polarization
from wave_packets.wavepacket import PlaneWavePacket
from wave_packets.interference import Interference
from wave_packets.analysis import SpaceTimeGrid
from wave_packets.poynting import Poynting
from wave_packets.visualization import WaveVisualizer

import matplotlib.pyplot as plt
from matplotlib.widgets import Slider


def run():
    print("--- Analiza 7: Przeciecie wiazek RCP i LCP (Tekstury polaryzacji) ---")

    # Siatka 4×4 μm, 80×80 punktow
    r, X, Z = SpaceTimeGrid.create_2d_xz_grid(x_max=4e-6, z_max=4e-6, size=80)

    # Wartosci poczatkowe
    t_init           = 0.0    # czas [fs]
    theta_init       = 20.0   # kat miedzy wiazkami [deg]
    sigma_init       = 10.0   # szerokosc [um]
    tau_init         = 10.0   # czas trwania [fs]
    amp1_init        = 1.0    # amplituda wiazki RCP
    amp2_init        = 1.0    # amplituda wiazki LCP
    omega_ratio_init = 1.0    # stosunek omega2/omega1 = 1.0 → identyczne czestotliwosci

    def calc_fields(t_fs, theta_deg, sigma_um, tau_fs, amp1, amp2, omega_ratio):
        """
        Oblicza pola superpozycji RCP+LCP pod katem theta,
        z opcjonalnie roznym |k| dla wiazki 2 (skalowanie przez omega_ratio).

        Wiazka 2 ma k2_scaled = k2 * omega_ratio, co modeluje rózne czestosci
        zgodnie z relacja dyspersji proznie: omega = c|k|.

        Zwraca: intensity, Ex, Ey
        """
        t_s   = t_fs   * 1e-15
        theta = np.deg2rad(theta_deg)

        # Wektory falowe bazowe
        k1 = np.array([K0 * np.sin(theta), 0, K0 * np.cos(theta)])
        k2 = np.array([-K0 * np.sin(theta), 0, K0 * np.cos(theta)])

        # Skalowanie k2 zmienia omega2 = c|k2_scaled| = omega_ratio * omega1
        k2_scaled = k2 * omega_ratio

        # Wektory polaryzacji kołowej dla odpowiednich k
        pol1 = Polarization.RCP(k1)
        pol2 = Polarization.LCP(k2_scaled)

        sigma_m = sigma_um * 1e-6
        tau_s   = tau_fs   * 1e-15

        packet1 = PlaneWavePacket(k1,        pol1, amplitude=amp1, sigma=sigma_m, tau=tau_s)
        packet2 = PlaneWavePacket(k2_scaled, pol2, amplitude=amp2, sigma=sigma_m, tau=tau_s)

        # Superpozycja
        interference = Interference([packet1, packet2])
        E, B, _ = interference.field(r, t=t_s)

        Ex, Ey    = E[0, :, :], E[1, :, :]
        intensity = Poynting.intensity(E, B)
        return intensity, Ex, Ey

    # Obliczenia poczatkowe
    intensity, Ex, Ey = calc_fields(
        t_init, theta_init, sigma_init, tau_init,
        amp1_init, amp2_init, omega_ratio_init)

    visualizer = WaveVisualizer(X, Z)

    # ── Wykres 1: Natezenie ──────────────────────────────────────────────────
    fig_int, ax_int = visualizer.plot_intensity(
        intensity,
        title="Natezenie RCP + LCP (Brak klasycznych prazków – polaryzacje ortogonalne)",
        show=False)

    # ── Wykres 2: Mapa elips polaryzacji ─────────────────────────────────────
    fig_pol, ax_pol = visualizer.plot_polarization_map(
        Ex, Ey, step=6, title="Przestrzenna tekstura polaryzacji (RCP + LCP)", show=False)

    # ── Wykres 3 & 4: Mapy fazy (czoło fali) ────────────────────────────────
    fig_phase_x, ax_phase_x = visualizer.plot_phase(
        Ex, title="Rozklad czola fali skladowej Ex (RCP + LCP)", show=False)
    fig_phase_y, ax_phase_y = visualizer.plot_phase(
        Ey, title="Rozklad czola fali skladowej Ey (RCP + LCP)", show=False)

    # Obiekty QuadMesh do aktualizacji
    cp_int     = ax_int.collections[0]
    cp_phase_x = ax_phase_x.collections[0]
    cp_phase_y = ax_phase_y.collections[0]

    # Parametry do rysowania elips (stale)
    t_vals = np.linspace(0, 2 * np.pi, 50)
    dx_um  = visualizer.X_um[1, 0] - visualizer.X_um[0, 0] if visualizer.X_um.shape[0] > 1 else 0.1

    # ── Suwaki główne (6) w oknie natezenia ──────────────────────────────────
    fig_int.subplots_adjust(bottom=0.55)
    def make_ax(row):
        return fig_int.add_axes([0.15, row, 0.7, 0.025])

    sl_t     = Slider(make_ax(0.41), 'Czas $t$ [fs]',           -50.0, 50.0,  valinit=t_init)
    sl_theta = Slider(make_ax(0.34), 'Kat $\\theta$ [deg]',       0.0,  89.0,  valinit=theta_init)
    sl_sigma = Slider(make_ax(0.27), 'Szer. $\\sigma$ [um]',      0.1,  20.0,  valinit=sigma_init)
    sl_tau   = Slider(make_ax(0.20), 'Dlug. pulsu $\\tau$ [fs]',  1.0,  50.0,  valinit=tau_init)
    sl_amp1  = Slider(make_ax(0.13), 'Amplituda A1',              0.0,   3.0,  valinit=amp1_init)
    sl_amp2  = Slider(make_ax(0.06), 'Amplituda A2',              0.0,   3.0,  valinit=amp2_init)

    # ── Suwak omega w osobnym malym oknie ─────────────────────────────────────
    # (osobne okno, bo brakuje miejsca w glownym)
    fig_omega, ax_omega_panel = plt.subplots(figsize=(6, 1.2))
    ax_omega_panel.set_visible(False)
    fig_omega.subplots_adjust(bottom=0.5)
    sl_omega = Slider(fig_omega.add_axes([0.15, 0.15, 0.7, 0.4]),
                      'Stosunek $\\omega_2 / \\omega_1$', 0.5, 2.0, valinit=omega_ratio_init)
    fig_omega.suptitle("Parametr czestotliwosci wiazki 2", fontsize=9)

    step = 6  # co ile wezlow rysujemy elipse

    def update(val):
        """Przelicza pola i aktualizuje wszystkie cztery wykresy."""
        new_int, new_ex, new_ey = calc_fields(
            sl_t.val, sl_theta.val, sl_sigma.val, sl_tau.val,
            sl_amp1.val, sl_amp2.val, sl_omega.val)

        # Aktualizacja mapy natezenia
        cp_int.set_array(new_int.ravel())
        cp_int.autoscale()

        # Aktualizacja map fazy (kąt zespolonej amplitudy)
        cp_phase_x.set_array(np.angle(np.squeeze(new_ex)).ravel())
        cp_phase_y.set_array(np.angle(np.squeeze(new_ey)).ravel())

        # Przeliczenie elips polaryzacji
        lines = []
        for i in range(0, visualizer.X_um.shape[0], step):
            for j in range(0, visualizer.X_um.shape[1], step):
                ex, ey  = new_ex[i, j], new_ey[i, j]
                Ex_t    = np.real(ex * np.exp(-1j * t_vals))
                Ey_t    = np.real(ey * np.exp(-1j * t_vals))
                max_amp = max(np.abs(ex), np.abs(ey)) + 1e-15
                scale   = 0.4 * dx_um * step / max_amp
                x_pos   = visualizer.X_um[i, j] + Ex_t * scale
                y_pos   = visualizer.Z_um[i, j] + Ey_t * scale
                lines.append(np.column_stack([x_pos, y_pos]))

        ax_pol.collections[0].set_segments(lines)

        fig_int.canvas.draw_idle()
        fig_pol.canvas.draw_idle()
        fig_phase_x.canvas.draw_idle()
        fig_phase_y.canvas.draw_idle()

    # Rejestracja callbackow dla wszystkich suwaków
    for sl in (sl_t, sl_theta, sl_sigma, sl_tau, sl_amp1, sl_amp2, sl_omega):
        sl.on_changed(update)

    visualizer.show()


if __name__ == "__main__":
    run()
