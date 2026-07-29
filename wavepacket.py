"""
wavepacket.py
=============
Definicja klasy PlaneWavePacket – vektorowego, gaussowskiego pakietu fali płaskiej.

Fizyczna interpretacja:
  Pakiet modeluje krótki impuls elektromagnetyczny (np. laser femtosekundowy)
  rozchodzący się w kierunku zdefiniowanym przez wektor falowy k.
  Pole elektryczne ma postać:

      E(r, t) = A · G(r, t) · exp(i(k·r − ωt + φ)) · ê

  gdzie:
    A   – amplituda skalarna
    G   – obwiednia Gaussowska (przestrzenno-czasowa)
    ê   – jednostkowy wektor polaryzacji (może być zespolony: polaryzcja kołowa/eliptyczna)
    φ   – stała faza

  Pole magnetyczne wyznaczane jest z warunku Maxwella:
      B = (k̂ × E) / c
"""
import numpy as np
from .constants import C


class PlaneWavePacket:
    def __init__(self, k_vec, polarization_vec,
                 amplitude=1.0, phase=0.0, tau=1e-15, sigma=1e-6,
                 r0=np.array([0, 0, 0])):
        """
        Inicjalizuje wektorowy pakiet fali płaskiej.

        Parametry
        ---------
        k_vec           : array (3,)   – wektor falowy [1/m]; wyznacza kierunek propagacji i ω = c|k|
        polarization_vec: array (3,) complex – zespolony wektor polaryzacji (normalizacja nie jest wymagana)
        amplitude       : float        – amplituda pola E₀ [V/m]
        phase           : float        – stała faza φ [rad]
        tau             : float        – szerokość czasowa obwiedni Gaussa [s] (czas trwania impulsu)
        sigma           : float        – poprzeczna szerokość wiązki [m] (promień w 1/e)
        r0              : array (3,)   – środkowe położenie pakietu w t=0 [m]
        """
        self.k = np.array(k_vec, dtype=float)
        self.k_norm = np.linalg.norm(self.k)
        if self.k_norm == 0:
            raise ValueError("Wektor falowy k nie moze byc zerowy.")

        # Częstość kołowa z relacji dyspersji próżni: ω = c|k|
        self.omega = self.k_norm * C

        self.pol       = np.array(polarization_vec, dtype=complex)
        self.amplitude = amplitude
        self.phase     = phase
        self.tau       = tau      # szerokość czasowa [s]
        self.sigma     = sigma    # szerokość poprzeczna [m]
        self.r0        = np.array(r0, dtype=float)

    def envelope(self, r, t):
        """
        Oblicza trójwymiarową obwiednię Gaussowską propagującą się w kierunku k̂.

        Obwiednia jest iloczynem:
          • składowej podłużnej (wzdłuż k̂):  exp(-(z' - c·t)² / (2·σ_L²))
            gdzie σ_L = c·τ  (długość przestrzenna impulsu)
          • składowej poprzecznej (⊥ do k̂):  exp(-r_⊥² / (2·σ²))

        Parametry
        ---------
        r : array (3,) lub (3, Nx, Nz) – punkty przestrzenne
        t : float – chwila czasu [s]

        Zwraca
        ------
        env : float lub array – wartość obwiedni ∈ [0, 1]
        """
        k_hat = self.k / self.k_norm

        if r.ndim == 1:
            # Obliczenia dla pojedynczego punktu w przestrzeni
            dr       = r - self.r0
            z_prime  = np.dot(k_hat, dr)         # rzut na kierunek propagacji
            dr_long  = z_prime * k_hat
            r_perp_sq = np.linalg.norm(dr - dr_long) ** 2
        else:
            # Obliczenia dla siatki wielowymiarowej (np. kształt (3, Nx, Nz))
            shape_ext   = (3,) + (1,) * (r.ndim - 1)
            r0_reshaped = self.r0.reshape(shape_ext)
            k_hat_r     = k_hat.reshape(shape_ext)

            dr       = r - r0_reshaped
            # Rzut na kierunek k̂: z' = k̂·Δr (iloraz wewnętrzny po osi 0)
            z_prime  = np.tensordot(k_hat, dr, axes=([0], [0]))
            dr_long  = k_hat_r * z_prime
            # Kwadrat składowej poprzecznej: |Δr - (Δr·k̂)k̂|²
            r_perp_sq = np.sum((dr - dr_long) ** 2, axis=0)

        # Podłużna szerokość przestrzenna impulsu (σ_L = c·τ)
        sigma_long = self.tau * C
        # Obwiednia podłużna: centrum pakietu porusza się z prędkością c wzdłuż k̂
        env_long  = np.exp(-((z_prime - C * t) ** 2) / (2 * sigma_long ** 2))
        # Obwiednia poprzeczna: statyczny profil Gaussa wiązki
        env_trans = np.exp(-r_perp_sq / (2 * self.sigma ** 2))

        return env_long * env_trans

    def field(self, r, t):
        """
        Zwraca pola elektryczne E i magnetyczne B w punkcie(ach) r w czasie t.

        E(r,t) = A · G(r,t) · exp(i(k·r − ωt + φ)) · ê_pol
        B(r,t) = (k̂ × E) / c

        Zarówno E jak i B są zespolone – część fizyczna to Re(E) i Re(B).

        Parametry
        ---------
        r : array (3,) lub (3, Nx, Nz) – punkty przestrzenne [m]
        t : float – chwila czasu [s]

        Zwraca
        ------
        E_field : array complex (3,) lub (3, Nx, Nz) – pole elektryczne [V/m]
        B_field : array complex (3,) lub (3, Nx, Nz) – pole magnetyczne [T]
        """
        k_hat = self.k / self.k_norm

        if r.ndim == 1:
            # Przypadek jednopunktowy
            kr           = np.dot(self.k, r)
            total_phase  = kr - self.omega * t + self.phase
            oscillation  = np.exp(1j * total_phase)
            env          = self.envelope(r, t)
            E_field      = self.amplitude * env * oscillation * self.pol
            B_field      = np.cross(k_hat, E_field) / C
        else:
            # Przypadek siatki: kr ma kształt (Nx, Nz), env też
            kr          = np.tensordot(self.k, r, axes=([0], [0]))
            total_phase = kr - self.omega * t + self.phase
            oscillation = np.exp(1j * total_phase)
            env         = self.envelope(r, t)

            # Rozszerzenie wymiarów wektorów 3D do kształtu (3, 1, 1, ...)
            shape_ext    = (3,) + (1,) * (r.ndim - 1)
            pol_r        = self.pol.reshape(shape_ext)
            k_hat_r      = k_hat.reshape(shape_ext)

            E_field = self.amplitude * env * oscillation * pol_r
            B_field = np.cross(k_hat_r, E_field, axis=0) / C

        return E_field, B_field
