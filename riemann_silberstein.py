"""
riemann_silberstein.py
======================
Klasa RiemannSilberstein – formalizm wektora Riemanna-Silbersteina (RS).

Teoria:
  Wektor RS łączy pola E i B w jeden zespolony obiekt:

      F = √(ε₀/2)·E + i·√(1/(2μ₀))·B

  Własności:
    • Gęstość energii:  u = F·F* = |F|²        [J/m³]
    • Gęstość pędu:     p = −i/c · (F × F*)    [kg/(m²·s)]
    • Gęstość spinu:    L ∝ Im(F* × F) / ω      [J·s/m³]

  Formalizm RS jest szczególnie użyteczny przy analizie topologicznych
  właściwości pola EM oraz momentu pędu promieniowania (OAM i SAM).

  Referencja: Bialynicki-Birula, I. (1996). Photon wave function.
              Progress in Optics, 36, 245-294.
"""
import numpy as np
from .constants import EPS0, MU0, C, OMEGA0


class RiemannSilberstein:

    @staticmethod
    def vector(E, B):
        """
        Oblicza zespolony wektor Riemanna-Silbersteina F.

            F = √(ε₀/2)·E + i·√(1/(2μ₀))·B

        Jednostki: √(J/m³) = V·√(ε₀) / √2

        Parametry
        ---------
        E : array complex (3, ...) – pole elektryczne [V/m]
        B : array complex (3, ...) – pole magnetyczne [T]

        Zwraca
        ------
        F : array complex (3, ...) – wektor RS [sqrt(J/m³)]
        """
        return np.sqrt(EPS0 / 2.0) * E + 1j * np.sqrt(1.0 / (2.0 * MU0)) * B

    @staticmethod
    def energy_density(F):
        """
        Oblicza gęstość energii elektromagnetycznej z wektora RS.

            u = |F|² = Σ_i |F_i|²     [J/m³]

        Jest to suma kwadratów modułów wszystkich składowych F,
        równoważna wyrażeniu klasycznemu u = ½(ε₀|E|² + |B|²/μ₀).

        Parametry
        ---------
        F : array complex (3, ...) – wektor RS

        Zwraca
        ------
        u : array float (...) – gęstość energii [J/m³]
        """
        return np.sum(np.abs(F) ** 2, axis=0)

    @staticmethod
    def momentum_density(F):
        """
        Oblicza gęstość pędu pola elektromagnetycznego.

            p = −(i/c) · (F × F*)     [kg/(m²·s)]

        Odpowiada klasycznemu wyrażeniu p = ε₀·(E × B) = S/c².

        Parametry
        ---------
        F : array complex (3, ...) – wektor RS

        Zwraca
        ------
        p : array float (3, ...) – gęstość pędu [kg/(m²·s)]
        """
        F_conj    = np.conj(F)
        cross_prod = np.cross(F, F_conj, axis=0)
        return np.real(-1j / C * cross_prod)

    @staticmethod
    def spin_density(F, omega=OMEGA0):
        """
        Oblicza gęstość spinu optycznego (Spin Angular Momentum – SAM).

            L = Im(F* × F) / ω     [J·s/m³]

        SAM opisuje wewnętrzny moment pędu promieniowania związany
        ze stanem polaryzacji: LCP daje L_z > 0, RCP daje L_z < 0.

        Parametry
        ---------
        F     : array complex (3, ...) – wektor RS
        omega : float – częstość kołowa fali [rad/s]
                        (domyślnie OMEGA0, można podać omega dla konkretnej fali)

        Zwraca
        ------
        L : array float (3, ...) – gęstość spinu [J·s/m³]
        """
        F_conj    = np.conj(F)
        axis      = 0 if F.ndim > 1 else -1
        cross_prod = np.cross(F_conj, F, axis=axis)
        return np.real(1j / omega * cross_prod)

    @staticmethod
    def helicity(F, r, k_avg):
        """
        Oblicza gęstość heliczności – rzut gęstości spinu na kierunek propagacji.

        Heliczność to iloczyn skalarny momentu pędu i wektora falowego:
            h = L·k̂ / |k|

        Dla fali kołowej prawoskrętnej (RCP) heliczność jest dodatnia,
        dla LCP – ujemna, dla liniowej – zerowa.

        Parametry
        ---------
        F     : array complex (3, ...) – wektor RS
        r     : array (3, ...) – punkty przestrzenne (nieużywane, dla zgodności API)
        k_avg : array (3,) – uśredniony wektor falowy pakietu [1/m]

        Zwraca
        ------
        h : array float (...) – gęstość heliczności [J·s/m³]
        """
        k_hat = k_avg / np.linalg.norm(k_avg)
        spin  = RiemannSilberstein.spin_density(F)
        axis  = 0 if F.ndim > 1 else -1

        if spin.ndim > 1:
            # Rzutowanie każdego wektora spinu na k̂: h = Σ_i spin_i · k̂_i
            k_hat_r = k_hat[:, np.newaxis, np.newaxis, np.newaxis]
            return np.sum(spin * k_hat_r, axis=0)
        else:
            return np.dot(spin, k_hat)
