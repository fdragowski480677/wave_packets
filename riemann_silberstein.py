import numpy as np
from .constants import EPS0, MU0, C, OMEGA0

class RiemannSilberstein:
    @staticmethod
    def vector(E, B):
        """
        Oblicza zespolony wektor Riemanna-Silbersteina F.
        F = sqrt(EPS0 / 2) * E + i * sqrt(1 / (2 * MU0)) * B
        """
        return np.sqrt(EPS0 / 2.0) * E + 1j * np.sqrt(1.0 / (2.0 * MU0)) * B

    @staticmethod
    def energy_density(F):
        """
        Gęstość energii u = F * F^*
        Zwraca wartość rzeczywistą.
        """
        return np.sum(np.abs(F)**2, axis=0)

    @staticmethod
    def momentum_density(F):
        """
        Gęstość pędu pola elektromagnetycznego.
        p = - (i / c) * (F x F^*)
        """
        F_conj = np.conj(F)
        c = 1.0 / np.sqrt(EPS0 * MU0)
        cross_prod = np.cross(F, F_conj, axis=0)
        return np.real(-1j / C * cross_prod)

    @staticmethod
    def spin_density(F, omega=OMEGA0):
        """
        Gęstość spinu optycznego (proporcjonalna do Im(E* x E) + Im(B* x B)).
        W formalizmie RS wyraża się ściśle przez wektor F.
        Wymaga podania charakterystycznej częstości (omega).
        """
        F_conj = np.conj(F)
        axis = 0 if F.ndim > 1 else -1
        cross_prod = np.cross(F_conj, F, axis=axis)
        return np.real(1j / omega * cross_prod)

    @staticmethod
    def helicity(F, r, k_avg):
        """
        Gęstość heliczności (rzut spinu na kierunek propagacji).
        Wymaga przybliżenia średniego wektora falowego k_avg dla pakietu.
        """
        k_hat = k_avg / np.linalg.norm(k_avg)
        spin = RiemannSilberstein.spin_density(F)
        # Rzutowanie wektora spinu na kierunek k
        axis = 0 if F.ndim > 1 else -1
        if spin.ndim > 1:
            k_hat_reshaped = k_hat[:, np.newaxis, np.newaxis, np.newaxis]
            return np.sum(spin * k_hat_reshaped, axis=0)
        else:
            return np.dot(spin, k_hat)
