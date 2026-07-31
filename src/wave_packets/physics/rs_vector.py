import numpy as np
from ..constants import EPS0, MU0, C, OMEGA0


class RiemannSilberstein:

    @staticmethod
    def vector(E, B):
        return np.sqrt(EPS0 / 2.0) * E + 1j * np.sqrt(1.0 / (2.0 * MU0)) * B

    @staticmethod
    def energy_density(F):
        return np.sum(np.abs(F) ** 2, axis=0)

    @staticmethod
    def momentum_density(F):
        F_conj = np.conj(F)
        cross_prod = np.cross(F, F_conj, axis=0)
        return np.real(-1j / C * cross_prod)

    @staticmethod
    def spin_density(F, omega=OMEGA0):
        F_conj = np.conj(F)
        axis = 0 if F.ndim > 1 else -1
        cross_prod = np.cross(F_conj, F, axis=axis)
        return np.real(1j / omega * cross_prod)

    @staticmethod
    def helicity(F, r, k_avg):
        k_hat = k_avg / np.linalg.norm(k_avg)
        spin = RiemannSilberstein.spin_density(F)
        axis = 0 if F.ndim > 1 else -1
        if spin.ndim > 1:
            k_hat_r = k_hat[:, np.newaxis, np.newaxis, np.newaxis]
            return np.sum(spin * k_hat_r, axis=0)
        else:
            return np.dot(spin, k_hat)
