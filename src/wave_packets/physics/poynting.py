import numpy as np
from ..constants import EPS0, MU0


class Poynting:

    @staticmethod
    def energy_density(E, B, time_averaged=True):
        if time_averaged:
            E2 = np.real(np.sum(E * np.conj(E), axis=0))
            B2 = np.real(np.sum(B * np.conj(B), axis=0))
            return 0.25 * (EPS0 * E2 + 1.0 / MU0 * B2)
        else:
            E_real = np.real(E)
            B_real = np.real(B)
            E2 = np.sum(E_real**2, axis=0)
            B2 = np.sum(B_real**2, axis=0)
            return 0.5 * (EPS0 * E2 + 1.0 / MU0 * B2)

    @staticmethod
    def vector(E, B, time_averaged=True):
        axis = 0 if E.ndim > 1 else -1
        if time_averaged:
            S_complex = np.cross(E, np.conj(B), axis=axis)
            return 0.5 * np.real(S_complex) / MU0
        else:
            return np.cross(np.real(E), np.real(B), axis=axis) / MU0

    @staticmethod
    def intensity(E, B):
        S_avg = Poynting.vector(E, B, time_averaged=True)
        axis = 0 if S_avg.ndim > 1 else -1
        return np.linalg.norm(S_avg, axis=axis)

    @staticmethod
    def power(intensity_grid, dx, dy):
        return np.sum(intensity_grid) * dx * dy
