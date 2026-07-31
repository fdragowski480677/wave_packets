import numpy as np
from .constants import C


class PlaneWavePacket:

    def __init__(
        self,
        k_vec,
        polarization_vec,
        amplitude=1.0,
        phase=0.0,
        tau=1e-15,
        sigma=1e-06,
        r0=np.array([0, 0, 0]),
    ):
        self.k = np.array(k_vec, dtype=float)
        self.k_norm = np.linalg.norm(self.k)
        if self.k_norm == 0:
            raise ValueError("Wektor falowy k nie moze byc zerowy.")
        self.omega = self.k_norm * C
        self.pol = np.array(polarization_vec, dtype=complex)
        self.amplitude = amplitude
        self.phase = phase
        self.tau = tau
        self.sigma = sigma
        self.r0 = np.array(r0, dtype=float)

    def envelope(self, r, t):
        k_hat = self.k / self.k_norm
        if r.ndim == 1:
            dr = r - self.r0
            z_prime = np.dot(k_hat, dr)
            dr_long = z_prime * k_hat
            r_perp_sq = np.linalg.norm(dr - dr_long) ** 2
        else:
            shape_ext = (3,) + (1,) * (r.ndim - 1)
            r0_reshaped = self.r0.reshape(shape_ext)
            k_hat_r = k_hat.reshape(shape_ext)
            dr = r - r0_reshaped
            z_prime = np.tensordot(k_hat, dr, axes=([0], [0]))
            dr_long = k_hat_r * z_prime
            r_perp_sq = np.sum((dr - dr_long) ** 2, axis=0)
        sigma_long = self.tau * C
        env_long = np.exp(-((z_prime - C * t) ** 2) / (2 * sigma_long**2))
        env_trans = np.exp(-r_perp_sq / (2 * self.sigma**2))
        return env_long * env_trans

    def field(self, r, t):
        k_hat = self.k / self.k_norm
        if r.ndim == 1:
            kr = np.dot(self.k, r)
            total_phase = kr - self.omega * t + self.phase
            oscillation = np.exp(1j * total_phase)
            env = self.envelope(r, t)
            E_field = self.amplitude * env * oscillation * self.pol
            B_field = np.cross(k_hat, E_field) / C
        else:
            kr = np.tensordot(self.k, r, axes=([0], [0]))
            total_phase = kr - self.omega * t + self.phase
            oscillation = np.exp(1j * total_phase)
            env = self.envelope(r, t)
            shape_ext = (3,) + (1,) * (r.ndim - 1)
            pol_r = self.pol.reshape(shape_ext)
            k_hat_r = k_hat.reshape(shape_ext)
            E_field = self.amplitude * env * oscillation * pol_r
            B_field = np.cross(k_hat_r, E_field, axis=0) / C
        return (E_field, B_field)


class SpaceTimeGrid:
    @staticmethod
    def create_2d_xz_grid(x_max=2e-05, z_max=2e-05, size=200):
        x = np.linspace(-x_max, x_max, size)
        z = np.linspace(-z_max, z_max, size)
        X, Z = np.meshgrid(x, z, indexing="ij")
        r = np.stack((X, np.zeros_like(X), Z), axis=0)
        return r, X, Z
