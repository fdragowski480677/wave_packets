import numpy as np


class Polarization:

    @staticmethod
    def rotate_about_axis(vec, axis, angle):
        vec_arr = np.asarray(vec, dtype=float)
        axis_arr = np.asarray(axis, dtype=float)
        axis_norm = np.linalg.norm(axis_arr)
        if axis_norm == 0:
            raise ValueError("Oś obrotu nie może być zerowa.")
        axis_hat = axis_arr / axis_norm
        vec_dot_axis = np.sum(vec_arr * axis_hat, axis=0)
        cross_term = np.cross(axis_hat, vec_arr, axis=0)
        cos_a = np.cos(angle)
        sin_a = np.sin(angle)
        if vec_arr.ndim > 1:
            axis_shape = (3,) + (1,) * (vec_arr.ndim - 1)
            parallel_term = axis_hat.reshape(axis_shape) * vec_dot_axis
        else:
            parallel_term = axis_hat * vec_dot_axis
        return vec_arr * cos_a + cross_term * sin_a + parallel_term * (1.0 - cos_a)

    @staticmethod
    def build_basis(k_vec):
        k_norm = np.linalg.norm(k_vec)
        if k_norm == 0:
            raise ValueError("Wektor falowy k nie moze byc zerowy.")
        k_hat = k_vec / k_norm
        ref_vec = np.array([0, 1, 0]) if np.abs(k_hat[2]) > 0.9 else np.array([0, 0, 1])
        e1 = np.cross(k_hat, ref_vec)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(k_hat, e1)
        e2 /= np.linalg.norm(e2)
        return (e1, e2, k_hat)

    @classmethod
    def linear(cls, k_vec, alpha=0.0):
        e1, e2, _ = cls.build_basis(k_vec)
        return np.cos(alpha) * e1 + np.sin(alpha) * e2

    @classmethod
    def RCP(cls, k_vec):
        e1, e2, _ = cls.build_basis(k_vec)
        return (e1 + 1j * e2) / np.sqrt(2.0)

    @classmethod
    def LCP(cls, k_vec):
        e1, e2, _ = cls.build_basis(k_vec)
        return (e1 - 1j * e2) / np.sqrt(2.0)

    @classmethod
    def elliptic(cls, k_vec, alpha=0.0, beta=0.0):
        e1, e2, _ = cls.build_basis(k_vec)
        pol_local = np.cos(beta) * np.array(
            [np.cos(alpha), np.sin(alpha)]
        ) + 1j * np.sin(beta) * np.array([-np.sin(alpha), np.cos(alpha)])
        return pol_local[0] * e1 + pol_local[1] * e2

    @staticmethod
    def stokes_parameters(Ex, Ey):
        S0 = np.abs(Ex) ** 2 + np.abs(Ey) ** 2
        S1 = np.abs(Ex) ** 2 - np.abs(Ey) ** 2
        S2 = 2 * np.real(Ex * np.conj(Ey))
        S3 = 2 * np.imag(Ex * np.conj(Ey))
        return (S0, S1, S2, S3)
