import numpy as np


class Polarization:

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

    # Macierze Pauliego w C^2
    SIGMA_0 = np.eye(2, dtype=complex)
    SIGMA_1 = np.array([[0, 1], [1, 0]], dtype=complex)       # sigma_x
    SIGMA_2 = np.array([[0, -1j], [1j, 0]], dtype=complex)    # sigma_y
    SIGMA_3 = np.array([[1, 0], [0, -1]], dtype=complex)      # sigma_z

    @classmethod
    def pauli_representation(cls, Ex: complex, Ey: complex) -> tuple[np.ndarray, np.ndarray]:
        """
        Zwraca macierz gęstości rho w C^2 oraz wektor Stokesa S = (S1, S2, S3)
        uzyskany z reprezentacji Pauliego: S_i = Tr(rho * sigma_i).
        """
        J = np.array([Ex, Ey], dtype=complex).reshape(2, 1)
        rho = J @ J.conj().T  # Macierz gęstości stanu polaryzacji
        
        s0 = np.real(np.trace(rho @ cls.SIGMA_0))
        s1 = np.real(np.trace(rho @ cls.SIGMA_3))  # H/V (zgodnie z konwencją Pauli-z)
        s2 = np.real(np.real(np.trace(rho @ cls.SIGMA_1))) # +45/-45 (Pauli-x)
        s3 = np.real(np.trace(rho @ cls.SIGMA_2))  # RCP/LCP (Pauli-y)
        return rho, np.array([s0, s1, s2, s3])

    @staticmethod
    def rotate_vector_rodrigues(v: np.ndarray, axis: np.ndarray, angle_rad: float) -> np.ndarray:
        """
        Obraca wektor lub tablicę wektorów v wokół zadanej osi 'axis' o kąt 'angle_rad'
        wykorzystując wzór Rodrigues'a.
        """
        axis_norm = np.linalg.norm(axis)
        if axis_norm < 1e-12:
            return v
        u = axis / axis_norm
        
        v_arr = np.asarray(v)
        cos_a = np.cos(angle_rad)
        sin_a = np.sin(angle_rad)
        
        # Obsługa wektorów 1D oraz tablic wektorów (3, N, M) lub (3, N)
        if v_arr.ndim == 1:
            dot_product = np.dot(u, v_arr)
            cross_product = np.cross(u, v_arr)
            return v_arr * cos_a + cross_product * sin_a + u * dot_product * (1 - cos_a)
        else:
            # Dla tablic wielowymiarowych z osią wektorów na wymiarze 0
            u_reshaped = u.reshape((3,) + (1,) * (v_arr.ndim - 1))
            dot_product = np.sum(u_reshaped * v_arr, axis=0, keepdims=True)
            cross_product = np.cross(u, v_arr, axisa=0, axisb=0, axisc=0)
            return v_arr * cos_a + cross_product * sin_a + u_reshaped * dot_product * (1 - cos_a)
