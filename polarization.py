import numpy as np

class Polarization:
    @staticmethod
    def build_basis(k_vec):
        # Konstruuje ortogonalną bazę lokalną (e1, e2, k_hat) dla wektora k.
        k_norm = np.linalg.norm(k_vec)
        if k_norm == 0:
            raise ValueError("Wektor falowy k nie może być zerowy.")
        
        k_hat = k_vec / k_norm
        
        # Wybór wektora pomocniczego niekolinearnego z k_hat
        ref_vec = np.array([0, 1, 0]) if np.abs(k_hat[2]) > 0.9 else np.array([0, 0, 1])
        
        e1 = np.cross(k_hat, ref_vec)
        e1 /= np.linalg.norm(e1)
        
        e2 = np.cross(k_hat, e1)
        e2 /= np.linalg.norm(e2)
        
        return e1, e2, k_hat

    @classmethod
    def linear(cls, k_vec, alpha=0.0):
        # Polaryzacja liniowa obrócona o kąt alpha względem osi e1.
        e1, e2, _ = cls.build_basis(k_vec)
        return np.cos(alpha) * e1 + np.sin(alpha) * e2

    @classmethod
    def RCP(cls, k_vec):
        # Polaryzacja kołowa prawoskrętna (Right Circular Polarization).
        e1, e2, _ = cls.build_basis(k_vec)
        return (e1 + 1j * e2) / np.sqrt(2.0)

    @classmethod
    def LCP(cls, k_vec):
        # Polaryzacja kołowa lewoskrętna (Left Circular Polarization).
        e1, e2, _ = cls.build_basis(k_vec)
        return (e1 - 1j * e2) / np.sqrt(2.0)

    @classmethod
    def elliptic(cls, k_vec, alpha=0.0, beta=0.0):
        """
        Polaryzacja eliptyczna.
        alpha: orientacja elipsy (kąt)
        beta: kąt eliptyczności
        """
        e1, e2, _ = cls.build_basis(k_vec)
        # Baza Jonesa dla polaryzacji eliptycznej
        pol_local = np.cos(beta) * np.array([np.cos(alpha), np.sin(alpha)]) + 1j * np.sin(beta) * np.array([-np.sin(alpha), np.cos(alpha)])
        return pol_local[0] * e1 + pol_local[1] * e2

    @staticmethod
    def stokes_parameters(Ex, Ey):
        # Oblicza parametry Stokesa S0, S1, S2, S3 na podstawie składowych Ex, Ey.
        S0 = np.abs(Ex)**2 + np.abs(Ey)**2
        S1 = np.abs(Ex)**2 - np.abs(Ey)**2
        S2 = 2 * np.real(Ex * np.conj(Ey))
        S3 = 2 * np.imag(Ex * np.conj(Ey))
        return S0, S1, S2, S3
