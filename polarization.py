"""
polarization.py
===============
Klasa Polarization – generowanie wektorów polaryzacji i obliczanie parametrów Stokesa.

Teoria:
  Każda fala elektromagnetyczna jest poprzeczna, tzn. wektor E leży w płaszczyźnie
  prostopadłej do kierunku propagacji k̂. Klasa buduje lokalną bazę ortogonalną
  (e1, e2, k̂) dla dowolnego k, a następnie konstruuje wektory polaryzacji:

    • Liniowa:   E ~ cos(α)·e1 + sin(α)·e2        (rzeczywisty, obrócony o kąt α)
    • RCP:       E ~ (e1 + i·e2) / √2              (obrót zgodnie ze wskazówkami zegara przy patrzeniu pod prąd)
    • LCP:       E ~ (e1 − i·e2) / √2              (obrót przeciwnie)
    • Eliptyczna: ogólna kombinacja z kątem orientacji i eliptyczności

Parametry Stokesa (S0, S1, S2, S3):
  Opisują statystyczny stan polaryzacji; obliczane lokalnie (punkt po punkcie)
  dla zespolonych składowych Ex, Ey pola elektrycznego.
"""
import numpy as np


class Polarization:

    @staticmethod
    def build_basis(k_vec):
        """
        Konstruuje prawoskrętną, ortogonalną bazę lokalną (e1, e2, k̂) dla wektora k.

        Algorytm:
          1. Normalizuje k → k̂
          2. Wybiera wektor pomocniczy ref (niekolinearny z k̂):
             ref = ẑ  jeśli k̂ jest bliski osi y,  ref = ŷ  w pozostałych przypadkach
          3. e1 = k̂ × ref  (normalizowane)
          4. e2 = k̂ × e1   (normalizowane) – dopełnia prawoskrętną bazę

        Parametry
        ---------
        k_vec : array (3,) – wektor falowy (dowolna długość)

        Zwraca
        ------
        e1, e2, k_hat : trójka wektorów jednostkowych (3,)
        """
        k_norm = np.linalg.norm(k_vec)
        if k_norm == 0:
            raise ValueError("Wektor falowy k nie moze byc zerowy.")
        k_hat = k_vec / k_norm

        # Wybór wektora referencyjnego niekolinearnego z k̂
        ref_vec = np.array([0, 1, 0]) if np.abs(k_hat[2]) > 0.9 else np.array([0, 0, 1])

        e1 = np.cross(k_hat, ref_vec)
        e1 /= np.linalg.norm(e1)

        e2 = np.cross(k_hat, e1)
        e2 /= np.linalg.norm(e2)

        return e1, e2, k_hat

    @classmethod
    def linear(cls, k_vec, alpha=0.0):
        """
        Generuje wektor polaryzacji liniowej obrócony o kąt alpha od osi e1.

        alpha = 0   → polaryzacja wzdłuż e1  (np. pozioma)
        alpha = π/2 → polaryzacja wzdłuż e2  (np. pionowa)

        Zwraca rzeczywisty wektor jednostkowy.
        """
        e1, e2, _ = cls.build_basis(k_vec)
        return np.cos(alpha) * e1 + np.sin(alpha) * e2

    @classmethod
    def RCP(cls, k_vec):
        """
        Generuje wektor polaryzacji kołowej prawoskrętnej (Right Circular Polarization).

        Definicja: E = (e1 + i·e2) / √2
        Przy patrzeniu pod prąd propagacji, wektor E obraca się zgodnie z ruchem wskazówek zegara.

        Zwraca zespolony wektor jednostkowy.
        """
        e1, e2, _ = cls.build_basis(k_vec)
        return (e1 + 1j * e2) / np.sqrt(2.0)

    @classmethod
    def LCP(cls, k_vec):
        """
        Generuje wektor polaryzacji kołowej lewoskrętnej (Left Circular Polarization).

        Definicja: E = (e1 − i·e2) / √2
        Przy patrzeniu pod prąd, wektor E obraca się przeciwnie do wskazówek zegara.
        LCP i RCP tworzą bazę ortogonalną – ich superpozycja daje polaryzację liniową.

        Zwraca zespolony wektor jednostkowy.
        """
        e1, e2, _ = cls.build_basis(k_vec)
        return (e1 - 1j * e2) / np.sqrt(2.0)

    @classmethod
    def elliptic(cls, k_vec, alpha=0.0, beta=0.0):
        """
        Generuje wektor polaryzacji eliptycznej.

        Parametry
        ---------
        alpha : float – kąt orientacji elipsy polaryzacji [rad]
        beta  : float – kąt eliptyczności [rad]
                  beta = 0   → polaryzacja liniowa
                  beta = π/4 → polaryzacja kołowa (RCP przy alpha=0)

        Implementacja oparta na macierzy Jonesa:
          J = cos(β)·[cos(α), sin(α)] + i·sin(β)·[-sin(α), cos(α)]

        Zwraca zespolony wektor (3,).
        """
        e1, e2, _ = cls.build_basis(k_vec)
        # Wektor Jonesa w lokalnej bazie (e1, e2)
        pol_local = (np.cos(beta)  * np.array([np.cos(alpha),  np.sin(alpha)]) +
                     1j * np.sin(beta) * np.array([-np.sin(alpha), np.cos(alpha)]))
        return pol_local[0] * e1 + pol_local[1] * e2

    @staticmethod
    def stokes_parameters(Ex, Ey):
        """
        Oblicza parametry Stokesa S0, S1, S2, S3 z zespolonych składowych pola Ex, Ey.

        Wzory (koherentne):
          S0 = |Ex|² + |Ey|²          (całkowite natężenie)
          S1 = |Ex|² − |Ey|²          (przewaga polaryzacji poziomej nad pionową)
          S2 = 2·Re(Ex·Ey*)           (polaryzacja diagonalna ±45°)
          S3 = 2·Im(Ex·Ey*)           (polaryzacja kołowa: >0 LCP, <0 RCP)

        Dla fali w pełni spolaryzowanej: S0² = S1² + S2² + S3² (punkt na sferze Poincarégo).

        Parametry
        ---------
        Ex, Ey : array complex – przestrzenne rozkłady składowych pola

        Zwraca
        ------
        S0, S1, S2, S3 : array float (takie same kształty jak Ex, Ey)
        """
        S0 = np.abs(Ex) ** 2 + np.abs(Ey) ** 2
        S1 = np.abs(Ex) ** 2 - np.abs(Ey) ** 2
        S2 = 2 * np.real(Ex * np.conj(Ey))
        S3 = 2 * np.imag(Ex * np.conj(Ey))
        return S0, S1, S2, S3
