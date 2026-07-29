"""
poynting.py
===========
Klasa Poynting – obliczenia energetyczne pola elektromagnetycznego.

Teoria:
  Wektor Poyntinga S opisuje przepływ energii pola EM:
      S = (1/μ₀) · (E × B)     [W/m²]

  Gęstość energii pola elektromagnetycznego:
      u = ½·(ε₀·|E|² + |B|²/μ₀)     [J/m³]

  W przypadku pól zespolonych stosuje się dwie konwencje:
    • Uśredniona czasowo (time_averaged=True):
        ⟨S⟩ = ½·Re(E × B*) / μ₀
        ⟨u⟩ = ¼·(ε₀·|E|² + |B|²/μ₀)
    • Chwilowa (time_averaged=False):
        S(t) = Re(E) × Re(B) / μ₀
        u(t) = ½·(ε₀·|Re(E)|² + |Re(B)|²/μ₀)
"""
import numpy as np
from .constants import EPS0, MU0


class Poynting:

    @staticmethod
    def energy_density(E, B, time_averaged=True):
        """
        Oblicza gęstość energii pola elektromagnetycznego u [J/m³].

        Parametry
        ---------
        E            : array complex (3, ...) – pole elektryczne [V/m]
        B            : array complex (3, ...) – pole magnetyczne [T]
        time_averaged: bool – True → wartość uśredniona (dla fal harmonicznych)
                              False → wartość chwilowa (część rzeczywista)

        Zwraca
        ------
        u : array float (...) – gęstość energii [J/m³]
        """
        if time_averaged:
            # ⟨u⟩ = ¼·(ε₀·|E|² + |B|²/μ₀)  — dla fali harmonicznej
            E2 = np.real(np.sum(E * np.conj(E), axis=0))
            B2 = np.real(np.sum(B * np.conj(B), axis=0))
            return 0.25 * (EPS0 * E2 + (1.0 / MU0) * B2)
        else:
            # u(t) = ½·(ε₀·|Re(E)|² + |Re(B)|²/μ₀)
            E_real = np.real(E)
            B_real = np.real(B)
            E2 = np.sum(E_real ** 2, axis=0)
            B2 = np.sum(B_real ** 2, axis=0)
            return 0.5 * (EPS0 * E2 + (1.0 / MU0) * B2)

    @staticmethod
    def vector(E, B, time_averaged=True):
        """
        Oblicza wektor Poyntinga S [W/m²].

        Parametry
        ---------
        E            : array complex (3, ...) – pole elektryczne [V/m]
        B            : array complex (3, ...) – pole magnetyczne [T]
        time_averaged: bool – True  → ⟨S⟩ = ½·Re(E × B*) / μ₀
                              False → S(t) = Re(E) × Re(B) / μ₀

        Zwraca
        ------
        S : array float (3, ...) – wektor Poyntinga [W/m²]
        """
        # Wybór osi iloczynu wektorowego: 0 dla pól 3D+siatka, -1 dla wektora 1D
        axis = 0 if E.ndim > 1 else -1

        if time_averaged:
            # Uśredniony: ½·Re(E × B*) / μ₀
            S_complex = np.cross(E, np.conj(B), axis=axis)
            return 0.5 * np.real(S_complex) / MU0
        else:
            # Chwilowy: Re(E) × Re(B) / μ₀
            return np.cross(np.real(E), np.real(B), axis=axis) / MU0

    @staticmethod
    def intensity(E, B):
        """
        Oblicza natężenie promieniowania I = |⟨S⟩| [W/m²].

        Natężenie to moduł uśrednionego wektora Poyntinga.
        Jest to wielkość mierzona przez detektor optyczny.

        Parametry
        ---------
        E, B : array complex (3, ...) – pola elektryczne i magnetyczne

        Zwraca
        ------
        I : array float (...) – natężenie promieniowania [W/m²]
        """
        S_avg = Poynting.vector(E, B, time_averaged=True)
        axis  = 0 if S_avg.ndim > 1 else -1
        return np.linalg.norm(S_avg, axis=axis)

    @staticmethod
    def power(intensity_grid, dx, dy):
        """
        Oblicza całkowitą moc propagowaną przez przekrój poprzeczny wiązki.

        Realizuje dyskretną całkę powierzchniową: P = ∫∫ I dA ≈ Σ I·Δx·Δz

        Parametry
        ---------
        intensity_grid : array float (Nx, Nz) – natężenie promieniowania [W/m²]
        dx             : float – krok siatki wzdłuż x [m]
        dy             : float – krok siatki wzdłuż z [m]

        Zwraca
        ------
        P : float – całkowita moc [W]
        """
        return np.sum(intensity_grid) * dx * dy
