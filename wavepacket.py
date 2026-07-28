import numpy as np
from .constants import C

class PlaneWavePacket:
    def __init__(self, k_vec, polarization_vec, amplitude=1.0, phase=0.0, tau=1e-15, sigma=1e-6, r0=np.array([0, 0, 0])):
        """
        Inicjalizuje wektorowy pakiet fali płaskiej.
        
        k_vec: wektor falowy (numpy array)
        polarization_vec: zespolony wektor polaryzacji (z polarization.py)
        amplitude: amplituda pola elektrycznego
        phase: początkowa faza
        tau: szerokość czasowa pakietu (obwiednia Gaussa)
        sigma: przestrzenna szerokość pakietu
        r0: początkowe położenie centrum pakietu
        """
        self.k = np.array(k_vec, dtype=float)
        self.k_norm = np.linalg.norm(self.k)
        if self.k_norm == 0:
            raise ValueError("Wektor falowy k nie może być zerowy.")
        self.omega = self.k_norm * C
        
        self.pol = np.array(polarization_vec, dtype=complex)
        self.amplitude = amplitude
        self.phase = phase
        self.tau = tau
        self.sigma = sigma
        self.r0 = np.array(r0, dtype=float)

    def envelope(self, r, t):
        """
        Oblicza trójwymiarową obwiednię Gaussowską propagującą się w kierunku k.
        """
        k_hat = self.k / self.k_norm
        
        if r.ndim == 1:
            # Obliczenia dla pojedynczego punktu w przestrzeni
            dr = r - self.r0
            z_prime = np.dot(k_hat, dr)
            dr_long = z_prime * k_hat
            r_perp_sq = np.linalg.norm(dr - z_prime * k_hat)**2
        else:
            # Obliczenia dla siatki wielowymiarowej (np. 3, Nx, Nz)
            # Rozszerzamy r0 i k_hat o brakujące puste wymiary na końcu
            shape_ext = (3,) + (1,) * (r.ndim - 1)
            r0_reshaped = self.r0.reshape(shape_ext)
            k_hat_reshaped = k_hat.reshape(shape_ext)
            
            # Wektor od centrum
            dr = r - r0_reshaped
            
            # Projekcja na kierunek propagacji (współrzędna podłużna)
            z_prime = np.tensordot(k_hat, dr, axes=([0], [0]))
            
            # Składowa podłużna jako wektor
            dr_long = k_hat_reshaped * z_prime
            
            # Kwadrat modułu składowej poprzecznej (|dr - dr_long|^2)
            r_perp_sq = np.sum((dr - dr_long)**2, axis=0)
            
        # Obwiednia podłużna (porusza się z prędkością światła)
        env_long = np.exp(-((z_prime - C * t)**2) / (2 * self.sigma**2))
        
        # Obwiednia poprzeczna (statyczna szerokość wiązki)
        env_trans = np.exp(-r_perp_sq / (2 * self.sigma**2))
        
        return env_long * env_trans

    def field(self, r, t):
        """
        Zwraca wektory E oraz B w punkcie r w czasie t.
        r może być siatką (np. meshgrid).
        """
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
            
            # Dynamiczne dopasowanie wymiaru do siatki (np. (3, 1, 1) dla siatki 2D)
            shape_ext = (3,) + (1,) * (r.ndim - 1)
            pol_reshaped = self.pol.reshape(shape_ext)
            k_hat_reshaped = k_hat.reshape(shape_ext)
            
            E_field = self.amplitude * env * oscillation * pol_reshaped
            B_field = np.cross(k_hat_reshaped, E_field, axis=0) / C

        return E_field, B_field
