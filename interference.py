import numpy as np
from .riemann_silberstein import RiemannSilberstein

class Interference:
    """
    Klasa odpowiedzialna za liniową superpozycję (interferencję)
    dowolnej liczby wektorowych pakietów falowych.
    """
    def __init__(self, packets=None):
        if packets is None:
            self.packets = []
        elif isinstance(packets, list):
            self.packets = packets
        else:
            self.packets = list(packets)

    def add_packet(self, packet):
        """Dodaje pojedynczy pakiet falowy do superpozycji."""
        self.packets.append(packet)

    def field(self, r, t=0.0):
        """
        Oblicza całkowite pola E, B oraz F (Riemann-Silberstein)
        pochodzące od wszystkich pakietów dla siatki r w czasie t.
        """
        if not self.packets:
            shape = (3,) + r.shape[1:]
            return np.zeros(shape), np.zeros(shape), np.zeros(shape, dtype=complex)

        E_total, B_total = self.packets[0].field(r, t)
        
        for packet in self.packets[1:]:
            E_i, B_i = packet.field(r, t)
            E_total = E_total + E_i
            B_total = B_total + B_i
            
        F_total = RiemannSilberstein.vector(E_total, B_total)
        return E_total, B_total, F_total

    def compute_fields(self, X, Y, Z, t=0.0):
        """
        Metoda pomocnicza dla siatek podawanych jako osobne macierze X, Y, Z.
        """
        r = np.array([X, Y, Z])
        E_tot, B_tot, _ = self.field(r, t)
        return E_tot, B_tot


# Alias, aby zapewnić 100% kompatybilności niezależnie od użytej nazwy
Superposition = Interference
