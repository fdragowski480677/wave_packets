import numpy as np
from .riemann_silberstein import RiemannSilberstein

class Interference:
    def __init__(self, packets):
        # Przyjmuje listę obiektów PlaneWavePacket.
        self.packets = packets

    def field(self, r, t):
        """
        Oblicza całkowite pole E, B oraz F (Riemann-Silberstein)
        pochodzące od wszystkich pakietów w punkcie r i czasie t.
        """
        # Inicjalizacja zerowymi polami o odpowiednich wymiarach
        # Pobieramy kształt z pierwszego pakietu
        E_total, B_total = self.packets[0].field(r, t)
        
        # Sumowanie pozostałych pakietów (jeśli są)
        for packet in self.packets[1:]:
            E_i, B_i = packet.field(r, t)
            E_total += E_i
            B_total += B_i
            
        # Obliczenie wektora Riemanna-Silbersteina dla superpozycji
        F_total = RiemannSilberstein.vector(E_total, B_total)
        
        return E_total, B_total, F_total
