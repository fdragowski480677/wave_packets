"""
interference.py
===============
Klasa Interference – liniowa superpozycja dowolnej liczby pakietów falowych.

Fizyczna interpretacja:
  Zasada superpozycji w liniowej elektromagnetyce (równania Maxwella są liniowe):
    E_total = Σ E_i,    B_total = Σ B_i

  Klasa agreguje listę obiektów PlaneWavePacket i oblicza ich łączne pole.
  Dodatkowo oblicza wektor Riemanna-Silbersteina F = F(E_total, B_total),
  który koduje obie składowe pola w jednym zespolonym obiekcie.

Alias Superposition = Interference zapewnia kompatybilność z wcześniejszymi wersjami kodu.
"""
import numpy as np
from .riemann_silberstein import RiemannSilberstein


class Interference:
    """
    Agregator pakietów falowych realizujący liniową superpozycję pól E i B.
    """

    def __init__(self, packets=None):
        """
        Parametry
        ---------
        packets : list of PlaneWavePacket lub None
            Lista pakietów tworzących superpozycję.
            Można też tworzyć pusty obiekt i dodawać pakiety metodą add_packet().
        """
        if packets is None:
            self.packets = []
        elif isinstance(packets, list):
            self.packets = packets
        else:
            self.packets = list(packets)

    def add_packet(self, packet):
        """
        Dodaje pojedynczy pakiet falowy do superpozycji.

        Parametry
        ---------
        packet : PlaneWavePacket
        """
        self.packets.append(packet)

    def field(self, r, t=0.0):
        """
        Oblicza całkowite pola E_total, B_total i F_RS dla siatki punktów r w czasie t.

        Algorytm:
          1. Pole pierwszego pakietu jest bazą (zerowanie nie jest konieczne – unikamy alokacji).
          2. Kolejne pakiety są dodawane iteracyjnie (superpozycja liniowa).
          3. Wektor Riemanna-Silbersteina: F = √(ε₀/2)·E + i·√(1/(2μ₀))·B

        Parametry
        ---------
        r : array (3,) lub (3, Nx, Nz) – punkty przestrzenne [m]
        t : float – chwila czasu [s]

        Zwraca
        ------
        E_total : array complex (3, ...) – suma pól elektrycznych [V/m]
        B_total : array complex (3, ...) – suma pól magnetycznych [T]
        F_total : array complex (3, ...) – wektor Riemanna-Silbersteina [sqrt(J/m³)]
        """
        if not self.packets:
            # Pusty zestaw: zwracamy zero o kształcie zgodnym z siatką r
            shape = (3,) + r.shape[1:]
            return np.zeros(shape), np.zeros(shape), np.zeros(shape, dtype=complex)

        # Inicjalizacja polami pierwszego pakietu (bez zbędnego zerowania)
        E_total, B_total = self.packets[0].field(r, t)

        # Dodawanie kolejnych pakietów (zasada superpozycji)
        for packet in self.packets[1:]:
            E_i, B_i = packet.field(r, t)
            E_total = E_total + E_i
            B_total = B_total + B_i

        # Wektor RS łączy E i B w jeden zespolony obiekt (wygodny w obliczeniach spinu)
        F_total = RiemannSilberstein.vector(E_total, B_total)

        return E_total, B_total, F_total

    def compute_fields(self, X, Y, Z, t=0.0):
        """
        Metoda pomocnicza: przyjmuje osobne siatki X, Y, Z zamiast spakowanego r.
        Wygodna, gdy siatka pochodzi bezpośrednio z np.meshgrid().

        Parametry
        ---------
        X, Y, Z : array (Nx, Nz) – siatki współrzędnych [m]
        t       : float – chwila czasu [s]

        Zwraca
        ------
        E_tot, B_tot : array (3, Nx, Nz) – sumaryczne pola
        """
        r = np.array([X, Y, Z])
        E_tot, B_tot, _ = self.field(r, t)
        return E_tot, B_tot


# Alias dla zachowania kompatybilności wstecznej
Superposition = Interference
