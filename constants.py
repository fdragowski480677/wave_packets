"""
constants.py
============
Centralne repozytorium stałych fizycznych i parametrów domyślnych
używanych w całym pakiecie wave_packets.

Wartości pochodzą z biblioteki scipy.constants (CODATA 2018),
co gwarantuje spójność numeryczną z innymi obliczeniami SciPy.
"""
import scipy.constants as const
import numpy as np

# ── Podstawowe stałe fizyczne (SI) ──────────────────────────────────────────
EPS0 = const.epsilon_0          # Przenikalność elektryczna próżni [F/m]
MU0  = const.mu_0               # Przenikalność magnetyczna próżni [H/m]
C    = const.c                  # Prędkość światła w próżni [m/s]
ETA0 = np.sqrt(MU0 / EPS0)     # Impedancja charakterystyczna próżni [Ω] ≈ 376.7 Ω

# ── Referencyjne parametry fali (laser He-Ne, 632.8 nm) ─────────────────────
LAMBDA0 = 632.8e-9              # Długość fali [m]
K0      = 2 * np.pi / LAMBDA0  # Moduł wektora falowego k = 2π/λ [1/m]
OMEGA0  = C * K0               # Częstość kołowa ω = c·k [rad/s]

# ── Domyślne rozmiary siatki przestrzennej i czasowej ───────────────────────
# Używane przez SpaceTimeGrid, jeśli nie podano jawnych argumentów
GRID_SIZE = 100     # Liczba punktów wzdłuż każdej osi siatki
X_MAX     = 10e-6   # Połowa rozmiaru obszaru symulacji w kierunku x [m]
Y_MAX     = 10e-6   # Połowa rozmiaru obszaru symulacji w kierunku y [m]
Z_MAX     = 10e-6   # Połowa rozmiaru obszaru symulacji w kierunku z [m]
T_MAX     = 10e-15  # Maksymalny czas symulacji [s]
