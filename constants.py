import scipy.constants as const
import numpy as np

# Podstawowe stałe fizyczne
EPS0 = const.epsilon_0
MU0 = const.mu_0
C = const.c
ETA0 = np.sqrt(MU0 / EPS0)  # Impedancja próżni

# Parametry referencyjne fali (np. dla lasera He-Ne)
LAMBDA0 = 632.8e-9
K0 = 2 * np.pi / LAMBDA0
OMEGA0 = C * K0

# Domyślne parametry siatki i przestrzeni
GRID_SIZE = 100
X_MAX = 10e-6
Y_MAX = 10e-6
Z_MAX = 10e-6
T_MAX = 10e-15
