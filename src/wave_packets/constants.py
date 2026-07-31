import scipy.constants as const
import numpy as np

EPS0 = const.epsilon_0
MU0 = const.mu_0
C = const.c
ETA0 = np.sqrt(MU0 / EPS0)
LAMBDA0 = 6.328e-07
K0 = 2 * np.pi / LAMBDA0
OMEGA0 = C * K0
GRID_SIZE = 100
X_MAX = 1e-05
Y_MAX = 1e-05
Z_MAX = 1e-05
T_MAX = 1e-14
