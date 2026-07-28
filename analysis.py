import numpy as np
from .constants import GRID_SIZE, X_MAX, Z_MAX

class SpaceTimeGrid:
    @staticmethod
    def create_2d_xz_grid(x_max=X_MAX, z_max=Z_MAX, size=GRID_SIZE):
        """
        Generuje siatkę 2D w płaszczyźnie Y=0.
        Zwraca: wektor przestrzenny r o kształcie (3, size, size) 
                oraz siatki X, Z do wizualizacji.
        """
        x = np.linspace(-x_max/2, x_max/2, size)
        z = np.linspace(-z_max/2, z_max/2, size)
        X, Z = np.meshgrid(x, z, indexing='ij')
        
        # Płaszczyzna Y = 0
        Y = np.zeros_like(X)
        
        # r musi mieć wymiar [3, Nx, Nz] do operacji wektorowych
        r = np.array([X, Y, Z])
        return r, X, Z
