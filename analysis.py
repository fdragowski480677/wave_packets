"""
analysis.py
===========
Moduł pomocniczy do generowania siatek przestrzenno-czasowych.

Klasa SpaceTimeGrid dostarcza metody fabryczne tworzące siatki gotowe
do użycia z klasami PlaneWavePacket i Interference. Wynikiem jest
zawsze tablica r o kształcie (3, Nx, Nz), czyli (komponenty xyz, oś x, oś z),
co jest wymagane przez metody field() pakietów falowych.
"""
import numpy as np
from .constants import GRID_SIZE, X_MAX, Z_MAX


class SpaceTimeGrid:
    """
    Generuje siatki przestrzenne do symulacji pól elektromagnetycznych.
    """

    @staticmethod
    def create_2d_xz_grid(x_max=X_MAX, z_max=Z_MAX, size=GRID_SIZE):
        """
        Generuje symetryczną siatkę 2D w płaszczyźnie Y=0 (xz-plane).

        Siatka rozciąga się od -x_max/2 do +x_max/2 wzdłuż x
        i od -z_max/2 do +z_max/2 wzdłuż z (oś propagacji).

        Parametry
        ---------
        x_max : float – całkowity rozmiar obszaru wzdłuż x [m]  (default: X_MAX)
        z_max : float – całkowity rozmiar obszaru wzdłuż z [m]  (default: Z_MAX)
        size  : int   – liczba punktów wzdłuż każdej osi         (default: GRID_SIZE)

        Zwraca
        ------
        r : array (3, size, size)   – wektor pozycji dla każdego punktu siatki [m]
            r[0] = X, r[1] = 0, r[2] = Z
        X : array (size, size)      – siatka współrzędnych x [m]
        Z : array (size, size)      – siatka współrzędnych z [m]

        Uwagi
        -----
        Używamy indexing='ij', tzn. X[i, j] odpowiada x_i, Z[i, j] odpowiada z_j.
        Skalowanie do mikrometrów jest wykonywane w WaveVisualizer (×1e6).
        """
        x = np.linspace(-x_max / 2, x_max / 2, size)
        z = np.linspace(-z_max / 2, z_max / 2, size)

        # meshgrid z indexing='ij': X zmienia się wzdłuż wymiaru 0, Z wzdłuż 1
        X, Z = np.meshgrid(x, z, indexing='ij')

        # Płaszczyzna Y=0 (symulacja 2D w płaszczyźnie xz)
        Y = np.zeros_like(X)

        # Spakowanie do tablicy (3, Nx, Nz) wymaganej przez field()
        r = np.array([X, Y, Z])
        return r, X, Z
