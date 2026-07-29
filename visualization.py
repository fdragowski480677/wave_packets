"""
visualization.py
================
Klasa WaveVisualizer – zestaw metod do wizualizacji pól elektromagnetycznych.

Każda metoda plot_* tworzy figurę matplotlib i zwraca parę (fig, ax),
co pozwala na późniejsze dodawanie suwaków lub aktualizację danych
bez zamykania okna (interaktywność).

Konwencja osi:
  • Oś pozioma → x [μm]   (poprzecznie do propagacji)
  • Oś pionowa → z [μm]   (wzdłuż propagacji, lub oś pionowa okna)
  Wszystkie współrzędne siatki są wewnętrznie skalowane z [m] → [μm].
"""
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from mpl_toolkits.mplot3d import Axes3D  # wymagane dla projection='3d'
import numpy as np


class WaveVisualizer:
    def __init__(self, X, Z):
        """
        Inicjalizuje wizualizator i skaluje współrzędne siatki do μm.

        Parametry
        ---------
        X, Z : array (Nx, Nz) – siatki współrzędnych przestrzennych [m]
                Mogą mieć dodatkowe puste wymiary – zostaną usunięte przez squeeze().
        """
        # Usunięcie zbędnych wymiarów (np. (1, Nx, Nz) → (Nx, Nz))
        self.X_squeeze = np.squeeze(X)
        self.Z_squeeze = np.squeeze(Z)

        # Skalowanie do mikrometrów dla czytelnych osi wykresów
        self.X_um = self.X_squeeze * 1e6   # [μm]
        self.Z_um = self.Z_squeeze * 1e6   # [μm]

    def show(self):
        """Wyświetla wszystkie dotychczas otwarte okna matplotlib."""
        plt.show()

    def plot_intensity(self, intensity, title="Rozklad Natezenia I(x,z)", show=True):
        """
        Wykres 2D mapy kolorów (pcolormesh) dla rozkładu natężenia I(x,z).

        Używany dla: natężenia Poyntinga, gęstości energii RS, gęstości spinu.
        Paleta 'inferno' – od czarnego (min) przez pomarańczowe do białego (max).

        Parametry
        ---------
        intensity : array (..., Nx, Nz) – dane do wykreślenia
        title     : str – tytuł wykresu
        show      : bool – czy wywołać plt.show() (False przy suwaakach)

        Zwraca
        ------
        fig, ax : Figure, Axes – obiekty matplotlib do dalszej modyfikacji
        """
        intensity_sq = np.squeeze(intensity)
        fig, ax = plt.subplots(figsize=(8, 6))
        cp = ax.pcolormesh(self.X_um, self.Z_um, intensity_sq,
                           cmap='inferno', shading='auto')
        fig.colorbar(cp, ax=ax, label='Natezenie [W/m^2]')
        ax.set_title(title)
        ax.set_xlabel('x [um]')
        ax.set_ylabel('z [um]')
        plt.tight_layout()
        if show:
            self.show()
        return fig, ax

    def plot_phase(self, E_field_component, title="Faza fali", show=True):
        """
        Wykres 2D mapy fazy (angle) dla jednej składowej zespolonego pola E.

        Faza φ = arg(E_x lub E_y) ∈ (−π, π] wskazuje, gdzie jest grzbiet fali.
        Paleta 'twilight' – cykliczna, właściwa dla fazy (−π i +π to ten sam kolor).

        Parametry
        ---------
        E_field_component : array complex – np. E[0,:,:] (składowa Ex)
        title             : str
        show              : bool

        Zwraca
        ------
        fig, ax
        """
        phase = np.angle(np.squeeze(E_field_component))
        fig, ax = plt.subplots(figsize=(8, 6))
        cp = ax.pcolormesh(self.X_um, self.Z_um, phase,
                           cmap='twilight', shading='auto')
        fig.colorbar(cp, ax=ax, label='Faza [rad]')
        ax.set_title(title)
        ax.set_xlabel('x [um]')
        ax.set_ylabel('z [um]')
        plt.tight_layout()
        if show:
            self.show()
        return fig, ax

    def plot_poynting(self, Sx, Sz, intensity=None,
                      title="Przeplyw energii (Wektor Poyntinga)", show=True):
        """
        Wykres linii prądu (streamplot) wektora Poyntinga S = (Sx, Sz).

        Opcjonalne tło z mapą szarości natężenia I(x,z).
        Streamplot wymaga 1D tablic osi – metoda automatycznie wyciąga je z siatek.

        Parametry
        ---------
        Sx, Sz    : array (Nx, Nz) – składowe wektora Poyntinga [W/m²]
        intensity : array lub None – opcjonalne tło
        title     : str
        show      : bool

        Zwraca
        ------
        fig, ax
        """
        Sx_sq, Sz_sq = np.squeeze(Sx), np.squeeze(Sz)

        # Wyciąganie 1D osi do streamplot (wymóg matplotlib.streamplot)
        if self.X_squeeze.ndim == 2:
            if self.X_squeeze[0, 0] != self.X_squeeze[0, 1]:  # indexing='xy'
                x_1d = self.X_um[0, :]
                z_1d = self.Z_um[:, 0]
                U, V = Sx_sq, Sz_sq
                I_plot = np.squeeze(intensity) if intensity is not None else None
            else:  # indexing='ij' (nasz standard)
                x_1d = self.X_um[:, 0]
                z_1d = self.Z_um[0, :]
                U, V = Sx_sq.T, Sz_sq.T
                I_plot = np.squeeze(intensity).T if intensity is not None else None
        else:
            x_1d   = self.X_um
            z_1d   = self.Z_um
            U, V   = Sx_sq, Sz_sq
            I_plot = np.squeeze(intensity) if intensity is not None else None

        fig, ax = plt.subplots(figsize=(8, 6))

        # Opcjonalne tło (szarości) z rozkładem natężenia
        if I_plot is not None:
            ax.pcolormesh(x_1d, z_1d, I_plot, cmap='Greys_r', alpha=0.4, shading='auto')

        # Linie przepływu energii (kolor cyan dla kontrastu z ciemnym tłem)
        ax.streamplot(x_1d, z_1d, U, V, color='cyan', density=1.4, linewidth=1, arrowsize=1.2)

        ax.set_title(title)
        ax.set_xlabel('x [um]')
        ax.set_ylabel('z [um]')
        plt.tight_layout()
        if show:
            self.show()
        return fig, ax

    def plot_polarization_map(self, E_x, E_y, step=5,
                               title="Mapa lokalnej polaryzacji", show=True):
        """
        Wykres mapy elips polaryzacji w przestrzeni (x, z).

        Dla każdego (i,j)-tego węzła siatki (co 'step' kroków) rysuje trajektorię
        końca wektora E(t) = Re(E_x·e^(-iωt), E_y·e^(-iωt)) przez jeden okres.
        Kształt toru to elipsa – ogólny przypadek polaryzacji.

        Parametry
        ---------
        E_x, E_y : array complex (Nx, Nz) – składowe pola
        step     : int – co ile węzłów rysować elipsę (ograniczenie gęstości)
        title    : str
        show     : bool

        Zwraca
        ------
        fig, ax
        """
        E_x_sq, E_y_sq = np.squeeze(E_x), np.squeeze(E_y)
        fig, ax = plt.subplots(figsize=(10, 8))

        # Parametr czasu: jeden pełny okres oscylacji
        t_vals = np.linspace(0, 2 * np.pi, 50)

        # Krok siatki w μm – do skalowania elipsy
        dx_um = (self.X_um[1, 0] - self.X_um[0, 0]) if self.X_um.shape[0] > 1 else 0.1

        lines = []
        for i in range(0, self.X_um.shape[0], step):
            for j in range(0, self.X_um.shape[1], step):
                ex, ey = E_x_sq[i, j], E_y_sq[i, j]

                # Trajektoria Re(E) przez jeden okres (elipsa polaryzacji)
                Ex_t = np.real(ex * np.exp(-1j * t_vals))
                Ey_t = np.real(ey * np.exp(-1j * t_vals))

                # Normalizacja do rozmiaru kroku siatki (żeby elipsy się nie nakładały)
                max_amp = max(np.abs(ex), np.abs(ey)) + 1e-15
                scale   = 0.4 * dx_um * step / max_amp

                x_pos = self.X_um[i, j] + Ex_t * scale
                y_pos = self.Z_um[i, j] + Ey_t * scale

                # Zbieramy wszystkie elipsy do jednej kolekcji linii (wydajność)
                lines.append(np.column_stack([x_pos, y_pos]))

        # LineCollection jest szybsze niż wielokrotne wywołania ax.plot()
        lc = LineCollection(lines, colors='r', linewidths=0.8)
        ax.add_collection(lc)
        ax.set_xlim(self.X_um.min(), self.X_um.max())
        ax.set_ylim(self.Z_um.min(), self.Z_um.max())

        ax.set_title(title)
        ax.set_xlabel('x [um]')
        ax.set_ylabel('z [um]')
        ax.grid(True, linestyle='--', alpha=0.5)
        if show:
            self.show()
        return fig, ax

    def plot_stokes_maps(self, S0, S1, S2, S3, cmap='seismic', show=True):
        """
        Wykres czterech map parametrów Stokesa (układ 2×2).

        S0 – natężenie (zawsze ≥ 0, dlatego skala zaczyna się od min)
        S1 – różnica H/V (symetrycznie wokół zera)
        S2 – polaryzacja diagonalna (symetrycznie wokół zera)
        S3 – polaryzacja kołowa (symetrycznie wokół zera)

        Paleta 'seismic': niebieski=ujemny, biały=zero, czerwony=dodatni

        Parametry
        ---------
        S0..S3 : array float (Nx, Nz) – parametry Stokesa
        cmap   : str – paleta kolorów
        show   : bool

        Zwraca
        ------
        fig, axes : Figure, array (2,2) of Axes
        """
        fig, axes = plt.subplots(2, 2, figsize=(10, 8))

        # Usunięcie szumu numerycznego poniżej progu maszynowego
        S3_clean = np.where(np.abs(S3) < 1e-12, 0.0, S3)
        stokes = [S0, S1, S2, S3_clean]
        titles = [
            "S0 (Natezenie)",
            "S1 (Polaryzacja H/V)",
            "S2 (Polaryzacja +45/-45)",
            "S3 (Polaryzacja kolowa)"
        ]

        for ax, S, t in zip(axes.flat, stokes, titles):
            S_sq = np.squeeze(S)
            vmax = np.max(np.abs(S_sq)) if np.max(np.abs(S_sq)) > 1e-12 else 1.0
            # S0 nie jest symetryczne wokół 0
            vmin = -vmax if t != "S0 (Natezenie)" else np.min(S_sq)

            im = ax.pcolormesh(self.X_um, self.Z_um, S_sq,
                               cmap=cmap, vmin=vmin, vmax=vmax, shading='auto')
            fig.colorbar(im, ax=ax)
            ax.set_title(t)
            ax.set_xlabel('x [um]')
            ax.set_ylabel('z [um]')

        plt.tight_layout()
        if show:
            self.show()
        return fig, axes

    def plot_3d_surface(self, data, title="Wykres 3D Natezenia", show=True):
        """
        Wykres trójwymiarowej powierzchni danych skalaarnych I(x,z) lub podobnych.

        Używany do wizualizacji profilu intensywności pakietu gaussowskiego.
        Oś z wykresu 3D reprezentuje wartość danych (nie współrzędną przestrzenną).

        Parametry
        ---------
        data  : array (Nx, Nz) – dane skalarne do wyrysowania jako powierzchnia
        title : str
        show  : bool
        """
        data_sq = np.squeeze(data)
        fig = plt.figure(figsize=(10, 7))
        ax  = fig.add_subplot(111, projection='3d')
        surf = ax.plot_surface(self.X_um, self.Z_um, data_sq,
                               cmap='inferno', edgecolor='none')
        fig.colorbar(surf, ax=ax, label='Wartosc')
        ax.set_title(title)
        ax.set_xlabel('x [um]')
        ax.set_ylabel('z [um]')
        plt.tight_layout()
        if show:
            self.show()

    def plot_rs_density(self, rs_density, title="Gestosc energii RS |F|^2",
                        cmap='viridis', show=True):
        """
        Wykres 2D gęstości energii Riemanna-Silbersteina |F|² [J/m³].

        Fizyczna interpretacja: |F|² = ε₀/2·|E|² + 1/(2μ₀)·|B|²
        – jest proporcjonalna do całkowitej gęstości energii pola EM.

        Parametry
        ---------
        rs_density : array float (Nx, Nz)
        title      : str
        cmap       : str – paleta matplotlib
        show       : bool

        Zwraca
        ------
        fig, ax
        """
        rs_sq = np.squeeze(rs_density)
        fig, ax = plt.subplots(figsize=(8, 6))
        cp = ax.pcolormesh(self.X_um, self.Z_um, rs_sq, cmap=cmap, shading='auto')
        fig.colorbar(cp, ax=ax, label='Gestosc energii RS |F|^2 [J/m^3]')
        ax.set_title(title)
        ax.set_xlabel('x [um]')
        ax.set_ylabel('z [um]')
        plt.tight_layout()
        if show:
            self.show()
        return fig, ax

    def plot_poincare_sphere(self, S1, S2, S3, sample_step=1,
                              title="Trajektoria stanu polaryzacji na Sferze Poincarego",
                              show=True):
        """
        Wykres 3D sfery Poincarégo z punktami odpowiadającymi lokalnym stanom polaryzacji.

        Każdy punkt na sferze (s1, s2, s3) odpowiada węzłowi siatki przestrzennej.
        Wektory Stokesa są normalizowane do sfery jednostkowej (|s|=1).

        Mapa kolorów 'jet' – koduje indeks przestrzenny (położenie na siatce).

        Parametry
        ---------
        S1, S2, S3   : array float (Nx, Nz) – przestrzenne mapy parametrów Stokesa
        sample_step  : int – co ile punktów pobierać (redukcja gęstości)
        title        : str
        show         : bool
        """
        # Spłaszczenie siatki i podpróbkowanie
        S1_f = np.squeeze(S1).flatten()[::sample_step]
        S2_f = np.squeeze(S2).flatten()[::sample_step]
        S3_f = np.squeeze(S3).flatten()[::sample_step]

        # Normalizacja do sfery jednostkowej
        S_norm = np.sqrt(S1_f ** 2 + S2_f ** 2 + S3_f ** 2)
        S_norm[S_norm == 0] = 1.0
        s1, s2, s3 = S1_f / S_norm, S2_f / S_norm, S3_f / S_norm

        fig = plt.figure(figsize=(9, 8))
        ax  = fig.add_subplot(111, projection='3d')

        # Siatka parametryczna sfery jednostkowej
        u = np.linspace(0, 2 * np.pi, 50)
        v = np.linspace(0, np.pi, 50)
        xs = np.outer(np.cos(u), np.sin(v))
        ys = np.outer(np.sin(u), np.sin(v))
        zs = np.outer(np.ones(np.size(u)), np.cos(v))
        ax.plot_surface(xs, ys, zs, color='gray', alpha=0.15, edgecolor='none')

        # Osie pomocnicze sfery
        ax.plot([-1, 1], [0, 0], [0, 0], 'k--', alpha=0.5)
        ax.plot([0, 0], [-1, 1], [0, 0], 'k--', alpha=0.5)
        ax.plot([0, 0], [0, 0], [-1, 1], 'k--', alpha=0.5)

        # Punkty przestrzennych stanów polaryzacji
        scatter = ax.scatter(s1, s2, s3,
                             c=np.arange(len(s1)), cmap='jet', s=25, alpha=0.8)
        fig.colorbar(scatter, ax=ax, label='Indeks wezla przestrzennego', shrink=0.6)

        ax.set_xlabel('S1 (H / V)')
        ax.set_ylabel('S2 (+45 / -45)')
        ax.set_zlabel('S3 (RCP / LCP)')
        ax.set_title(title)
        ax.set_box_aspect([1, 1, 1])
        plt.tight_layout()
        if show:
            self.show()

    def plot_spin_density(self, spin_z, title="Gestosc Spinowego Momentu Pedu (SAM)",
                          show=True):
        """
        Wykres 2D z-składowej gęstości spinu optycznego (SAM).

        Wartości dodatnie → dominuje LCP (lewo), ujemne → RCP (prawo).
        Paleta 'PuOr' – dywergentna, symetryczna wokół zera.

        Parametry
        ---------
        spin_z : array float (Nx, Nz) – gęstość spinu wzdłuż z [J·s/m³]
        title  : str
        show   : bool
        """
        spin_z_sq = np.squeeze(spin_z)
        fig, ax   = plt.subplots(figsize=(8, 6))

        vmax = np.max(np.abs(spin_z_sq)) if np.max(np.abs(spin_z_sq)) > 1e-18 else 1.0
        cp = ax.pcolormesh(self.X_um, self.Z_um, spin_z_sq,
                           cmap='PuOr', vmin=-vmax, vmax=vmax, shading='auto')
        fig.colorbar(cp, ax=ax, label='Gestosc spinu S_z [J*s/m^3]')

        ax.set_title(title)
        ax.set_xlabel('x [um]')
        ax.set_ylabel('z [um]')
        plt.tight_layout()
        if show:
            self.show()
