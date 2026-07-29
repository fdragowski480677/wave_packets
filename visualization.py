import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from mpl_toolkits.mplot3d import Axes3D
import numpy as np

class WaveVisualizer:
    def __init__(self, X, Z):
        """
        Inicjalizuje obiekt wizualizatora, przechowując i odpowiednio skalując 
        współrzędne siatki przestrzennej.
        """
        # Spłaszczenie tablic w celu usunięcia zbędnych wymiarów (np. w symulacjach czasowych)
        self.X_squeeze = np.squeeze(X)
        self.Z_squeeze = np.squeeze(Z)
        
        # Skalowanie do mikrometrów na potrzeby czytelnych osi wykresów
        self.X_um = self.X_squeeze * 1e6
        self.Z_um = self.Z_squeeze * 1e6

    def show(self):
        """Wyświetla wszystkie wygenerowane do tej pory wykresy."""
        if plt.show:
            plt.show()

    def plot_intensity(self, intensity, title="Rozkład Natężenia I(x,z)", show=True):
        intensity_sq = np.squeeze(intensity)
        fig, ax = plt.subplots(figsize=(8, 6))
        cp = ax.pcolormesh(self.X_um, self.Z_um, intensity_sq, cmap='inferno', shading='auto')
        fig.colorbar(cp, ax=ax, label='Natężenie [W/m^2]')
        ax.set_title(title)
        ax.set_xlabel('x [μm]')
        ax.set_ylabel('z [μm]')
        plt.tight_layout()
        if show:
            self.show()
        return fig, ax

    def plot_phase(self, E_field_component, title="Faza fali", show=True):
        phase = np.angle(np.squeeze(E_field_component))
        fig, ax = plt.subplots(figsize=(8, 6))
        cp = ax.pcolormesh(self.X_um, self.Z_um, phase, cmap='twilight', shading='auto')
        fig.colorbar(cp, ax=ax, label='Faza [rad]')
        ax.set_title(title)
        ax.set_xlabel('x [μm]')
        ax.set_ylabel('z [μm]')
        plt.tight_layout()
        if show:
            self.show()
        return fig, ax

    def plot_poynting(self, Sx, Sz, intensity=None, title="Przepływ energii (Wektor Poyntinga)", show=True):
        Sx_sq, Sz_sq = np.squeeze(Sx), np.squeeze(Sz)
        
        if self.X_squeeze.ndim == 2:
            if self.X_squeeze[0, 0] != self.X_squeeze[0, 1]:  # indexing='xy'
                x_1d = self.X_um[0, :]
                z_1d = self.Z_um[:, 0]
                U, V = Sx_sq, Sz_sq
                I_plot = np.squeeze(intensity) if intensity is not None else None
            else:  # indexing='ij'
                x_1d = self.X_um[:, 0]
                z_1d = self.Z_um[0, :]
                U, V = Sx_sq.T, Sz_sq.T
                I_plot = np.squeeze(intensity).T if intensity is not None else None
        else:
            x_1d = self.X_um
            z_1d = self.Z_um
            U, V = Sx_sq, Sz_sq
            I_plot = np.squeeze(intensity) if intensity is not None else None

        fig, ax = plt.subplots(figsize=(8, 6))
        
        if I_plot is not None:
            ax.pcolormesh(x_1d, z_1d, I_plot, cmap='Greys_r', alpha=0.4, shading='auto')
            
        ax.streamplot(x_1d, z_1d, U, V, color='cyan', density=1.4, linewidth=1, arrowsize=1.2)
        
        ax.set_title(title)
        ax.set_xlabel('x [μm]')
        ax.set_ylabel('z [μm]')
        plt.tight_layout()
        
        if show:
            self.show()
        return fig, ax

    def plot_polarization_map(self, E_x, E_y, step=5, title="Mapa lokalnej polaryzacji", show=True):
        E_x_sq, E_y_sq = np.squeeze(E_x), np.squeeze(E_y)
        fig, ax = plt.subplots(figsize=(10, 8))
        
        t_vals = np.linspace(0, 2*np.pi, 50)
        
        # Obliczamy krok siatki (w [um])
        dx_um = self.X_um[1, 0] - self.X_um[0, 0] if self.X_um.shape[0] > 1 else 0.1

        lines = []
        for i in range(0, self.X_um.shape[0], step):
            for j in range(0, self.X_um.shape[1], step):
                ex, ey = E_x_sq[i, j], E_y_sq[i, j]
                
                Ex_t = np.real(ex * np.exp(-1j * t_vals))
                Ey_t = np.real(ey * np.exp(-1j * t_vals))

                max_amp = max(np.abs(ex), np.abs(ey)) + 1e-15
                scale = 0.4 * dx_um * step / max_amp
                
                x_pos = self.X_um[i, j] + Ex_t * scale
                y_pos = self.Z_um[i, j] + Ey_t * scale
                
                # Dodanie do wektoryzowanej kolekcji
                lines.append(np.column_stack([x_pos, y_pos]))
                
        lc = LineCollection(lines, colors='r', linewidths=0.8)
        ax.add_collection(lc)
        ax.set_xlim(self.X_um.min(), self.X_um.max())
        ax.set_ylim(self.Z_um.min(), self.Z_um.max())
        
        ax.set_title(title)
        ax.set_xlabel('x [μm]')
        ax.set_ylabel('z [μm]')
        ax.grid(True, linestyle='--', alpha=0.5)
        
        if show:
            self.show()
        return fig, ax

    def plot_stokes_maps(self, S0, S1, S2, S3, cmap='seismic', show=True):
        fig, axes = plt.subplots(2, 2, figsize=(10, 8))

        # Wyczyszczenie szumu numerycznego poniżej 1e-12 i poprawne użycie
        S3_clean = np.where(np.abs(S3) < 1e-12, 0.0, S3)
        stokes = [S0, S1, S2, S3_clean]
        titles = ["S0 (Natężenie)", "S1 (Polaryzacja H/V)", "S2 (Polaryzacja +45/-45)", "S3 (Polaryzacja kołowa)"]

        for ax, S, t in zip(axes.flat, stokes, titles):
            S_sq = np.squeeze(S)
            vmax = np.max(np.abs(S_sq)) if np.max(np.abs(S_sq)) > 1e-12 else 1.0
            vmin = -vmax if t != "S0 (Natężenie)" else np.min(S_sq)

            im = ax.pcolormesh(self.X_um, self.Z_um, S_sq, cmap=cmap, vmin=vmin, vmax=vmax, shading='auto')
            fig.colorbar(im, ax=ax)

            ax.set_title(t)
            ax.set_xlabel('x [μm]')
            ax.set_ylabel('z [μm]')

        plt.tight_layout()
        if show:
            self.show()
        return fig, plt.axes

    def plot_3d_surface(self, data, title="Wykres 3D Natężenia", show=True):
        data_sq = np.squeeze(data)
        fig = plt.figure(figsize=(10, 7))
        ax = fig.add_subplot(111, projection='3d')
        surf = ax.plot_surface(self.X_um, self.Z_um, data_sq, cmap='inferno', edgecolor='none')
        fig.colorbar(surf, ax=ax, label='Wartość')
        ax.set_title(title)
        ax.set_xlabel('x [μm]')
        ax.set_ylabel('z [μm]')
        plt.tight_layout()
        if show:
            self.show()

    def plot_rs_density(self, rs_density, title="Gęstość energii RS |F|^2", cmap='viridis', show=True):
        rs_sq = np.squeeze(rs_density)
        fig, ax = plt.subplots(figsize=(8, 6))
        cp = ax.pcolormesh(self.X_um, self.Z_um, rs_sq, cmap=cmap, shading='auto')
        fig.colorbar(cp, ax=ax, label='Gęstość energii RS |F|^2 [J/m^3]')
        ax.set_title(title)
        ax.set_xlabel('x [μm]')
        ax.set_ylabel('z [μm]')
        plt.tight_layout()
        if show:
            self.show()
        return fig, ax

    def plot_poincare_sphere(self, S1, S2, S3, sample_step=1, title="Trajektoria stanu polaryzacji na Sferze Poincarégo", show=True):
        S1_f = np.squeeze(S1).flatten()[::sample_step]
        S2_f = np.squeeze(S2).flatten()[::sample_step]
        S3_f = np.squeeze(S3).flatten()[::sample_step]

        S_norm = np.sqrt(S1_f**2 + S2_f**2 + S3_f**2)
        S_norm[S_norm == 0] = 1.0
        s1, s2, s3 = S1_f / S_norm, S2_f / S_norm, S3_f / S_norm

        fig = plt.figure(figsize=(9, 8))
        ax = fig.add_subplot(111, projection='3d')

        u = np.linspace(0, 2 * np.pi, 50)
        v = np.linspace(0, np.pi, 50)
        xs = np.outer(np.cos(u), np.sin(v))
        ys = np.outer(np.sin(u), np.sin(v))
        zs = np.outer(np.ones(np.size(u)), np.cos(v))
        ax.plot_surface(xs, ys, zs, color='gray', alpha=0.15, edgecolor='none')

        ax.plot([-1, 1], [0, 0], [0, 0], 'k--', alpha=0.5)
        ax.plot([0, 0], [-1, 1], [0, 0], 'k--', alpha=0.5)
        ax.plot([0, 0], [0, 0], [-1, 1], 'k--', alpha=0.5)

        scatter = ax.scatter(s1, s2, s3, c=np.arange(len(s1)), cmap='jet', s=25, alpha=0.8)
        fig.colorbar(scatter, ax=ax, label='Indeks węzła przestrzennego', shrink=0.6)

        ax.set_xlabel('S1 (H / V)')
        ax.set_ylabel('S2 (+45 / -45)')
        ax.set_zlabel('S3 (RCP / LCP)')
        ax.set_title(title)
        
        ax.set_box_aspect([1, 1, 1])
        plt.tight_layout()
        if show:
            self.show()

    def plot_energy_backflow(self, Sz, title="Obszary Przepływu Wstecznego Energii (Sz < 0)", show=True):
        Sz_sq = np.squeeze(Sz)
        fig, ax = plt.subplots(figsize=(8, 6))

        backflow_mask = np.where(Sz_sq < 0, Sz_sq, 0.0)

        cp = ax.pcolormesh(self.X_um, self.Z_um, backflow_mask, cmap='coolwarm', shading='auto')
        fig.colorbar(cp, ax=ax, label='Ujemna składowa Sz [W/m^2]')

        ax.set_title(title)
        ax.set_xlabel('x [μm]')
        ax.set_ylabel('z [μm]')
        plt.tight_layout()
        if show:
            self.show()

    def plot_spin_density(self, spin_z, title="Gęstość Spinowego Momentu Pędu (SAM)", show=True):
        spin_z_sq = np.squeeze(spin_z)
        fig, ax = plt.subplots(figsize=(8, 6))

        vmax = np.max(np.abs(spin_z_sq)) if np.max(np.abs(spin_z_sq)) > 1e-18 else 1.0
        cp = ax.pcolormesh(self.X_um, self.Z_um, spin_z_sq, cmap='PuOr', vmin=-vmax, vmax=vmax, shading='auto')
        fig.colorbar(cp, ax=ax, label='Gęstość spinu S_z [J·s/m^3]')

        ax.set_title(title)
        ax.set_xlabel('x [μm]')
        ax.set_ylabel('z [μm]')
        plt.tight_layout()
        if show:
            self.show()
