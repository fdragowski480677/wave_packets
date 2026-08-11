import matplotlib
try:
    import PyQt5  # type: ignore
    matplotlib.use("QtAgg", force=True)
except Exception:
    try:
        import PySide2  # type: ignore
        matplotlib.use("QtAgg", force=True)
    except Exception:
        matplotlib.use("TkAgg", force=True)
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np


class WaveVisualizer:

    def __init__(self, X, Z):
        self.X_squeeze = np.squeeze(X)
        self.Z_squeeze = np.squeeze(Z)
        self.X_um = self.X_squeeze * 1000000.0
        self.Z_um = self.Z_squeeze * 1000000.0

    def show(self):
        plt.show(block=True)

    def _get_figure_and_axis(self, ax=None, figsize=(8, 6), projection=None):
        if ax is None:
            fig = plt.figure(figsize=figsize)
            ax = fig.add_subplot(111, projection=projection)
        else:
            fig = ax.figure
            ax.clear()
        return fig, ax

    def update_plot(self, artist, data, **kwargs):
        """
        Generic update method to mutate plot data in-place.
        Depending on the artist type, uses different update mechanisms.
        """
        if isinstance(artist, plt.matplotlib.collections.PathCollection): # pcolormesh
            artist.set_array(np.squeeze(data).ravel())
            return artist
        elif isinstance(artist, plt.matplotlib.collections.LineCollection): # polarization
            artist.set_segments(data)
            return artist
        elif hasattr(artist, 'set_UVC'): # streamplot
            artist.set_UVC(data[0], data[1])
            return artist
        elif hasattr(artist, 'set_offsets'): # scatter
            artist.set_offsets(np.column_stack([data[0], data[1]]))
            return artist
        else:
            # Fallback for 3D surfaces or things that need redrawing
            return None

    def plot_intensity(
        self,
        intensity,
        title="Rozklad Natezenia I(x,z)",
        show=True,
        ax=None,
        colorbar=True,
    ):
        intensity_sq = np.squeeze(intensity)
        use_tight_layout = ax is None
        fig, ax = self._get_figure_and_axis(ax=ax, figsize=(8, 6))
        cp = ax.pcolormesh(
            self.X_um, self.Z_um, intensity_sq, cmap="inferno", shading="auto"
        )
        if colorbar:
            fig.colorbar(cp, ax=ax, label="Natezenie [W/m^2]")
        ax.set_title(title)
        ax.set_xlabel("x [um]")
        ax.set_ylabel("z [um]")
        if show:
            self.show()
        return (fig, ax, cp)

    def plot_phase(
        self,
        E_field_component,
        title="Faza fali",
        show=True,
        ax=None,
        colorbar=True,
    ):
        phase = np.angle(np.squeeze(E_field_component))
        use_tight_layout = ax is None
        fig, ax = self._get_figure_and_axis(ax=ax, figsize=(8, 6))
        cp = ax.pcolormesh(self.X_um, self.Z_um, phase, cmap="twilight", shading="auto")
        if colorbar:
            fig.colorbar(cp, ax=ax, label="Faza [rad]")
        ax.set_title(title)
        ax.set_xlabel("x [um]")
        ax.set_ylabel("z [um]")
        if show:
            self.show()
        return (fig, ax, cp)

    def plot_poynting(
        self,
        Sx,
        Sz,
        intensity=None,
        title="Przeplyw energii (Wektor Poyntinga)",
        show=True,
        ax=None,
        colorbar=True,
    ):
        Sx_sq, Sz_sq = (np.squeeze(Sx), np.squeeze(Sz))
        use_tight_layout = ax is None
        if self.X_squeeze.ndim == 2:
            if self.X_squeeze[0, 0] != self.X_squeeze[0, 1]:
                x_1d = self.X_um[0, :]
                z_1d = self.Z_um[:, 0]
                U, V = (Sx_sq, Sz_sq)
                I_plot = np.squeeze(intensity) if intensity is not None else None
            else:
                x_1d = self.X_um[:, 0]
                z_1d = self.Z_um[0, :]
                U, V = (Sx_sq.T, Sz_sq.T)
                I_plot = np.squeeze(intensity).T if intensity is not None else None
        else:
            x_1d = self.X_um
            z_1d = self.Z_um
            U, V = (Sx_sq, Sz_sq)
            I_plot = np.squeeze(intensity) if intensity is not None else None
        fig, ax = self._get_figure_and_axis(ax=ax, figsize=(8, 6))
        if I_plot is not None:
            ax.pcolormesh(x_1d, z_1d, I_plot, cmap="Greys_r", alpha=0.4, shading="auto")
        strm = ax.streamplot(
            x_1d, z_1d, U, V, color="cyan", density=1.4, linewidth=1, arrowsize=1.2
        )
        ax.set_title(title)
        ax.set_xlabel("x [um]")
        ax.set_ylabel("z [um]")
        if show:
            self.show()
        return (fig, ax, strm)

    def plot_polarization_map(
        self,
        E_x,
        E_y,
        step=5,
        title="Mapa lokalnej polaryzacji",
        show=True,
        ax=None,
    ):
        E_x_sq, E_y_sq = (np.squeeze(E_x), np.squeeze(E_y))
        use_tight_layout = ax is None
        fig, ax = self._get_figure_and_axis(ax=ax, figsize=(10, 8))
        t_vals = np.linspace(0, 2 * np.pi, 50)
        dx_um = self.X_um[1, 0] - self.X_um[0, 0] if self.X_um.shape[0] > 1 else 0.1
        lines = []
        for i in range(0, self.X_um.shape[0], step):
            for j in range(0, self.X_um.shape[1], step):
                ex, ey = (E_x_sq[i, j], E_y_sq[i, j])
                Ex_t = np.real(ex * np.exp(-1j * t_vals))
                Ey_t = np.real(ey * np.exp(-1j * t_vals))
                max_amp = max(np.abs(ex), np.abs(ey)) + 1e-15
                scale = 0.4 * dx_um * step / max_amp
                x_pos = self.X_um[i, j] + Ex_t * scale
                y_pos = self.Z_um[i, j] + Ey_t * scale
                lines.append(np.column_stack([x_pos, y_pos]))
        lc = LineCollection(lines, colors="r", linewidths=0.8)
        ax.add_collection(lc)
        ax.set_xlim(self.X_um.min(), self.X_um.max())
        ax.set_ylim(self.Z_um.min(), self.Z_um.max())
        ax.set_title(title)
        ax.set_xlabel("x [um]")
        ax.set_ylabel("z [um]")
        ax.grid(True, linestyle="--", alpha=0.5)
        if show:
            self.show()
        return (fig, ax, lc)

    def plot_stokes_maps(
        self, S0, S1, S2, S3, cmap="seismic", show=True, axes=None, colorbar=True
    ):
        if axes is None:
            fig, axes = plt.subplots(2, 2, figsize=(10, 8))
        else:
            fig = axes.flat[0].figure
            fig.clf()
            axes = fig.subplots(2, 2)
        S3_clean = np.where(np.abs(S3) < 1e-12, 0.0, S3)
        stokes = [S0, S1, S2, S3_clean]
        titles = [
            "S0 (Natezenie)",
            "S1 (Polaryzacja H/V)",
            "S2 (Polaryzacja +45/-45)",
            "S3 (Polaryzacja kolowa)",
        ]
        cps = []
        for ax, S, t in zip(axes.flat, stokes, titles):
            S_sq = np.squeeze(S)
            vmax = np.max(np.abs(S_sq)) if np.max(np.abs(S_sq)) > 1e-12 else 1.0
            vmin = -vmax if t != "S0 (Natezenie)" else np.min(S_sq)
            im = ax.pcolormesh(
                self.X_um,
                self.Z_um,
                S_sq,
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                shading="auto",
            )
            if colorbar:
                fig.colorbar(im, ax=ax)
            ax.set_title(t)
            ax.set_xlabel("x [um]")
            ax.set_ylabel("z [um]")
            cps.append(im)
        if show:
            self.show()
        return (fig, axes, cps)

    def plot_3d_surface(
        self, data, title="Wykres 3D Natezenia", show=True, ax=None, colorbar=True
    ):
        data_sq = np.squeeze(data)
        use_tight_layout = ax is None
        fig, ax = self._get_figure_and_axis(ax=ax, figsize=(10, 7), projection="3d")
        surf = ax.plot_surface(
            self.X_um, self.Z_um, data_sq, cmap="inferno", edgecolor="none"
        )
        if colorbar:
            fig.colorbar(surf, ax=ax, label="Wartosc")
        ax.set_title(title)
        ax.set_xlabel("x [um]")
        ax.set_ylabel("z [um]")
        if show:
            self.show()
        return (fig, ax, surf)

    def plot_rs_density(
        self,
        rs_density,
        title="Gestosc energii RS |F|^2",
        cmap="viridis",
        show=True,
        ax=None,
        colorbar=True,
    ):
        rs_sq = np.squeeze(rs_density)
        use_tight_layout = ax is None
        fig, ax = self._get_figure_and_axis(ax=ax, figsize=(8, 6))
        cp = ax.pcolormesh(self.X_um, self.Z_um, rs_sq, cmap=cmap, shading="auto")
        if colorbar:
            fig.colorbar(cp, ax=ax, label="Gestosc energii RS |F|^2 [J/m^3]")
        ax.set_title(title)
        ax.set_xlabel("x [um]")
        ax.set_ylabel("z [um]")
        if show:
            self.show()
        return (fig, ax, cp)

    def plot_spin_density(
        self,
        spin_z,
        title="Gestosc Spinowego Momentu Pedu (SAM)",
        show=True,
        ax=None,
        colorbar=True,
    ):
        spin_z_sq = np.squeeze(spin_z)
        use_tight_layout = ax is None
        fig, ax = self._get_figure_and_axis(ax=ax, figsize=(8, 6))
        vmax = np.max(np.abs(spin_z_sq)) if np.max(np.abs(spin_z_sq)) > 1e-18 else 1.0
        cp = ax.pcolormesh(
            self.X_um,
            self.Z_um,
            spin_z_sq,
            cmap="PuOr",
            vmin=-vmax,
            vmax=vmax,
            shading="auto",
        )
        if colorbar:
            fig.colorbar(cp, ax=ax, label="Gestosc spinu S_z [J*s/m^3]")
        ax.set_title(title)
        ax.set_xlabel("x [um]")
        ax.set_ylabel("z [um]")
        if show:
            self.show()
        return (fig, ax, cp)

    def plot_poincare_sphere(
        self,
        S1,
        S2,
        S3,
        sample_step=1,
        title="Trajektoria stanu polaryzacji na Sferze Poincarego",
        show=True,
        ax=None,
        colorbar=True,
    ):
        S1_f = np.squeeze(S1).flatten()[::sample_step]
        S2_f = np.squeeze(S2).flatten()[::sample_step]
        S3_f = np.squeeze(S3).flatten()[::sample_step]
        S_norm = np.sqrt(S1_f**2 + S2_f**2 + S3_f**2)
        S_norm[S_norm == 0] = 1.0
        s1, s2, s3 = (S1_f / S_norm, S2_f / S_norm, S3_f / S_norm)
        use_tight_layout = ax is None
        fig, ax = self._get_figure_and_axis(ax=ax, figsize=(9, 8), projection="3d")
        u = np.linspace(0, 2 * np.pi, 50)
        v = np.linspace(0, np.pi, 50)
        xs = np.outer(np.cos(u), np.sin(v))
        ys = np.outer(np.sin(u), np.sin(v))
        zs = np.outer(np.ones(np.size(u)), np.cos(v))
        ax.plot_surface(xs, ys, zs, color="gray", alpha=0.15, edgecolor="none")
        ax.plot([-1, 1], [0, 0], [0, 0], "k--", alpha=0.5)
        ax.plot([0, 0], [-1, 1], [0, 0], "k--", alpha=0.5)
        ax.plot([0, 0], [0, 0], [-1, 1], "k--", alpha=0.5)
        scatter = ax.scatter(
            s1, s2, s3, c=np.arange(len(s1)), cmap="jet", s=25, alpha=0.8
        )
        if colorbar:
            fig.colorbar(scatter, ax=ax, label="Indeks wezla przestrzennego", shrink=0.6)
        ax.set_xlabel("S1 (H / V)")
        ax.set_ylabel("S2 (+45 / -45)")
        ax.set_zlabel("S3 (RCP / LCP)")
        ax.set_title(title)
        ax.set_box_aspect([1, 1, 1])
        if show:
            self.show()
        return (fig, ax, scatter)

    def plot_3d_polarization_ellipses(self, Ex_grid, Ey_grid, Ez_grid, k_vec, step=6, scale=0.8, ax=None, show=True):
        """
        Rysuje 3D elipsy polaryzacji z zaznaczonymi strzałkami rotacji (LCP vs RCP).
        """
        if ax is None:
            fig = plt.figure(figsize=(10, 8))
            ax = fig.add_subplot(111, projection='3d')

        num_t = 60
        t_phase = np.linspace(0, 2 * np.pi, num_t)

        X_sub = self.X_um[::step, ::step]
        Z_sub = self.Z_um[::step, ::step]
        Ex_sub = Ex_grid[::step, ::step]
        Ey_sub = Ey_grid[::step, ::step]
        Ez_sub = Ez_grid[::step, ::step]

        for i in range(X_sub.shape[0]):
            for j in range(X_sub.shape[1]):
                x0, z0 = X_sub[i, j], Z_sub[i, j]
                ex, ey, ez = Ex_sub[i, j], Ey_sub[i, j], Ez_sub[i, j]

                if np.abs(ex) + np.abs(ey) + np.abs(ez) < 1e-12:
                    continue

                # Trajektoria czasowa E(t)
                E_t = np.real(np.array([ex, ey, ez])[:, None] * np.exp(-1j * t_phase))
                
                # Wyznaczenie ręczności (LCP / RCP) na podstawie iloczynu skalarnego k z wektorem obrotu
                v_rot = np.cross(E_t[:, 0], E_t[:, num_t // 4])
                chirality = np.dot(k_vec, v_rot)
                color = "crimson" if chirality > 0 else "deepskyblue"
                label_type = "RCP" if chirality > 0 else "LCP"

                # Trajektoria elipsy
                ellipse_x = x0 + scale * E_t[0, :]
                ellipse_y = scale * E_t[1, :]
                ellipse_z = z0 + scale * E_t[2, :]

                ax.plot(ellipse_x, ellipse_y, ellipse_z, color=color, alpha=0.8, linewidth=1.2)

                # Strzałka pokazująca kierunek obrotu pola
                arrow_idx = num_t // 8
                p_start = np.array([ellipse_x[arrow_idx], ellipse_y[arrow_idx], ellipse_z[arrow_idx]])
                p_dir = np.array([
                    ellipse_x[arrow_idx + 1] - ellipse_x[arrow_idx],
                    ellipse_y[arrow_idx + 1] - ellipse_y[arrow_idx],
                    ellipse_z[arrow_idx + 1] - ellipse_z[arrow_idx]
                ])
                ax.quiver(p_start[0], p_start[1], p_start[2],
                          p_dir[0], p_dir[1], p_dir[2],
                          color=color, arrow_length_ratio=0.4, linewidth=1.5)

        ax.set_xlabel("x [um]")
        ax.set_ylabel("y [um]")
        ax.set_zlabel("z [um]")
        ax.set_title("Trójwymiarowe Elipsy Polaryzacji (Czerwony: RCP, Niebieski: LCP)")
        if show:
            plt.show()

    def plot_poincare_patch_grid(self, S1, S2, S3, ax=None, show=True):
        """
        Rzutuje małe czworokątne oczka siatki (A, B, C, D) na Sferę Poincarégo.
        """
        if ax is None:
            fig = plt.figure(figsize=(9, 8))
            ax = fig.add_subplot(111, projection='3d')

        # Rysowanie tła Sfery Poincarégo
        u = np.linspace(0, 2 * np.pi, 30)
        v = np.linspace(0, np.pi, 30)
        xs = np.outer(np.cos(u), np.sin(v))
        ys = np.outer(np.sin(u), np.sin(v))
        zs = np.outer(np.ones(np.size(u)), np.cos(v))
        ax.plot_surface(xs, ys, zs, color="gray", alpha=0.1, edgecolor="none")

        # Normalizacja wektorów Stokesa do sfery jednostkowej S^2
        S_norm = np.sqrt(S1**2 + S2**2 + S3**2)
        S_norm[S_norm == 0] = 1.0
        s1, s2, s3 = S1 / S_norm, S2 / S_norm, S3 / S_norm

        rows, cols = s1.shape
        polygons = []
        colors = []

        # Tworzenie czworokątnych płatów A, B, C, D
        for r in range(rows - 1):
            for c in range(cols - 1):
                A = [s1[r, c], s2[r, c], s3[r, c]]
                B = [s1[r+1, c], s2[r+1, c], s3[r+1, c]]
                C = [s1[r+1, c+1], s2[r+1, c+1], s3[r+1, c+1]]
                D = [s1[r, c+1], s2[r, c+1], s3[r, c+1]]

                polygons.append([A, B, C, D])
                # Kolorowanie płata w zależności od średniego S3 (skręcalności)
                avg_s3 = (s3[r, c] + s3[r+1, c] + s3[r+1, c+1] + s3[r, c+1]) / 4.0
                colors.append(plt.cm.coolwarm((avg_s3 + 1.0) / 2.0))

        collection = Poly3DCollection(polygons, facecolors=colors, edgecolors='black', linewidths=0.3, alpha=0.7)
        ax.add_collection3d(collection)

        ax.set_xlim([-1, 1])
        ax.set_ylim([-1, 1])
        ax.set_zlim([-1, 1])
        ax.set_xlabel("S1 (H/V)")
        ax.set_ylabel("S2 (+45/-45)")
        ax.set_zlabel("S3 (LCP/RCP)")
        ax.set_title("Rzut siatki przestrzennej (płaty ABCD) na Sferę Poincarégo")
        if show:
            plt.show()
