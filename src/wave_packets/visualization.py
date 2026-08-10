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
