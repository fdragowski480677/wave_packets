import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np

def plot_intensity(X, Z, intensity, title="Rozkład Natężenia I(x,z)"):
    # Rysuje mapę cieplną 2D natężenia pola (np. prążki interferencyjne).
    X, Z, intensity = np.squeeze(X), np.squeeze(Z), np.squeeze(intensity)
    plt.figure(figsize=(8, 6))
    cp = plt.pcolormesh(X * 1e6, Z * 1e6, intensity, cmap='inferno', shading='auto')
    plt.colorbar(cp, label='Natężenie [W/m^2]')
    plt.title(title)
    plt.xlabel('x [μm]')
    plt.ylabel('z [μm]')
    plt.tight_layout()
    plt.show()

def plot_phase(X, Z, E_field_component, title="Faza fali"):
    # Rysuje mapę fazy 2D dla wybranej składowej pola.
    X, Z = np.squeeze(X), np.squeeze(Z)
    phase = np.angle(np.squeeze(E_field_component))
    plt.figure(figsize=(8, 6))
    cp = plt.pcolormesh(X * 1e6, Z * 1e6, phase, cmap='twilight', shading='auto')
    plt.colorbar(cp, label='Faza [rad]')
    plt.title(title)
    plt.xlabel('x [μm]')
    plt.ylabel('z [μm]')
    plt.tight_layout()
    plt.show()

def plot_poynting(X, Z, Sx, Sz, intensity=None, title="Przepływ energii (Wektor Poyntinga)"):
    # Rysuje linie prądu (streamplot) uśrednionego wektora Poyntinga w przekroju 2D.
    X, Z, Sx, Sz = np.squeeze(X), np.squeeze(Z), np.squeeze(Sx), np.squeeze(Sz)

    # Automatyczna adaptacja siatki do wymagań plt.streamplot
    if X.ndim == 2:
        # Sprawdzamy czy siatka była tworzona z indexing='ij' czy 'xy'
        if X[0, 0] != X[0, 1]:  # indexing='xy' (shape: Nz, Nx)
            x_1d = X[0, :] * 1e6
            z_1d = Z[:, 0] * 1e6
            U, V = Sx, Sz
            I_plot = intensity
        else:                   # indexing='ij' (shape: Nx, Nz)
            x_1d = X[:, 0] * 1e6
            z_1d = Z[0, :] * 1e6
            U, V = Sx.T, Sz.T
            I_plot = intensity.T if intensity is not None else None
    else:
        x_1d = X * 1e6
        z_1d = Z * 1e6
        U, V = Sx, Sz
        I_plot = intensity

    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Tło z natężeniem
    if I_plot is not None:
        ax.pcolormesh(x_1d, z_1d, I_plot, cmap='Greys_r', alpha=0.4, shading='auto')
        
    # Linie pola wektora Poyntinga
    ax.streamplot(x_1d, z_1d, U, V, color='cyan', density=1.4, linewidth=1, arrowsize=1.2)
    
    ax.set_title(title)
    ax.set_xlabel('x [μm]')
    ax.set_ylabel('z [μm]')
    plt.tight_layout()
    
    if plt.show:
        plt.show()
    return fig, ax

def plot_polarization_map(X, Z, E_x, E_y, step=5, title="Mapa lokalnej polaryzacji"):
    """
    Wizualizacja parametryczna - rysuje lokalne elipsy polaryzacji.
    (Wersja uproszczona rysująca trajektorie pola E w czasie na płaszczyźnie XY 
    dla wybranych punktów siatki)
    """
    X, Z, E_x, E_y = np.squeeze(X), np.squeeze(Z), np.squeeze(E_x), np.squeeze(E_y)
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Tworzymy wektor czasu na jeden okres
    t_vals = np.linspace(0, 2*np.pi, 50)

    # 1. Przeliczamy siatkę na mikrometry
    X_um = X * 1e6
    Z_um = Z * 1e6
    
    # 2. Obliczamy krok siatki bezpośrednio w mikrometrach [um]
    dx_um = X_um[1, 0] - X_um[0, 0] if X_um.shape[0] > 1 else 0.1

    for i in range(0, X_um.shape[0], step):
        for j in range(0, X_um.shape[1], step):
            ex, ey = E_x[i, j], E_y[i, j]
            
            # Parametryczne równanie elipsy
            Ex_t = np.real(ex * np.exp(-1j * t_vals))
            Ey_t = np.real(ey * np.exp(-1j * t_vals))

            max_amp = max(np.abs(ex), np.abs(ey)) + 1e-15
            
            # Przesunięcie i skalowanie elips na wykresie
            scale = 0.4 * dx_um * step / max_amp
            x_pos = X_um[i, j] + Ex_t * scale
            y_pos = Z_um[i, j] + Ey_t * scale
            
            ax.plot(x_pos, y_pos, 'r-', lw=0.8)
            
    ax.set_title(title)
    ax.set_xlabel('x [μm]')
    ax.set_ylabel('z [μm]')
    ax.grid(True, linestyle='--', alpha=0.5)
    if plt.show:
        plt.show()
    return fig, ax

def plot_stokes_maps(X, Z, S0, S1, S2, S3, cmap='seismic', show=True):
    X, Z = np.squeeze(X), np.squeeze(Z)
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))

    # Wyczyszczenie szumu numerycznego poniżej 1e-12
    S3_clean = np.where(np.abs(S3) < 1e-12, 0.0, S3)

    stokes = [S0, S1, S2, S3]

    titles = ["S0 (Natężenie)", "S1 (Polaryzacja H/V)", "S2 (Polaryzacja +45/-45)", "S3 (Polaryzacja kołowa)"]

    for ax, S, t in zip(axes.flat, stokes, titles):
        S_sq = np.squeeze(S)
        # Dla S1, S2, S3 ustawiamy symetryczną skalę wokół 0
        vmax = np.max(np.abs(S_sq)) if np.max(np.abs(S_sq)) > 1e-12 else 1.0
        vmin = -vmax if t != "S0 (Natężenie)" else np.min(S_sq)

        im = ax.pcolormesh(X * 1e6, Z * 1e6, S_sq, cmap=cmap, vmin=vmin, vmax=vmax,shading='auto')
        fig.colorbar(im, ax=ax)

        ax.set_title(t)
        ax.set_xlabel('x [μm]')
        ax.set_ylabel('z [μm]')

    plt.tight_layout()
    if plt.show:
        plt.show()
    return fig, plt.axes

def plot_3d_surface(X, Z, data, title="Wykres 3D Natężenia"):
    X, Z, data = np.squeeze(X), np.squeeze(Z), np.squeeze(data)
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')
    surf = ax.plot_surface(X * 1e6, Z * 1e6, data, cmap='inferno', edgecolor='none')

    fig.colorbar(surf, ax=ax, label='Wartość')

    ax.set_title(title)
    ax.set_xlabel('x [μm]')
    ax.set_ylabel('z [μm]')
    plt.tight_layout()
    plt.show()

def plot_rs_density(X, Z, rs_density, title="Gęstość energii RS |F|^2", cmap='viridis', show=True):
    X, Z, rs_density = np.squeeze(X), np.squeeze(Z), np.squeeze(rs_density)
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Skalujemy siatkę do mikrometrów [um]
    cp = ax.pcolormesh(X * 1e6, Z * 1e6, rs_density, cmap=cmap, shading='auto')
    fig.colorbar(cp, ax=ax, label='Gęstość energii RS |F|^2 [J/m^3]')
    
    ax.set_title(title)
    ax.set_xlabel('x [μm]')
    ax.set_ylabel('z [μm]')
    plt.tight_layout()
    
    if show:
        plt.show()
    return fig, ax

def plot_poincare_sphere(S1, S2, S3, sample_step=1, title="Trajektoria stanu polaryzacji na Sferze Poincarégo"):
    """
    Rysuje trójwymiarową Sferę Poincarégo oraz trajektorię stanów polaryzacji 
    pobranych z profilu przestrzennego (np. wzdłuż osi X).
    """
    S1_f = np.squeeze(S1).flatten()[::sample_step]
    S2_f = np.squeeze(S2).flatten()[::sample_step]
    S3_f = np.squeeze(S3).flatten()[::sample_step]

    # Normalizacja do sfery jednostkowej
    S_norm = np.sqrt(S1_f**2 + S2_f**2 + S3_f**2)
    S_norm[S_norm == 0] = 1.0
    s1, s2, s3 = S1_f / S_norm, S2_f / S_norm, S3_f / S_norm

    fig = plt.figure(figsize=(9, 8))
    ax = fig.add_subplot(111, projection='3d')

    # Rysowanie półprzezroczystej sfery
    u = np.linspace(0, 2 * np.pi, 50)
    v = np.linspace(0, np.pi, 50)
    xs = np.outer(np.cos(u), np.sin(v))
    ys = np.outer(np.sin(u), np.sin(v))
    zs = np.outer(np.ones(np.size(u)), np.cos(v))
    ax.plot_surface(xs, ys, zs, color='gray', alpha=0.15, edgecolor='none')

    # Osie główne S1, S2, S3
    ax.plot([-1, 1], [0, 0], [0, 0], 'k--', alpha=0.5)
    ax.plot([0, 0], [-1, 1], [0, 0], 'k--', alpha=0.5)
    ax.plot([0, 0], [0, 0], [-1, 1], 'k--', alpha=0.5)

    # Punkty trajektorii na sferze
    scatter = ax.scatter(s1, s2, s3, c=np.arange(len(s1)), cmap='jet', s=25, alpha=0.8)
    fig.colorbar(scatter, ax=ax, label='Indeks węzła przestrzennego', shrink=0.6)

    ax.set_xlabel('S1 (H / V)')
    ax.set_ylabel('S2 (+45 / -45)')
    ax.set_zlabel('S3 (RCP / LCP)')
    ax.set_title(title)
    
    # Ustawienie równomiernych proporcji osi
    ax.set_box_aspect([1, 1, 1])
    plt.tight_layout()
    plt.show()


def plot_energy_backflow(X, Z, Sz, title="Obszary Przepływu Wstecznego Energii (Sz < 0)"):
    """
    Rysuje mapę wyróżniającą obszary, w których podłużna składowa wektora Poyntinga 
    jest ujemna (cofanie się energii).
    """
    X, Z, Sz = np.squeeze(X), np.squeeze(Z), np.squeeze(Sz)
    fig, ax = plt.subplots(figsize=(8, 6))

    # Maska dla ujemnych wartości Sz
    backflow_mask = np.where(Sz < 0, Sz, 0.0)

    cp = ax.pcolormesh(X * 1e6, Z * 1e6, backflow_mask, cmap='coolwarm', shading='auto')
    fig.colorbar(cp, ax=ax, label='Ujemna składowa Sz [W/m^2]')

    ax.set_title(title)
    ax.set_xlabel('x [μm]')
    ax.set_ylabel('z [μm]')
    plt.tight_layout()
    plt.show()


def plot_spin_density(X, Z, spin_z, title="Gęstość Spinowego Momentu Pędu (SAM)"):
    """
    Rysuje rozkład przestrzenny składowej z gęstości spinu optycznego.
    """
    X, Z, spin_z = np.squeeze(X), np.squeeze(Z), np.squeeze(spin_z)
    fig, ax = plt.subplots(figsize=(8, 6))

    vmax = np.max(np.abs(spin_z)) if np.max(np.abs(spin_z)) > 1e-18 else 1.0
    cp = ax.pcolormesh(X * 1e6, Z * 1e6, spin_z, cmap='PuOr', vmin=-vmax, vmax=vmax, shading='auto')
    fig.colorbar(cp, ax=ax, label='Gęstość spinu S_z [J·s/m^3]')

    ax.set_title(title)
    ax.set_xlabel('x [μm]')
    ax.set_ylabel('z [μm]')
    plt.tight_layout()
    plt.show()