import numpy as np
from wave_packets.constants import K0
from wave_packets.wavepacket import PlaneWavePacket
from wave_packets.polarization import Polarization
from wave_packets.interference import Interference
from wave_packets.physics.poynting import Poynting

class MathUtils:

    @staticmethod
    def normalized(vec):
        vec_arr = np.asarray(vec, dtype=float)
        vec_norm = np.linalg.norm(vec_arr)
        if vec_norm == 0:
            raise ValueError("Wektor nie może być zerowy.")
        return vec_arr / vec_norm


    @staticmethod
    def plane_basis_from_normal(normal):
        normal_hat = MathUtils.normalized(normal)
        reference = np.array([0.0, 0.0, 1.0]) if np.abs(normal_hat[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
        basis_u = np.cross(normal_hat, reference)
        basis_u /= np.linalg.norm(basis_u)
        basis_v = np.cross(normal_hat, basis_u)
        basis_v /= np.linalg.norm(basis_v)
        return basis_u, basis_v, normal_hat


    @staticmethod
    def normal_from_angles(phi_deg, ksi_deg):
        phi = np.deg2rad(phi_deg)
        ksi = np.deg2rad(ksi_deg)
        return np.array([
            np.sin(ksi) * np.cos(phi),
            np.sin(ksi) * np.sin(phi),
            np.cos(ksi),
        ])


    @staticmethod
    def make_plane_grid(origin, basis_u, basis_v, half_width_um=4.0, size=72):
        axis = np.linspace(-half_width_um * 1e-6, half_width_um * 1e-6, size)
        U, V = np.meshgrid(axis, axis, indexing="ij")
        origin_arr = np.asarray(origin, dtype=float).reshape(3, 1, 1)
        basis_u_arr = np.asarray(basis_u, dtype=float).reshape(3, 1, 1)
        basis_v_arr = np.asarray(basis_v, dtype=float).reshape(3, 1, 1)
        r = origin_arr + basis_u_arr * U + basis_v_arr * V
        return r, U * 1e6, V * 1e6


    @staticmethod
    def build_interference(theta_deg, sigma_um, tau_fs, phase1_deg, phase2_deg, amp1=1.0, amp2=1.0):
        theta = np.deg2rad(theta_deg)
        sigma_m = sigma_um * 1e-06
        tau_s = tau_fs * 1e-15
        k1 = K0 * np.array([np.sin(theta), 0.0, np.cos(theta)])
        k2 = K0 * np.array([-np.sin(theta), 0.0, np.cos(theta)])
        packet1 = PlaneWavePacket(
            k1,
            Polarization.RCP(k1),
            amplitude=amp1,
            phase=np.deg2rad(phase1_deg),
            sigma=sigma_m,
            tau=tau_s,
        )
        packet2 = PlaneWavePacket(
            k2,
            Polarization.LCP(k2),
            amplitude=amp2,
            phase=np.deg2rad(phase2_deg),
            sigma=sigma_m,
            tau=tau_s,
        )
        return Interference([packet1, packet2])


    @staticmethod
    def plane_intensity(interference, r, t_s):
        E, B, _ = interference.field(r, t=t_s)
        return Poynting.intensity(E, B)


    @staticmethod
    def plot_plane(ax, u_um, v_um, intensity, title, xlabel, ylabel, cmap="inferno"):
        ax.clear()
        image = ax.pcolormesh(u_um, v_um, np.squeeze(intensity), cmap=cmap, shading="auto")
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_aspect("equal")
        return image

    @staticmethod
    def rotate_stokes_vectors(vectors, axis, angle_deg):
        axis = np.asarray(axis, dtype=float)
        norm = np.linalg.norm(axis)
        if norm == 0:
            return vectors
        axis = axis / norm
        rad = np.radians(angle_deg)
        
        cos_a, sin_a = np.cos(rad), np.sin(rad)
        dot_prod = np.dot(vectors, axis)[:, None]
        cross_prod = np.cross(axis, vectors)
        
        return vectors * cos_a + cross_prod * sin_a + axis * dot_prod * (1 - cos_a)
