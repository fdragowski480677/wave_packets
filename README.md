# Electromagnetic Wave Packet Simulator

A Python-based interactive simulator for 3D vector electromagnetic wave packets, designed for exploring the physics of polarization, interference, energy flow, and spin angular momentum of light.

---

## Features

- **Gaussian wave packet** propagation with a full 3D vector field model
- **Interference patterns** from two non-collinear plane waves
- **Circular polarization** (RCP / LCP) superposition and texture mapping
- **Stokes parameters** (S0, S1, S2, S3) spatial mapping
- **Poincaré sphere** visualization of local polarization states
- **Poynting vector** energy flow streamlines
- **Riemann–Silberstein vector** energy density |F|²
- **Spin Angular Momentum (SAM)** density of the optical field
- **Interactive sliders** for real-time parameter exploration (time, beam angle, pulse width, amplitude, phase)

---

## Requirements

```
Python >= 3.9
numpy
scipy
matplotlib
```

Install dependencies:
```bash
pip install numpy scipy matplotlib
```

---

## Project Structure

```
wave_packets/
├── main.py                     # Entry point – interactive console menu
├── constants.py                # Physical constants (ε₀, μ₀, c, k₀, ω₀)
├── wavepacket.py               # PlaneWavePacket – core wave packet class
├── polarization.py             # Polarization vectors & Stokes parameters
├── interference.py             # Linear superposition of wave packets
├── analysis.py                 # SpaceTimeGrid – spatial grid generation
├── poynting.py                 # Poynting vector, energy density, intensity
├── riemann_silberstein.py      # RS vector, spin density, helicity
├── visualization.py            # WaveVisualizer – all matplotlib plot methods
└── examples/
    ├── single_packet.py        # Analysis 1 & 2: Single Gaussian packet
    ├── gaussian_packet.py      # Analysis 3:     Time evolution of packet
    ├── two_plane_waves.py      # Analysis 4 & 5: Two-wave interference fringes
    ├── rcp_lcp_parallel.py     # Analysis 6:     Collinear RCP + LCP superposition
    ├── polarization_texture.py # Analysis 7:     Stokes maps & Poincaré sphere
    ├── rcp_lcp_crossing.py     # Analysis 8:     Non-collinear RCP + LCP crossing
    ├── energy_flow.py          # Analysis 9 &10: Poynting flow & RS energy density
    └── advanced_effects.py     # Advanced:       RS + Poynting streamlines + SAM + Poincaré sphere
```

---

## Running the Simulator

```bash
cd wave_packets
python main.py
```

Select an analysis from the menu (0–8, or A to run all):

```
============================================================
  ELECTROMAGNETIC WAVE PACKET SIMULATOR (3D VECTOR FIELD)
============================================================
  [1] Analysis 1 & 2 : Single Gaussian packet (wavefront + 3D profile)
  [2] Analysis 3     : Gaussian packet time evolution
  [3] Analysis 4 & 5 : Interference fringes (non-collinear waves)
  [4] Analysis 6     : Collinear RCP + LCP superposition
  [5] Analysis 7     : Stokes parameter mapping (S0, S1, S2, S3)
  [6] Analysis 8     : Non-collinear RCP + LCP crossing
  [7] Analysis 9 &10 : Poynting energy flow & RS energy density
  [8] Advanced       : Poincaré sphere, SAM, Poynting streamlines
  [A] Run ALL analyses sequentially
  [0] Exit
============================================================
```

---

## Physics Overview

### Wave Packet Model

Each packet is a **Gaussian-modulated plane wave**:

```
E(r,t) = A · G(r,t) · exp(i(k·r − ωt + φ)) · ê_pol
B(r,t) = (k̂ × E) / c
```

where:
- `G(r,t)` — 3D Gaussian envelope (transverse × longitudinal)
- `ω = c|k|` — angular frequency from dispersion relation in vacuum
- `ê_pol` — complex polarization vector (supports linear, circular, elliptic)

### Stokes Parameters

| Parameter | Formula | Physical meaning |
|-----------|---------|-----------------|
| S0 | `\|Ex\|² + \|Ey\|²` | Total intensity |
| S1 | `\|Ex\|² - \|Ey\|²` | Linear H/V asymmetry |
| S2 | `2·Re(Ex·Ey*)` | Linear ±45° asymmetry |
| S3 | `2·Im(Ex·Ey*)` | Circular polarization (LCP > 0, RCP < 0) |

### Riemann–Silberstein Vector

```
F = √(ε₀/2)·E + i·√(1/(2μ₀))·B
```

- `|F|²` = electromagnetic energy density [J/m³]
- `Im(F* × F)/ω` = spin angular momentum density

---

## Key Parameters

| Parameter | Symbol | Typical range | Effect |
|-----------|--------|--------------|--------|
| Time | t | −50 ... 100 fs | Moves the packet / evolves fringes |
| Beam angle | θ | 0 ... 90° | Controls fringe period: Λ = λ/(2·sin θ) |
| Transverse width | σ | 0.5 ... 20 μm | Beam waist radius |
| Pulse duration | τ | 1 ... 50 fs | Longitudinal packet length = c·τ |
| Amplitude | A₁, A₂ | 0 ... 3 | Relative intensities of the two beams |
| Phase | φ₁, φ₂ | 0 ... 360° | Phase shift of each beam |
| Freq. ratio | ω₂/ω₁ | 0.5 ... 2 | Non-degenerate frequency crossing |

---

## Reference Wavelength

All simulations use **λ₀ = 632.8 nm** (Helium-Neon laser) as the reference wavelength, giving:

```
k₀ = 2π / λ₀ ≈ 9.93 × 10⁶ m⁻¹
ω₀ = c · k₀  ≈ 2.98 × 10¹⁵ rad/s
```

---

## License

MIT License – free to use for academic and educational purposes.
