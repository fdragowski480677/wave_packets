# Electromagnetic Wave Packet Simulator

A Python-based interactive simulator for 3D vector electromagnetic wave packets, designed for exploring the physics of polarization, interference, energy flow, and spin angular momentum of light.

---

## Features

- **Gaussian wave packet** propagation with a full 3D vector field model
- **Interference patterns** from two non-collinear plane waves
- **Circular polarization** (RCP / LCP) superposition and texture mapping
- **Stokes parameters** (S0, S1, S2, S3) spatial mapping
- **Poincaré sphere** visualization of local polarization states, including spatial grid projections (patch mapping)
- **3D Polarization Ellipses**: Visualizing the time-evolution of the E-vector in 3D with direction arrows for RCP/LCP
- **Poynting vector** energy flow streamlines
- **Riemann–Silberstein vector** energy density |F|²
- **Spin Angular Momentum (SAM)** density of the optical field
- **Vector bundle rotation**: Rotating the entire spatial field around a selected local vector
- **Interactive sliders** for real-time parameter exploration (time, beam angle, pulse width, amplitude, phase)

---

## Requirements

```
Python >= 3.13
numpy
scipy
matplotlib
ipywidgets
ipython
```

Install dependencies using `uv`:
```bash
uv sync
```

---

## Project Structure

```
wave_packets/
├── pyproject.toml              # Project configuration (uv)
├── src/
│   └── wave_packets/
│       ├── constants.py        # Pillar 1: Physical constants (ε₀, μ₀, c, k₀, ω₀)
│       ├── wavepacket.py       # Pillar 2: Wave packet generators & SpaceTimeGrid
│       ├── physics/            # Pillar 3: Physics analysis
│       │   ├── poynting.py     # Poynting vector & energy density
│       │   └── rs_vector.py    # Riemann–Silberstein vectors
│       └── visualization.py    # Pillar 3: Non-blocking interactive visualizer
└── examples/                    # Pillar 4: Interactive Notebook scripts (# %%)
    └── single_gaussian.py      # Example: Single Gaussian packet analysis
```

---

## Running the Simulator

This project is designed for use within **VS Code** as interactive Python scripts.

1. Open any script in the `examples/` directory.
2. Run individual cells using the **"Run Cell"** button (provided by the `# %%` markers).
3. Use the interactive sliders to manipulate physics parameters in real-time.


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
