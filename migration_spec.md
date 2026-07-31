# Electromagnetic Wave Packet Simulator Migration

## Goal

Perform an isomorphic architectural migration of the project.

The goal is modernization without changing any physics,
mathematics or numerical behaviour.

---

# Phase 1 - Environment

Create modern Python project structure.

Requirements:

- use pyproject.toml
- target Python 3.13
- use uv workflow

Dependencies:

- numpy
- scipy
- matplotlib

Development tools:

- pytest
- ipykernel


---

# Phase 2 - Core Library Extraction

Create:

src/wave_packets/


Move reusable physics modules.

Required modules:

constants.py
wavepacket.py
polarization.py
interference.py
analysis.py
poynting.py
riemann_silberstein.py
visualization.py


Preserve:

- physical constants
- equations
- numerical behaviour
- class interfaces


Important constants:

LAMBDA0 = 6.328e-07


Required classes:

SpaceTimeGrid
Interference
Polarization
Poynting
RiemannSilberstein


---

# Phase 3 - Interactive Workflow

Replace:

examples/

with:

notebooks/


Create:

01_single_packet.py
02_gaussian_evolution.py
03_interference_fringes.py
04_collinear_rcp_lcp.py
05_polarization_texture.py
06_noncollinear_rcp_lcp.py
07_energy_flow.py
08_advanced_effects.py


Scripts must use VS Code interactive cells:

# %%

Remove:

- matplotlib Slider
- on_changed callbacks
- GUI state management


Replace with:

explicit parameter cells.


---

# Phase 4 - Cleanup

main.py becomes obsolete.

Do not delete immediately.

First:

rename to:

legacy_main.py


Delete only after validation.


---

# Validation

Verify:

- package imports
- constants unchanged
- simulations run
- imports use package structure
- no sys.path hacks

Check:

lambda0 = 632.8 nm

Verify interference fringe equation:

Lambda = lambda0 / (2*sin(theta))


Verify Riemann-Silberstein calculations visually match previous behaviour.


---

# Migration Philosophy

This is NOT a rewrite.

This is an isomorphic migration.

Move first.
Refactor second.
Improve only when behaviour is preserved.