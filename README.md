# Thermal Physics Solver

This folder contains `热物理.py`, which:

- builds a tri-diagonal linear system from
  - `alpha = (k * Ai) / (dx ** 2) - (k * dAi_dx) / (2 * dx)`
  - `beta  = -2 * (k * Ai) / (dx ** 2) - h * P`
  - `gamma = (k * Ai) / (dx ** 2) + (k * dAi_dx) / (2 * dx)`
- sets `b` as constant `-125`
- solves `Ax=b` with both Gaussian elimination and LU decomposition
- visualizes both solutions over physical length `x in [0, L]`

Run:

```bash
python 热物理.py
```
