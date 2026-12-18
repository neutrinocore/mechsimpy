# MechSimPy

A lightweight Python toolkit for **spur-gear kinematics** and **introductory finite-element
analysis** of beams and brackets. Written for teaching, homework checks and quick design
estimates. The code is small enough to read end to end, and every result is tested against
closed-form solutions.

- **Kinematics**: standard involute spur-gear geometry, center distance, contact ratio,
  undercut check, gear ratio, output speed and torque with mesh efficiency, pitch-line velocity,
  and a compound gear-train solver.
- **FEA**: a 1-D Euler–Bernoulli beam (fixed, pinned and roller supports, point loads, moments,
  uniform loads) and a 2-D plane-stress Q4 continuum. Both report deflection, bending moment,
  bending and von Mises stress, reactions, factor of safety and mesh convergence.
- **Meshing**: structured beam and rectangle meshes, with CSV and legacy-VTK export for
  ParaView.
- **Solvers**: sparse direct solve, and a Jacobi-preconditioned Conjugate Gradient with residual
  history.

Documentation and interactive demos are at
**https://neutrinocore.github.io/mechsimpy/**. The source for that site is `docs/index.html`.

## Installation

Requires Python ≥ 3.10.

```bash
git clone https://github.com/neutrinocore/mechsimpy.git
cd mechsimpy
python -m venv .venv
# Windows:  .venv\Scripts\activate      macOS/Linux:  source .venv/bin/activate
pip install -e ".[dev]"        # numpy, scipy, + matplotlib & pytest for examples/tests
```

The core library needs only `numpy` and `scipy`. Install `pip install -e ".[plot]"` if you want
matplotlib without pytest.

## Quickstart

### Gear train

```python
from mechsimpy import GearTrain, SpurGear, contact_ratio

train = GearTrain.from_teeth([(18, 54), (20, 50), (22, 66)],
                             module=[2.0, 2.5, 3.0], efficiency=0.98)
res = train.solve(input_rpm=1750, input_torque=12.0)
print(res.summary())
# overall ratio 22.5:1, output 77.78 rpm, 254.1 N m, efficiency 94.12 %

pinion, gear = SpurGear(18, 2.0), SpurGear(54, 2.0)
print(pinion.has_undercut(), contact_ratio(pinion, gear))   # False 1.649...
```

### Cantilever beam (Aluminum 6061-T6)

```python
from mechsimpy import BeamModel, ALUMINUM_6061_T6, RectangularSection

beam = BeamModel(0.5, ALUMINUM_6061_T6, RectangularSection(0.025, 0.05), n_elements=20)
res = beam.add_support(0.0, "fixed").add_point_load(0.5, force=-2000.0).solve()
print(res.tip_deflection)        # -0.0046444 m  ==  -P L^3 / 3 E I
print(res.max_bending_stress)    # 9.6e7 Pa      ==   P L c / I
print(res.factor_of_safety)      # 2.87 against 276 MPa yield
```

### 2-D plane stress and mesh convergence

```python
from mechsimpy import PlaneStressModel, mesh_convergence, ALUMINUM_6061_T6 as AL

study = mesh_convergence(
    lambda n: PlaneStressModel.cantilever(0.5, 0.05, 0.025, AL, nx=n, ny=n // 10, tip_force=-2000),
    sizes=[10, 20, 40, 80], quantity=lambda r: r.tip_deflection)
print(study.table(label="tip [mm]", scale=1e3))
```

## Examples

```bash
python examples/gear_train_demo.py        # ratios, torques, efficiency + plot
python examples/cantilever_fea_demo.py    # 1-D & 2-D FEA, convergence, PNG/CSV/VTK output
```

Output files are written to `examples/output/`, which git ignores. Pass `--show` to open the
plot window.

## Tests

```bash
pytest
```

The suite checks the code against analytical results: tip deflection `δ = FL³/3EI`, the
uniformly loaded cantilever `qL⁴/8EI`, the simply supported `PL³/48EI` and `5qL⁴/384EI` cases,
fixed–fixed `PL³/192EI`, exact gear ratios, power conservation, contact ratio and undercut
limits, the Q4 patch test, and the 2-D model's convergence toward beam theory. The docstring
examples run as tests too.

## Project layout

```
src/mechsimpy/
  kinematics.py   gears, meshes, compound trains
  fem.py          BeamModel, PlaneStressModel, materials, sections, mesh_convergence
  mesh.py         beam_mesh, rectangle_mesh, export_csv, export_vtk
  solvers.py      direct_solve, conjugate_gradient, SolverInfo
examples/         runnable demo scripts
tests/            pytest suite
docs/index.html   single-file documentation site (GitHub Pages)
```

## Conventions and limits

- FEA uses SI units: m, N, Pa. Gear geometry uses mm, rpm, N·m and W.
- Forces are positive upward and moments positive counter-clockwise. The internal bending moment
  is positive in sagging.
- The beam's von Mises value combines peak bending and peak transverse-shear stress at the same
  section. This is conservative and meant for screening.
- Q4 elements are fully integrated, so they shear-lock in bending on coarse meshes. The
  convergence demo shows this on purpose. Stresses are reported at element centroids.
- This library is for learning and estimates. It is not a certified design code.

## Roadmap

- [x] v0.1.0: spur gears and compound trains, Euler–Bernoulli beams, Q4 plane stress, CSV/VTK
  export, direct and CG solvers
- [ ] Timoshenko beam element and frames (2-D, 3 DOF per node)
- [ ] Profile-shifted gears, internal gears and planetary trains
- [ ] Lewis / AGMA bending-stress estimates for gear teeth
- [ ] Incompatible-mode (Q6) or reduced-integration elements to remove shear locking
- [ ] Modal analysis (consistent mass matrices, natural frequencies)
- [ ] Unstructured mesh import (Gmsh)

## Contributing

Issues and pull requests are welcome. Please add a test against an analytical or published
reference for any new feature, and run `pytest` before you open a PR.

## License

MIT. See [LICENSE](LICENSE).
