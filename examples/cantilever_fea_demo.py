"""Aluminum 6061-T6 cantilever: 1-D beam FEA, 2-D plane-stress FEA and a mesh-convergence study.

Geometry: L = 500 mm, rectangular 25 mm wide x 50 mm deep, clamped at x = 0,
2 kN downward tip load.

Run from the repository root:

    python examples/cantilever_fea_demo.py          # writes PNG, CSV and VTK to examples/output/
    python examples/cantilever_fea_demo.py --show
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from mechsimpy import (
    ALUMINUM_6061_T6 as AL,
    BeamModel,
    PlaneStressModel,
    RectangularSection,
    export_csv,
    export_vtk,
    mesh_convergence,
)

OUT = Path(__file__).resolve().parent / "output"
INK, INK_2, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"

L, B, H, P = 0.500, 0.025, 0.050, 2000.0      # m, m, m, N


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--load", type=float, default=P, help="tip load magnitude [N]")
    ap.add_argument("--show", action="store_true", help="open the plot window")
    args = ap.parse_args(argv)
    p = args.load

    sec = RectangularSection(B, H)
    EI = AL.E * sec.I
    delta = p * L**3 / (3 * EI)
    sigma = p * L * sec.c / sec.I
    delta_timo = delta + p * L / (5 / 6 * AL.G * sec.area)

    print(f"Material : {AL.name}  E = {AL.E / 1e9:.1f} GPa, nu = {AL.nu}, Sy = {AL.yield_strength / 1e6:.0f} MPa")
    print(f"Section  : {B * 1e3:.0f} x {H * 1e3:.0f} mm, I = {sec.I:.4e} m^4")
    print(f"Analytic : delta = PL^3/3EI = {delta * 1e3:.4f} mm, sigma = PLc/I = {sigma / 1e6:.2f} MPa "
          f"(Timoshenko delta = {delta_timo * 1e3:.4f} mm)\n")

    # ---- 1-D Euler-Bernoulli -------------------------------------------------
    beam = BeamModel(L, AL, sec, n_elements=20).add_support(0.0, "fixed").add_point_load(L, force=-p)
    r1 = beam.solve()
    rcg = beam.solve(method="cg")
    print("1-D Euler-Bernoulli beam (20 elements)")
    print(f"  tip deflection     : {r1.tip_deflection * 1e3:.4f} mm "
          f"(error {abs(abs(r1.tip_deflection) - delta) / delta:.1e})")
    print(f"  root moment        : {r1.moment[0]:.1f} N m")
    print(f"  max bending stress : {r1.max_bending_stress / 1e6:.2f} MPa")
    print(f"  max von Mises      : {r1.max_von_mises / 1e6:.2f} MPa  ->  FoS = {r1.factor_of_safety:.2f}")
    print(f"  {r1.solver_info}")
    print(f"  {rcg.solver_info}")
    print(f"  CG vs direct max |diff| = {np.max(np.abs(rcg.deflection - r1.deflection)):.2e} m\n")

    # ---- 2-D plane stress convergence ---------------------------------------
    sizes = [10, 20, 40, 80, 160]
    study = mesh_convergence(
        lambda n: PlaneStressModel.cantilever(L, H, B, AL, nx=n, ny=max(1, n // 10), tip_force=-p),
        sizes, quantity=lambda r: r.tip_deflection, reference=-delta_timo)
    print("2-D plane-stress Q4 mesh convergence (nx elements along length, ny = nx/10)")
    print(study.table(label="tip defl. [mm]", scale=1e3))
    r2 = study.results[-1]
    print(f"  finest mesh: tip = {r2.tip_deflection * 1e3:.4f} mm, "
          f"max element von Mises = {r2.max_von_mises / 1e6:.1f} MPa "
          f"(element-centroid value, half an element in from the wall)")

    # ---- export ----------------------------------------------------------------
    OUT.mkdir(parents=True, exist_ok=True)
    s = r1.sample(10)
    export_csv(OUT / "cantilever_beam.csv", s["x"], deflection=s["deflection"],
               moment=s["moment"], bending_stress=s["bending_stress"])
    export_vtk(OUT / "cantilever_plane_stress.vtk", r2.mesh,
               point_data={"displacement": r2.displacement, "von_mises": r2.nodal_von_mises},
               cell_data={"sigma_x": r2.element_stress[:, 0], "tau_xy": r2.element_stress[:, 2]})

    path = plot(r1, r2, study, delta, sigma, show=args.show)
    print(f"\nSaved -> {path}\n         {OUT / 'cantilever_beam.csv'}\n         {OUT / 'cantilever_plane_stress.vtk'}")


def plot(r1, r2, study, delta, sigma, show=False) -> Path:
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK_2, "axes.labelcolor": INK,
                         "xtick.color": INK_2, "ytick.color": INK_2, "text.color": INK})
    fig, axs = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")

    def style(ax, title):
        ax.set_title(title, loc="left", fontweight="bold")
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)

    s = r1.sample(10)
    x_mm = s["x"] * 1e3

    ax = axs[0, 0]
    xa = np.linspace(0, L, 200)
    EI = r1.material.E * r1.section.I
    p = abs(r1.reactions[0.0][0])
    ax.plot(xa * 1e3, -p * xa**2 * (3 * L - xa) / (6 * EI) * 1e3, color="#c8c8c8", lw=6,
            solid_capstyle="round", label="analytic  -Px²(3L-x)/6EI")
    ax.plot(x_mm, s["deflection"] * 1e3, color=BLUE, lw=2, label="FEA (20 beam elements)")
    ax.plot(r1.x * 1e3, r1.deflection * 1e3, "o", color=BLUE, ms=4, mec="white", mew=1)
    ax.annotate(f"tip {r1.tip_deflection * 1e3:.3f} mm", (L * 1e3, r1.tip_deflection * 1e3),
                xytext=(-8, -6), textcoords="offset points", ha="right", va="top", color=INK)
    ax.set_xlabel("x [mm]"); ax.set_ylabel("deflection [mm]")
    ax.legend(frameon=False, loc="lower left")
    ax.margins(y=0.12)
    style(ax, "Deflection (1-D Euler–Bernoulli)")

    ax = axs[0, 1]
    ax.plot(x_mm, s["bending_stress"] / 1e6, color=ORANGE, lw=2)
    ax.axhline(r1.material.yield_strength / 1e6, color=INK_2, lw=1, ls=":")
    ax.text(5, r1.material.yield_strength / 1e6, f"yield {r1.material.yield_strength / 1e6:.0f} MPa",
            va="bottom", color=INK_2)
    ax.annotate(f"{sigma / 1e6:.1f} MPa at root\nFoS {r1.factor_of_safety:.2f}", (0, sigma / 1e6),
                xytext=(20, -5), textcoords="offset points", va="top", color=INK)
    ax.set_xlabel("x [mm]"); ax.set_ylabel("max-fibre bending stress [MPa]")
    ax.set_ylim(0, r1.material.yield_strength / 1e6 * 1.12)
    style(ax, "Bending stress |M|c/I")

    ax = axs[1, 0]
    err = study.relative_error * 100
    ax.loglog(study.dofs, err, "-o", color=AQUA, lw=2, ms=6, mec="white", mew=1.5)
    for d, e, n in zip(study.dofs, err, study.sizes):
        ax.annotate(f"{n}×{max(1, n // 10)}", (d, e), xytext=(6, 4), textcoords="offset points",
                    color=INK_2, fontsize=9)
    ax.set_xlabel("free DOFs"); ax.set_ylabel("tip-deflection error vs Timoshenko [%]")
    style(ax, "2-D Q4 mesh convergence")

    ax = axs[1, 1]
    scale = 0.15 * L / abs(r2.tip_deflection)
    xy = r2.deformed_nodes(scale)[r2.mesh.elements] * 1e3
    pc = PolyCollection(xy, array=r2.element_von_mises / 1e6, cmap="Blues", edgecolors="face")
    ax.add_collection(pc)
    ax.autoscale_view()
    ax.set_aspect("equal")
    fig.colorbar(pc, ax=ax, label="element von Mises [MPa]", location="bottom", shrink=0.7,
                 aspect=40)
    ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]")
    style(ax, f"2-D von Mises, {r2.mesh.nx}×{r2.mesh.ny} mesh (deformation ×{scale:.0f})")
    ax.grid(False)

    fig.suptitle(f"MechSimPy: Aluminum 6061-T6 cantilever, 500 × 25 × 50 mm, {p / 1e3:g} kN tip load",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    path = OUT / "cantilever_fea_demo.png"
    fig.savefig(path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)
    return path


if __name__ == "__main__":
    main()
