"""Three-stage compound spur-gear reducer.

Run from the repository root:

    python examples/gear_train_demo.py          # writes examples/output/gear_train_demo.png
    python examples/gear_train_demo.py --show   # also opens the figure window
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from mechsimpy import GearTrain, SpurGear, min_teeth_no_undercut

OUT = Path(__file__).resolve().parent / "output"

INK, INK_2, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"   # categorical slots 1-3


def build_train() -> GearTrain:
    # (driver teeth, driven teeth) per stage; module grows as torque grows
    return GearTrain.from_teeth([(18, 54), (20, 50), (22, 66)],
                                module=[2.0, 2.5, 3.0], efficiency=0.98)


def report(train: GearTrain, rpm: float, torque: float):
    res = train.solve(input_rpm=rpm, input_torque=torque)
    print(f"Compound reducer {train}")
    print(f"Input: {rpm:.0f} rpm, {torque:.1f} N m\n")
    print(res.summary())
    print(f"\nUndercut check (20 deg full depth, N_min = {min_teeth_no_undercut()}):")
    for k, st in enumerate(train.stages, start=1):
        for role, g in (("driver", st.driver), ("driven", st.driven)):
            flag = "UNDERCUT" if g.has_undercut() else "ok"
            print(f"  stage {k} {role:<6} N={g.teeth:>3}  m={g.module:<4} "
                  f"d={g.pitch_diameter:6.1f} mm  d_a={g.outside_diameter:6.1f} mm  {flag}")
    return res


def plot(train: GearTrain, res, show: bool = False) -> Path:
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK_2, "axes.labelcolor": INK,
                         "xtick.color": INK_2, "ytick.color": INK_2, "text.color": INK})
    fig = plt.figure(figsize=(12, 4.6), layout="constrained")
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.35])
    labels = [f"shaft {s.index}" for s in res.shafts]

    def bars(ax, values, color, title, unit, fmt):
        b = ax.bar(labels, values, width=0.55, color=color, edgecolor="white", linewidth=2)
        ax.bar_label(b, labels=[fmt.format(v) for v in values], padding=3, color=INK, fontsize=9)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_ylabel(unit)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(y=0.15)

    bars(fig.add_subplot(gs[0]), [s.rpm for s in res.shafts], BLUE,
         "Shaft speed", "speed [rpm]", "{:.0f}")
    bars(fig.add_subplot(gs[1]), [s.torque for s in res.shafts], ORANGE,
         "Shaft torque", "torque [N m]", "{:.1f}")

    # Stage-1 mesh drawn with the real involute outlines
    ax = fig.add_subplot(gs[2])
    st = train.stages[0]
    C = st.center_distance
    x1, y1 = st.driver.outline()
    x2, y2 = st.driven.outline(rotation=math.pi + math.pi / st.driven.teeth)
    ax.fill(x1, y1, color=BLUE, alpha=0.85, ec=INK, lw=0.6)
    ax.fill(x2 + C, y2, color=AQUA, alpha=0.85, ec=INK, lw=0.6)
    for cx, g in ((0.0, st.driver), (C, st.driven)):
        t = [k * 2 * math.pi / 200 for k in range(201)]
        ax.plot([cx + g.pitch_radius * math.cos(a) for a in t],
                [g.pitch_radius * math.sin(a) for a in t], ls="--", lw=0.8, color=INK_2)
        ax.plot(cx, 0, "+", color=INK, ms=8)
    ax.text(0, st.driver.outside_diameter / 2 + 4, f"pinion N={st.driver.teeth}",
            ha="center", va="bottom", color=INK)
    ax.text(C, st.driven.outside_diameter / 2 + 4, f"gear N={st.driven.teeth}",
            ha="center", va="bottom", color=INK)
    ax.set_aspect("equal")
    ax.margins(y=0.12)
    ax.set_title(f"Stage 1 mesh (true involute profiles)\nm = {st.driver.module} mm, "
                 f"C = {C:.0f} mm, contact ratio {st.contact_ratio:.2f}",
                 loc="left", fontweight="bold")
    ax.set_xlabel("x [mm]")
    ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle(f"MechSimPy compound reducer: overall ratio {res.overall_ratio:.2f}:1, "
                 f"efficiency {res.overall_efficiency * 100:.1f} %", x=0.01, ha="left",
                 fontsize=12, fontweight="bold")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "gear_train_demo.png"
    fig.savefig(path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rpm", type=float, default=1750.0, help="input speed [rpm]")
    ap.add_argument("--torque", type=float, default=12.0, help="input torque [N m]")
    ap.add_argument("--show", action="store_true", help="open the plot window")
    args = ap.parse_args(argv)
    train = build_train()
    res = report(train, args.rpm, args.torque)
    path = plot(train, res, show=args.show)
    print(f"\nSaved plot -> {path}")


if __name__ == "__main__":
    main()
