"""Involute spur-gear geometry and gear-train kinematics.

Units used throughout this module
---------------------------------
* lengths (module, diameters, center distance): **mm**
* shaft speed: **rev/min (rpm)**
* torque: **N·m**
* power: **W**
* pitch-line velocity: **m/s**
* angles: degrees in public arguments (``pressure_angle_deg``), radians internally

All gear geometry follows the standard full-depth involute system
(addendum = 1.0 m, dedendum = 1.25 m by default).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

__all__ = [
    "STANDARD_PRESSURE_ANGLE_DEG",
    "involute",
    "undercut_limit",
    "min_teeth_no_undercut",
    "SpurGear",
    "check_mesh",
    "center_distance",
    "contact_ratio",
    "gear_ratio",
    "output_speed",
    "output_torque",
    "pitch_line_velocity",
    "shaft_power",
    "GearStage",
    "ShaftState",
    "GearTrainResult",
    "GearTrain",
]

STANDARD_PRESSURE_ANGLE_DEG = 20.0


# ---------------------------------------------------------------------------
# Involute helpers
# ---------------------------------------------------------------------------
def involute(alpha):
    """Involute function ``inv(α) = tan(α) − α`` (``alpha`` in radians, scalar or array)."""
    return np.tan(alpha) - alpha


def undercut_limit(pressure_angle_deg: float = STANDARD_PRESSURE_ANGLE_DEG,
                   addendum_coeff: float = 1.0) -> float:
    """Theoretical minimum tooth count to avoid undercut when meshing with a rack.

    ``N_min = 2·k / sin²(φ)`` where ``k`` is the addendum coefficient.
    For φ = 20° and k = 1 this is 17.097…
    """
    phi = math.radians(pressure_angle_deg)
    return 2.0 * addendum_coeff / math.sin(phi) ** 2


def min_teeth_no_undercut(pressure_angle_deg: float = STANDARD_PRESSURE_ANGLE_DEG,
                          addendum_coeff: float = 1.0) -> int:
    """Smallest integer tooth count with no undercut (``ceil`` of :func:`undercut_limit`).

    20° full-depth → 18 teeth (17 is commonly accepted in practice with slight undercut).
    """
    return math.ceil(undercut_limit(pressure_angle_deg, addendum_coeff) - 1e-12)


# ---------------------------------------------------------------------------
# Spur gear
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SpurGear:
    """A standard involute spur gear.

    Parameters
    ----------
    teeth : int
        Number of teeth ``N`` (≥ 3).
    module : float
        Module ``m`` in mm (pitch diameter / teeth).
    pressure_angle_deg : float
        Pressure angle φ in degrees (default 20°).
    addendum_coeff, dedendum_coeff : float
        Addendum and dedendum as multiples of the module (default 1.0 and 1.25).
    face_width : float, optional
        Face width in mm (informational).
    """

    teeth: int
    module: float
    pressure_angle_deg: float = STANDARD_PRESSURE_ANGLE_DEG
    addendum_coeff: float = 1.0
    dedendum_coeff: float = 1.25
    face_width: float | None = None

    def __post_init__(self):
        if int(self.teeth) != self.teeth or self.teeth < 3:
            raise ValueError(f"teeth must be an integer >= 3, got {self.teeth!r}")
        if not self.module > 0:
            raise ValueError(f"module must be positive, got {self.module!r}")
        if not 0 < self.pressure_angle_deg < 45:
            raise ValueError("pressure_angle_deg must be between 0 and 45 degrees")

    # --- basic geometry ---------------------------------------------------
    @property
    def pressure_angle(self) -> float:
        """Pressure angle in radians."""
        return math.radians(self.pressure_angle_deg)

    @property
    def pitch_diameter(self) -> float:
        """Pitch (reference) diameter ``d = m·N`` [mm]."""
        return self.module * self.teeth

    @property
    def pitch_radius(self) -> float:
        return 0.5 * self.pitch_diameter

    @property
    def base_diameter(self) -> float:
        """Base-circle diameter ``d_b = d·cos φ`` [mm]."""
        return self.pitch_diameter * math.cos(self.pressure_angle)

    @property
    def base_radius(self) -> float:
        return 0.5 * self.base_diameter

    @property
    def addendum(self) -> float:
        return self.addendum_coeff * self.module

    @property
    def dedendum(self) -> float:
        return self.dedendum_coeff * self.module

    @property
    def outside_diameter(self) -> float:
        """Tip (addendum) diameter ``d_a = d + 2a`` [mm]."""
        return self.pitch_diameter + 2.0 * self.addendum

    @property
    def root_diameter(self) -> float:
        """Root (dedendum) diameter ``d_f = d − 2b`` [mm]."""
        return self.pitch_diameter - 2.0 * self.dedendum

    @property
    def circular_pitch(self) -> float:
        """Circular pitch ``p = π·m`` [mm]."""
        return math.pi * self.module

    @property
    def base_pitch(self) -> float:
        """Base pitch ``p_b = p·cos φ`` [mm]."""
        return self.circular_pitch * math.cos(self.pressure_angle)

    @property
    def tooth_thickness(self) -> float:
        """Circular tooth thickness on the pitch circle ``s = p/2`` [mm]."""
        return 0.5 * self.circular_pitch

    @property
    def diametral_pitch(self) -> float:
        """Equivalent diametral pitch [teeth per inch] ``P = 25.4 / m``."""
        return 25.4 / self.module

    # --- checks -----------------------------------------------------------
    @property
    def undercut_limit(self) -> float:
        return undercut_limit(self.pressure_angle_deg, self.addendum_coeff)

    def has_undercut(self) -> bool:
        """True if ``teeth`` is below the theoretical undercut limit (rack generation)."""
        return self.teeth < self.undercut_limit

    # --- profile ------------------------------------------------------------
    def _flank_half_angle(self, r):
        """Polar half-angle of the tooth (from its centerline) at radius ``r``."""
        r = np.asarray(r, dtype=float)
        rb = self.base_radius
        half_pitch = math.pi / (2.0 * self.teeth)  # s / (2 r_p) for s = p/2
        alpha_r = np.arccos(np.clip(rb / np.maximum(r, rb), -1.0, 1.0))
        theta = half_pitch + involute(self.pressure_angle) - involute(alpha_r)
        return np.maximum(theta, 0.0)

    def involute_profile(self, n_points: int = 50):
        """Points on one involute flank from the base circle to the tip circle.

        Returns ``(x, y)`` arrays [mm] in the gear frame, starting on the base circle
        at angle 0 (the classic "unwound string" parametrisation).
        """
        rb = self.base_radius
        ra = 0.5 * self.outside_diameter
        t = np.linspace(0.0, math.sqrt((ra / rb) ** 2 - 1.0), n_points)
        x = rb * (np.cos(t) + t * np.sin(t))
        y = rb * (np.sin(t) - t * np.cos(t))
        return x, y

    def outline(self, n_flank: int = 12, n_arc: int = 4, rotation: float = 0.0):
        """Closed polygon of the full gear outline (for plotting/animation).

        Tooth 0 is centered on the +x axis, then the gear is rotated by ``rotation``
        radians (counter-clockwise).  Below the base circle the flank is radial.
        Returns ``(x, y)`` arrays [mm].
        """
        N = self.teeth
        ra = 0.5 * self.outside_diameter
        rf = 0.5 * self.root_diameter
        rb = self.base_radius
        r_lo = min(rf, rb)
        radii = np.concatenate([
            np.linspace(r_lo, rb, 2) if rf < rb else np.empty(0),
            np.linspace(max(rf, rb), ra, n_flank),
        ])
        th = self._flank_half_angle(radii)
        th_tip = float(self._flank_half_angle(ra))
        th_root = float(self._flank_half_angle(r_lo))
        pitch_ang = 2.0 * math.pi / N
        xs, ys = [], []
        for k in range(N):
            c = k * pitch_ang + rotation
            # rising flank (lower side of tooth)
            ang = c - th
            xs.append(radii * np.cos(ang)); ys.append(radii * np.sin(ang))
            # tip land
            ang = np.linspace(c - th_tip, c + th_tip, n_arc)
            xs.append(ra * np.cos(ang)); ys.append(ra * np.sin(ang))
            # falling flank (upper side of tooth)
            ang = c + th[::-1]
            xs.append(radii[::-1] * np.cos(ang)); ys.append(radii[::-1] * np.sin(ang))
            # root land to the next tooth
            ang = np.linspace(c + th_root, c + pitch_ang - th_root, n_arc)
            xs.append(r_lo * np.cos(ang)); ys.append(r_lo * np.sin(ang))
        x = np.concatenate(xs)
        y = np.concatenate(ys)
        return np.append(x, x[0]), np.append(y, y[0])


# ---------------------------------------------------------------------------
# Meshing pairs
# ---------------------------------------------------------------------------
def check_mesh(g1: SpurGear, g2: SpurGear) -> None:
    """Raise ``ValueError`` if two gears cannot mesh (module or pressure angle differ)."""
    if not math.isclose(g1.module, g2.module, rel_tol=1e-9):
        raise ValueError(f"gears cannot mesh: module {g1.module} != {g2.module}")
    if not math.isclose(g1.pressure_angle_deg, g2.pressure_angle_deg, rel_tol=1e-9):
        raise ValueError(
            f"gears cannot mesh: pressure angle {g1.pressure_angle_deg} != {g2.pressure_angle_deg}")


def center_distance(g1: SpurGear, g2: SpurGear) -> float:
    """Standard center distance of an external pair ``C = m (N₁ + N₂) / 2`` [mm]."""
    check_mesh(g1, g2)
    return 0.5 * g1.module * (g1.teeth + g2.teeth)


def contact_ratio(g1: SpurGear, g2: SpurGear) -> float:
    """Transverse contact ratio of an external pair at standard center distance.

    ``m_c = [√(r_a1² − r_b1²) + √(r_a2² − r_b2²) − C·sin φ] / p_b``
    Values ≥ 1.2 are a common design minimum.
    """
    check_mesh(g1, g2)
    C = center_distance(g1, g2)
    ra1, rb1 = 0.5 * g1.outside_diameter, g1.base_radius
    ra2, rb2 = 0.5 * g2.outside_diameter, g2.base_radius
    path = (math.sqrt(ra1**2 - rb1**2) + math.sqrt(ra2**2 - rb2**2)
            - C * math.sin(g1.pressure_angle))
    return path / g1.base_pitch


def gear_ratio(driver_teeth: int, driven_teeth: int) -> float:
    """Speed-reduction ratio of one mesh ``i = N_driven / N_driver``."""
    if driver_teeth <= 0 or driven_teeth <= 0:
        raise ValueError("tooth counts must be positive")
    return driven_teeth / driver_teeth


def output_speed(input_rpm: float, driver_teeth: int, driven_teeth: int) -> float:
    """Driven-gear speed [rpm] (magnitude) ``n₂ = n₁ · N₁ / N₂``."""
    return input_rpm / gear_ratio(driver_teeth, driven_teeth)


def output_torque(input_torque: float, driver_teeth: int, driven_teeth: int,
                  efficiency: float = 1.0) -> float:
    """Driven-gear torque [N·m] ``T₂ = T₁ · (N₂ / N₁) · η``."""
    if not 0 < efficiency <= 1:
        raise ValueError("efficiency must be in (0, 1]")
    return input_torque * gear_ratio(driver_teeth, driven_teeth) * efficiency


def pitch_line_velocity(gear: SpurGear, rpm: float) -> float:
    """Pitch-line velocity [m/s] ``v = π · d · n / 60 000`` (d in mm, n in rpm)."""
    return math.pi * gear.pitch_diameter * rpm / 60_000.0


def shaft_power(torque: float, rpm: float) -> float:
    """Mechanical power [W] ``P = T · ω`` with ``ω = 2π n / 60``."""
    return torque * 2.0 * math.pi * rpm / 60.0


# ---------------------------------------------------------------------------
# Compound gear trains
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GearStage:
    """One external mesh: ``driver`` drives ``driven`` with mesh efficiency ``efficiency``."""

    driver: SpurGear
    driven: SpurGear
    efficiency: float = 0.98

    def __post_init__(self):
        check_mesh(self.driver, self.driven)
        if not 0 < self.efficiency <= 1:
            raise ValueError("efficiency must be in (0, 1]")

    @property
    def ratio(self) -> float:
        return gear_ratio(self.driver.teeth, self.driven.teeth)

    @property
    def center_distance(self) -> float:
        return center_distance(self.driver, self.driven)

    @property
    def contact_ratio(self) -> float:
        return contact_ratio(self.driver, self.driven)


@dataclass(frozen=True)
class ShaftState:
    """Kinematic state of one shaft in a gear train."""

    index: int
    rpm: float          # speed magnitude [rpm]
    torque: float       # torque magnitude [N·m]
    power: float        # [W]
    direction: int      # +1 same sense as input shaft, −1 opposite

    @property
    def signed_rpm(self) -> float:
        return self.direction * self.rpm


@dataclass(frozen=True)
class GearTrainResult:
    """Result of :meth:`GearTrain.solve`."""

    shafts: tuple[ShaftState, ...]
    overall_ratio: float
    overall_efficiency: float
    pitch_line_velocities: tuple[float, ...]   # [m/s], one per stage
    center_distances: tuple[float, ...]        # [mm], one per stage
    contact_ratios: tuple[float, ...]          # one per stage

    @property
    def input(self) -> ShaftState:
        return self.shafts[0]

    @property
    def output(self) -> ShaftState:
        return self.shafts[-1]

    @property
    def power_loss(self) -> float:
        """Power dissipated in the meshes [W]."""
        return self.input.power - self.output.power

    def summary(self) -> str:
        """Human-readable table of the solution."""
        lines = [
            f"{'shaft':>5} {'speed [rpm]':>12} {'torque [N m]':>13} {'power [W]':>11} {'dir':>4}",
            "-" * 49,
        ]
        for s in self.shafts:
            lines.append(f"{s.index:>5d} {s.rpm:>12.2f} {s.torque:>13.3f} {s.power:>11.2f} "
                         f"{'+' if s.direction > 0 else '-':>4}")
        lines.append("-" * 49)
        lines.append(f"overall ratio      : {self.overall_ratio:.4f} : 1")
        lines.append(f"overall efficiency : {self.overall_efficiency * 100:.2f} %")
        lines.append(f"power loss         : {self.power_loss:.2f} W")
        for k, (v, c, cr) in enumerate(zip(self.pitch_line_velocities, self.center_distances,
                                           self.contact_ratios)):
            lines.append(f"stage {k + 1}: C = {c:.2f} mm, v_pitch = {v:.3f} m/s, "
                         f"contact ratio = {cr:.3f}")
        return "\n".join(lines)


class GearTrain:
    """Compound spur-gear train solver.

    Stage ``k``'s driven gear and stage ``k+1``'s driver share a shaft, so a train
    with ``n`` stages has ``n + 1`` shafts.  Every mesh is external, so the
    direction of rotation reverses at each stage.

    Examples
    --------
    >>> train = GearTrain.from_teeth([(20, 60), (18, 54)], module=2.0, efficiency=0.98)
    >>> round(train.ratio, 6)
    9.0
    >>> out = train.solve(input_rpm=1800, input_torque=10).output
    >>> round(out.rpm, 3), round(out.torque, 3)
    (200.0, 86.436)
    """

    def __init__(self, stages: Sequence[GearStage]):
        if len(stages) == 0:
            raise ValueError("a gear train needs at least one stage")
        self.stages: tuple[GearStage, ...] = tuple(stages)

    @classmethod
    def from_teeth(cls, teeth_pairs: Sequence[tuple[int, int]], module: float | Sequence[float] = 2.0,
                   pressure_angle_deg: float = STANDARD_PRESSURE_ANGLE_DEG,
                   efficiency: float | Sequence[float] = 0.98) -> "GearTrain":
        """Build a train from ``[(driver_teeth, driven_teeth), ...]``.

        ``module`` and ``efficiency`` may be scalars or one value per stage.
        """
        n = len(teeth_pairs)
        mods = [module] * n if np.isscalar(module) else list(module)
        effs = [efficiency] * n if np.isscalar(efficiency) else list(efficiency)
        if len(mods) != n or len(effs) != n:
            raise ValueError("module/efficiency sequences must have one entry per stage")
        stages = [
            GearStage(SpurGear(a, m, pressure_angle_deg), SpurGear(b, m, pressure_angle_deg), e)
            for (a, b), m, e in zip(teeth_pairs, mods, effs)
        ]
        return cls(stages)

    @property
    def ratio(self) -> float:
        """Overall speed-reduction ratio (product of stage ratios)."""
        return float(np.prod([s.ratio for s in self.stages]))

    @property
    def efficiency(self) -> float:
        """Overall efficiency (product of mesh efficiencies)."""
        return float(np.prod([s.efficiency for s in self.stages]))

    def solve(self, input_rpm: float, input_torque: float) -> GearTrainResult:
        """Propagate speed, torque and power from the input shaft to the output shaft."""
        if input_rpm < 0 or input_torque < 0:
            raise ValueError("give input_rpm and input_torque as non-negative magnitudes")
        rpm, torque, direction = float(input_rpm), float(input_torque), 1
        shafts = [ShaftState(0, rpm, torque, shaft_power(torque, rpm), direction)]
        vels, cds, crs = [], [], []
        for k, st in enumerate(self.stages, start=1):
            vels.append(pitch_line_velocity(st.driver, rpm))
            cds.append(st.center_distance)
            crs.append(st.contact_ratio)
            rpm = output_speed(rpm, st.driver.teeth, st.driven.teeth)
            torque = output_torque(torque, st.driver.teeth, st.driven.teeth, st.efficiency)
            direction = -direction
            shafts.append(ShaftState(k, rpm, torque, shaft_power(torque, rpm), direction))
        return GearTrainResult(tuple(shafts), self.ratio, self.efficiency,
                               tuple(vels), tuple(cds), tuple(crs))

    def __repr__(self) -> str:
        pairs = ", ".join(f"{s.driver.teeth}:{s.driven.teeth}" for s in self.stages)
        return f"GearTrain([{pairs}], ratio={self.ratio:.4g})"
