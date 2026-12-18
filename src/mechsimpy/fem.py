"""Introductory linear-elastic finite-element analysis.

Two models are provided:

* :class:`BeamModel` — 1-D Euler–Bernoulli beam with cubic Hermite elements
  (2 DOF per node: transverse deflection ``w`` and rotation ``θ``).  Supports fixed,
  pinned and roller supports, nodal forces/moments and a uniform distributed load.
* :class:`PlaneStressModel` — 2-D linear-elastic plane-stress continuum with
  bilinear 4-node quadrilaterals (Q4, 2×2 Gauss) for brackets, plates and deep
  cantilevers.

SI units are used everywhere: m, N, Pa, N·m.  Forces are positive in +y (up);
moments are positive counter-clockwise; internal bending moment is positive in
sagging.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
import scipy.sparse as sp

from .mesh import BeamMesh, RectMesh, beam_mesh, rectangle_mesh
from .solvers import SolverInfo, solve as _solve

__all__ = [
    "Material",
    "ALUMINUM_6061_T6",
    "STEEL_A36",
    "RectangularSection",
    "CircularSection",
    "beam_element_stiffness",
    "beam_element_udl",
    "BeamModel",
    "BeamResult",
    "plane_stress_matrix",
    "q4_element_stiffness",
    "PlaneStressModel",
    "PlaneStressResult",
    "von_mises_plane_stress",
    "ConvergenceStudy",
    "mesh_convergence",
]


# ---------------------------------------------------------------------------
# Materials and cross-sections
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Material:
    """Isotropic linear-elastic material.

    ``E`` Young's modulus [Pa], ``nu`` Poisson's ratio, ``density`` [kg/m³],
    ``yield_strength`` [Pa].
    """

    name: str
    E: float
    nu: float
    density: float
    yield_strength: float

    @property
    def G(self) -> float:
        """Shear modulus ``G = E / 2(1+ν)`` [Pa]."""
        return self.E / (2.0 * (1.0 + self.nu))


#: Typical handbook values (ASM / MatWeb) for wrought 6061-T6.
ALUMINUM_6061_T6 = Material("Aluminum 6061-T6", E=68.9e9, nu=0.33, density=2700.0,
                            yield_strength=276e6)
#: ASTM A36 structural steel (minimum yield).
STEEL_A36 = Material("Steel ASTM A36", E=200e9, nu=0.26, density=7850.0, yield_strength=250e6)


@dataclass(frozen=True)
class RectangularSection:
    """Solid rectangle of ``width`` b and ``height`` h [m] (bending about the width axis)."""

    width: float
    height: float

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def I(self) -> float:  # noqa: E743 - standard symbol
        """Second moment of area ``b h³ / 12`` [m⁴]."""
        return self.width * self.height**3 / 12.0

    @property
    def c(self) -> float:
        """Distance from neutral axis to extreme fibre [m]."""
        return 0.5 * self.height

    @property
    def section_modulus(self) -> float:
        return self.I / self.c

    @property
    def shear_stress_factor(self) -> float:
        """Peak / average transverse shear stress (3/2 for a rectangle)."""
        return 1.5


@dataclass(frozen=True)
class CircularSection:
    """Solid circle of ``diameter`` d [m]."""

    diameter: float

    @property
    def area(self) -> float:
        return math.pi * self.diameter**2 / 4.0

    @property
    def I(self) -> float:  # noqa: E743
        return math.pi * self.diameter**4 / 64.0

    @property
    def c(self) -> float:
        return 0.5 * self.diameter

    @property
    def section_modulus(self) -> float:
        return self.I / self.c

    @property
    def shear_stress_factor(self) -> float:
        return 4.0 / 3.0


# ---------------------------------------------------------------------------
# 1-D Euler–Bernoulli beam
# ---------------------------------------------------------------------------
def beam_element_stiffness(E: float, I: float, L: float) -> np.ndarray:  # noqa: E741
    """4×4 Euler–Bernoulli element stiffness for DOFs ``[w1, θ1, w2, θ2]``."""
    k = E * I / L**3
    return k * np.array([
        [12.0, 6 * L, -12.0, 6 * L],
        [6 * L, 4 * L**2, -6 * L, 2 * L**2],
        [-12.0, -6 * L, 12.0, -6 * L],
        [6 * L, 2 * L**2, -6 * L, 4 * L**2],
    ])


def beam_element_udl(q: float, L: float) -> np.ndarray:
    """Consistent nodal loads of a uniform load ``q`` [N/m] on an element of length ``L``."""
    return q * np.array([L / 2.0, L**2 / 12.0, L / 2.0, -(L**2) / 12.0])


def _hermite(s, L):
    """Cubic Hermite shape functions at ``s ∈ [0, 1]`` (rows) for an element of length L."""
    s = np.asarray(s, dtype=float)
    return np.column_stack([1 - 3 * s**2 + 2 * s**3, L * (s - 2 * s**2 + s**3),
                            3 * s**2 - 2 * s**3, L * (-(s**2) + s**3)])


_SUPPORT_DOFS = {"fixed": (0, 1), "pinned": (0,), "roller": (0,)}


class BeamModel:
    """Euler–Bernoulli beam on ``[0, length]`` meshed with ``n_elements`` elements.

    Support and load positions are merged into the mesh automatically, so they
    always fall exactly on nodes.

    Examples
    --------
    >>> from mechsimpy import BeamModel, ALUMINUM_6061_T6, RectangularSection
    >>> beam = BeamModel(0.5, ALUMINUM_6061_T6, RectangularSection(0.025, 0.05), n_elements=20)
    >>> res = beam.add_support(0.0, "fixed").add_point_load(0.5, force=-2000.0).solve()
    >>> round(res.tip_deflection * 1e3, 3)        # mm, equals -P L^3 / 3 E I
    -4.644
    """

    def __init__(self, length: float, material: Material, section, n_elements: int = 20):
        if length <= 0:
            raise ValueError("length must be positive")
        self.length = float(length)
        self.material = material
        self.section = section
        self.n_elements = int(n_elements)
        self.supports: list[tuple[float, str]] = []
        self.point_loads: list[tuple[float, float, float]] = []
        self.distributed_load = 0.0

    # --- model definition ---------------------------------------------------
    def _check_x(self, x: float) -> float:
        x = float(x)
        if not -1e-12 <= x <= self.length * (1 + 1e-12):
            raise ValueError(f"position {x} is outside the beam [0, {self.length}]")
        return min(max(x, 0.0), self.length)

    def add_support(self, x: float, kind: str = "fixed") -> "BeamModel":
        """Add a ``"fixed"`` (w = θ = 0), ``"pinned"`` or ``"roller"`` (w = 0) support at ``x``."""
        if kind not in _SUPPORT_DOFS:
            raise ValueError(f"kind must be one of {sorted(_SUPPORT_DOFS)}")
        self.supports.append((self._check_x(x), kind))
        return self

    def add_point_load(self, x: float, force: float = 0.0, moment: float = 0.0) -> "BeamModel":
        """Add a concentrated ``force`` [N, +up] and/or ``moment`` [N·m, +CCW] at ``x``."""
        self.point_loads.append((self._check_x(x), float(force), float(moment)))
        return self

    def add_distributed_load(self, q: float) -> "BeamModel":
        """Add a uniform distributed load ``q`` [N/m, +up] over the whole span."""
        self.distributed_load += float(q)
        return self

    # --- discretisation -------------------------------------------------------
    @property
    def mesh(self) -> BeamMesh:
        pts = [x for x, _ in self.supports] + [x for x, _, _ in self.point_loads]
        return beam_mesh(self.length, self.n_elements, include=pts or None)

    @property
    def EI(self) -> float:
        return self.material.E * self.section.I

    def _node_of(self, mesh: BeamMesh, x: float) -> int:
        return int(np.argmin(np.abs(mesh.nodes - x)))

    def assemble(self, mesh: BeamMesh | None = None):
        """Return the global sparse stiffness ``K`` and load vector ``F`` (before BCs)."""
        mesh = self.mesh if mesh is None else mesh
        ndof = 2 * mesh.n_nodes
        rows, cols, vals = [], [], []
        F = np.zeros(ndof)
        q = self.distributed_load
        for e, (n1, n2) in enumerate(mesh.elements):
            L = mesh.nodes[n2] - mesh.nodes[n1]
            ke = beam_element_stiffness(self.material.E, self.section.I, L)
            dofs = np.array([2 * n1, 2 * n1 + 1, 2 * n2, 2 * n2 + 1])
            rows.append(np.repeat(dofs, 4))
            cols.append(np.tile(dofs, 4))
            vals.append(ke.ravel())
            if q:
                F[dofs] += beam_element_udl(q, L)
        K = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(ndof, ndof))
        for x, f, m in self.point_loads:
            n = self._node_of(mesh, x)
            F[2 * n] += f
            F[2 * n + 1] += m
        return K, F

    def constrained_dofs(self, mesh: BeamMesh | None = None) -> np.ndarray:
        mesh = self.mesh if mesh is None else mesh
        dofs = set()
        for x, kind in self.supports:
            n = self._node_of(mesh, x)
            dofs.update(2 * n + d for d in _SUPPORT_DOFS[kind])
        return np.array(sorted(dofs), dtype=int)

    # --- solution -------------------------------------------------------------
    def solve(self, method: str = "direct", **solver_kwargs) -> "BeamResult":
        """Solve for nodal displacements and recover moments, shears, stresses and reactions.

        ``method`` is ``"direct"`` (sparse LU) or ``"cg"`` (Jacobi-preconditioned CG).
        """
        if not self.supports:
            raise ValueError("the beam has no supports (rigid-body motion)")
        restrained_x = {x for x, _ in self.supports}
        if not any(k == "fixed" for _, k in self.supports) and len(restrained_x) < 2:
            raise ValueError("the beam is a mechanism: use a fixed support or restrain "
                             "deflection at two or more points")
        mesh = self.mesh
        K, F = self.assemble(mesh)
        fixed = self.constrained_dofs(mesh)
        free = np.setdiff1d(np.arange(F.size), fixed)
        u = np.zeros(F.size)
        Kff = K[free][:, free]
        u[free], info = _solve(Kff, F[free], method=method, **solver_kwargs)
        R = K @ u - F
        reactions = {}
        for x, kind in self.supports:
            n = self._node_of(mesh, x)
            reactions[float(mesh.nodes[n])] = (float(R[2 * n]),
                                               float(R[2 * n + 1]) if kind == "fixed" else 0.0)

        # element end forces → internal moment / shear (exact for these load types)
        q = self.distributed_load
        Me = np.zeros((mesh.n_elements, 2))
        Ve = np.zeros((mesh.n_elements, 2))
        for e, (n1, n2) in enumerate(mesh.elements):
            L = mesh.nodes[n2] - mesh.nodes[n1]
            dofs = [2 * n1, 2 * n1 + 1, 2 * n2, 2 * n2 + 1]
            fe = beam_element_stiffness(self.material.E, self.section.I, L) @ u[dofs] \
                - beam_element_udl(q, L)
            Me[e] = (-fe[1], -fe[1] + fe[0] * L + 0.5 * q * L**2)
            Ve[e] = (fe[0], fe[0] + q * L)

        return BeamResult(mesh=mesh, deflection=u[0::2].copy(), rotation=u[1::2].copy(),
                          element_moments=Me, element_shear=Ve, distributed_load=q,
                          reactions=reactions, material=self.material, section=self.section,
                          solver_info=info)


@dataclass
class BeamResult:
    """Solution of a :class:`BeamModel`.

    Nodal arrays (``x``, ``deflection``, ``rotation``, ``moment``, ``shear``) have one
    entry per node.  ``element_moments`` / ``element_shear`` are ``(n_elements, 2)``
    values at the left/right end of every element.  ``reactions`` maps each support
    position to ``(force [N], moment [N·m])``.
    """

    mesh: BeamMesh
    deflection: np.ndarray
    rotation: np.ndarray
    element_moments: np.ndarray
    element_shear: np.ndarray
    distributed_load: float
    reactions: dict
    material: Material
    section: object
    solver_info: SolverInfo

    @property
    def x(self) -> np.ndarray:
        return self.mesh.nodes

    @property
    def moment(self) -> np.ndarray:
        """Nodal bending moment [N·m] (left value at the first node, right values elsewhere)."""
        return np.concatenate([[self.element_moments[0, 0]], self.element_moments[:, 1]])

    @property
    def shear(self) -> np.ndarray:
        """Nodal shear force [N] (same convention as :attr:`moment`; ``V = dM/dx``)."""
        return np.concatenate([[self.element_shear[0, 0]], self.element_shear[:, 1]])

    @property
    def tip_deflection(self) -> float:
        """Deflection of the last node (x = L) [m]."""
        return float(self.deflection[-1])

    def sample(self, n_per_element: int = 10) -> dict:
        """Smooth fields along the beam using the element shape functions.

        Returns a dict of arrays: ``x``, ``deflection``, ``moment``, ``shear``,
        ``bending_stress`` and ``von_mises``.
        """
        s = np.linspace(0.0, 1.0, n_per_element + 1)
        q = self.distributed_load
        xs, ws, ms, vs = [], [], [], []
        for e, (n1, n2) in enumerate(self.mesh.elements):
            x1, L = self.mesh.nodes[n1], self.mesh.nodes[n2] - self.mesh.nodes[n1]
            ue = np.array([self.deflection[n1], self.rotation[n1],
                           self.deflection[n2], self.rotation[n2]])
            ss = s if e == 0 else s[1:]
            xs.append(x1 + ss * L)
            ws.append(_hermite(ss, L) @ ue)
            M0, V0 = self.element_moments[e, 0], self.element_shear[e, 0]
            ms.append(M0 + V0 * ss * L + 0.5 * q * (ss * L) ** 2)
            vs.append(V0 + q * ss * L)
        out = {"x": np.concatenate(xs), "deflection": np.concatenate(ws),
               "moment": np.concatenate(ms), "shear": np.concatenate(vs)}
        sec = self.section
        out["bending_stress"] = np.abs(out["moment"]) * sec.c / sec.I
        tau = sec.shear_stress_factor * np.abs(out["shear"]) / sec.area
        out["von_mises"] = np.sqrt(out["bending_stress"] ** 2 + 3.0 * tau**2)
        return out

    @property
    def max_deflection(self) -> float:
        """Signed deflection of largest magnitude along the beam [m]."""
        w = self.sample()["deflection"]
        return float(w[np.argmax(np.abs(w))])

    @property
    def max_moment(self) -> float:
        """Largest |M| [N·m], including interior extrema under distributed load."""
        m = float(np.max(np.abs(self.element_moments)))
        q = self.distributed_load
        if q:
            L = self.mesh.element_lengths
            M0, V0 = self.element_moments[:, 0], self.element_shear[:, 0]
            s_star = -V0 / q
            inside = (s_star > 0) & (s_star < L)
            if np.any(inside):
                m = max(m, float(np.max(np.abs(M0[inside] - V0[inside] ** 2 / (2 * q)))))
        return m

    @property
    def max_bending_stress(self) -> float:
        """Peak extreme-fibre bending stress ``|M|max · c / I`` [Pa]."""
        return self.max_moment * self.section.c / self.section.I

    @property
    def max_von_mises(self) -> float:
        """Conservative screening von Mises stress [Pa]: ``√(σ_b² + 3τ_max²)`` with the
        peak bending and peak transverse-shear stress of a section combined."""
        return max(float(np.max(self.sample()["von_mises"])), self.max_bending_stress)

    @property
    def factor_of_safety(self) -> float:
        """Yield factor of safety ``S_y / σ_vm,max``."""
        vm = self.max_von_mises
        return math.inf if vm == 0 else self.material.yield_strength / vm


# ---------------------------------------------------------------------------
# 2-D plane stress (Q4)
# ---------------------------------------------------------------------------
_GAUSS = 1.0 / math.sqrt(3.0)
_XI = np.array([-1.0, 1.0, 1.0, -1.0])
_ETA = np.array([-1.0, -1.0, 1.0, 1.0])


def plane_stress_matrix(E: float, nu: float) -> np.ndarray:
    """3×3 plane-stress constitutive matrix ``D`` (σ = D ε, Voigt [xx, yy, xy])."""
    return E / (1.0 - nu**2) * np.array([[1.0, nu, 0.0], [nu, 1.0, 0.0],
                                         [0.0, 0.0, 0.5 * (1.0 - nu)]])


def _q4_B(xy: np.ndarray, xi: float, eta: float):
    dN = 0.25 * np.array([_XI * (1 + eta * _ETA), _ETA * (1 + xi * _XI)])   # (2, 4) d/dξ, d/dη
    J = dN @ xy
    detJ = J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]
    if detJ <= 0:
        raise ValueError("element has non-positive Jacobian (check node ordering)")
    dNdx = np.linalg.solve(J, dN)                                           # (2, 4) d/dx, d/dy
    B = np.zeros((3, 8))
    B[0, 0::2] = dNdx[0]
    B[1, 1::2] = dNdx[1]
    B[2, 0::2] = dNdx[1]
    B[2, 1::2] = dNdx[0]
    return B, detJ


def q4_element_stiffness(xy: np.ndarray, D: np.ndarray, thickness: float) -> np.ndarray:
    """8×8 stiffness of a bilinear quad with corner coordinates ``xy`` (4×2, CCW), 2×2 Gauss."""
    ke = np.zeros((8, 8))
    for xi in (-_GAUSS, _GAUSS):
        for eta in (-_GAUSS, _GAUSS):
            B, detJ = _q4_B(xy, xi, eta)
            ke += B.T @ D @ B * detJ * thickness
    return ke


def von_mises_plane_stress(sx, sy, txy):
    """Plane-stress von Mises ``√(σx² − σxσy + σy² + 3τxy²)``."""
    sx, sy, txy = map(np.asarray, (sx, sy, txy))
    return np.sqrt(sx**2 - sx * sy + sy**2 + 3.0 * txy**2)


class PlaneStressModel:
    """2-D linear-elastic plane-stress model on a :class:`~mechsimpy.mesh.RectMesh`.

    Examples
    --------
    >>> from mechsimpy import PlaneStressModel, ALUMINUM_6061_T6
    >>> m = PlaneStressModel.cantilever(0.5, 0.05, 0.025, ALUMINUM_6061_T6, nx=40, ny=4,
    ...                                 tip_force=-2000.0)
    >>> res = m.solve()
    >>> -4.9e-3 < res.tip_deflection < -4.4e-3
    True
    """

    def __init__(self, mesh: RectMesh, material: Material, thickness: float):
        if thickness <= 0:
            raise ValueError("thickness must be positive")
        self.mesh = mesh
        self.material = material
        self.thickness = float(thickness)
        self.fixed: set[int] = set()
        self.forces = np.zeros(2 * mesh.n_nodes)

    @classmethod
    def cantilever(cls, length: float, height: float, thickness: float, material: Material,
                   nx: int, ny: int, tip_force: float = 0.0,
                   distribution: str = "parabolic") -> "PlaneStressModel":
        """Rectangular cantilever centred on y = 0, clamped on the left edge, with a
        transverse ``tip_force`` [N, +up] on the right edge."""
        mesh = rectangle_mesh(length, height, nx, ny, origin=(0.0, -0.5 * height))
        model = cls(mesh, material, thickness)
        model.fix_edge("left")
        if tip_force:
            model.add_edge_load("right", fy=tip_force, distribution=distribution)
        return model

    def fix_nodes(self, nodes, ux: bool = True, uy: bool = True) -> "PlaneStressModel":
        for n in np.atleast_1d(nodes):
            if ux:
                self.fixed.add(2 * int(n))
            if uy:
                self.fixed.add(2 * int(n) + 1)
        return self

    def fix_edge(self, edge: str, ux: bool = True, uy: bool = True) -> "PlaneStressModel":
        return self.fix_nodes(self.mesh.edge_nodes(edge), ux, uy)

    def add_nodal_force(self, node: int, fx: float = 0.0, fy: float = 0.0) -> "PlaneStressModel":
        self.forces[2 * node] += fx
        self.forces[2 * node + 1] += fy
        return self

    def add_edge_load(self, edge: str, fx: float = 0.0, fy: float = 0.0,
                      distribution: str = "uniform") -> "PlaneStressModel":
        """Apply total forces ``fx``, ``fy`` [N] along an edge as consistent nodal loads.

        ``distribution="uniform"`` spreads the load evenly; ``"parabolic"`` uses
        ``t(s) ∝ s(S − s)``, the shear distribution of the exact end-loaded
        cantilever (zero at the free surfaces).
        """
        nodes = self.mesh.edge_nodes(edge)
        pts = self.mesh.nodes[nodes]
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        S = s[-1]
        if distribution == "uniform":
            shape = lambda t: np.full_like(t, 1.0 / S)  # noqa: E731
        elif distribution == "parabolic":
            shape = lambda t: 6.0 * t * (S - t) / S**3  # noqa: E731
        else:
            raise ValueError("distribution must be 'uniform' or 'parabolic'")
        g = np.array([-_GAUSS, _GAUSS])
        w = np.zeros(nodes.size)
        for k in range(nodes.size - 1):               # 2-point Gauss: exact for cubic integrands
            a, b = s[k], s[k + 1]
            t = 0.5 * (a + b) + 0.5 * (b - a) * g
            phi = shape(t) * 0.5 * (b - a)
            n2 = (t - a) / (b - a)
            w[k] += np.sum(phi * (1 - n2))
            w[k + 1] += np.sum(phi * n2)
        for n, wk in zip(nodes, w):
            self.add_nodal_force(int(n), fx * wk, fy * wk)
        return self

    def assemble(self):
        """Global sparse stiffness ``K`` (CSR) and load vector ``F``."""
        mesh = self.mesh
        D = plane_stress_matrix(self.material.E, self.material.nu)
        ndof = 2 * mesh.n_nodes
        ne = mesh.n_elements
        rows = np.empty((ne, 64), dtype=np.int64)
        cols = np.empty((ne, 64), dtype=np.int64)
        vals = np.empty((ne, 64))
        for e, conn in enumerate(mesh.elements):
            ke = q4_element_stiffness(mesh.nodes[conn], D, self.thickness)
            dofs = np.empty(8, dtype=np.int64)
            dofs[0::2], dofs[1::2] = 2 * conn, 2 * conn + 1
            rows[e], cols[e], vals[e] = np.repeat(dofs, 8), np.tile(dofs, 8), ke.ravel()
        K = sp.csr_matrix((vals.ravel(), (rows.ravel(), cols.ravel())), shape=(ndof, ndof))
        return K, self.forces.copy()

    def solve(self, method: str = "direct", **solver_kwargs) -> "PlaneStressResult":
        """Solve and recover element-centroid stresses, nodal von Mises and reactions."""
        if not self.fixed:
            raise ValueError("no displacement constraints (rigid-body motion)")
        K, F = self.assemble()
        fixed = np.array(sorted(self.fixed), dtype=int)
        free = np.setdiff1d(np.arange(F.size), fixed)
        u = np.zeros(F.size)
        u[free], info = _solve(K[free][:, free], F[free], method=method, **solver_kwargs)
        R = K @ u - F
        R[free] = 0.0

        mesh = self.mesh
        D = plane_stress_matrix(self.material.E, self.material.nu)
        stress = np.empty((mesh.n_elements, 3))
        for e, conn in enumerate(mesh.elements):
            B, _ = _q4_B(mesh.nodes[conn], 0.0, 0.0)
            ue = np.empty(8)
            ue[0::2], ue[1::2] = u[2 * conn], u[2 * conn + 1]
            stress[e] = D @ (B @ ue)
        vm_e = von_mises_plane_stress(stress[:, 0], stress[:, 1], stress[:, 2])
        acc = np.zeros(mesh.n_nodes)
        cnt = np.zeros(mesh.n_nodes)
        np.add.at(acc, mesh.elements.ravel(), np.repeat(vm_e, 4))
        np.add.at(cnt, mesh.elements.ravel(), 1.0)
        return PlaneStressResult(mesh=mesh, displacement=u.reshape(-1, 2), element_stress=stress,
                                 element_von_mises=vm_e, nodal_von_mises=acc / cnt,
                                 reactions=R.reshape(-1, 2), material=self.material,
                                 solver_info=info)


@dataclass
class PlaneStressResult:
    """Solution of a :class:`PlaneStressModel`.

    ``displacement`` and ``reactions`` are ``(n_nodes, 2)``; ``element_stress`` is
    ``(n_elements, 3)`` = ``[σx, σy, τxy]`` at element centroids [Pa].
    """

    mesh: RectMesh
    displacement: np.ndarray
    element_stress: np.ndarray
    element_von_mises: np.ndarray
    nodal_von_mises: np.ndarray
    reactions: np.ndarray
    material: Material
    solver_info: SolverInfo

    def edge_displacement(self, edge: str) -> np.ndarray:
        """Mean ``(ux, uy)`` of the nodes on an edge [m]."""
        return self.displacement[self.mesh.edge_nodes(edge)].mean(axis=0)

    @property
    def tip_deflection(self) -> float:
        """Mean vertical displacement of the right edge [m]."""
        return float(self.edge_displacement("right")[1])

    @property
    def max_von_mises(self) -> float:
        """Largest element-centroid von Mises stress [Pa]."""
        return float(np.max(self.element_von_mises))

    @property
    def factor_of_safety(self) -> float:
        vm = self.max_von_mises
        return math.inf if vm == 0 else self.material.yield_strength / vm

    def deformed_nodes(self, scale: float = 1.0) -> np.ndarray:
        """Node coordinates displaced by ``scale × u`` (for plotting)."""
        return self.mesh.nodes + scale * self.displacement


# ---------------------------------------------------------------------------
# Mesh convergence
# ---------------------------------------------------------------------------
@dataclass
class ConvergenceStudy:
    """Result of :func:`mesh_convergence`."""

    sizes: np.ndarray
    dofs: np.ndarray
    values: np.ndarray
    reference: float | None = None
    results: list = field(default_factory=list, repr=False)

    @property
    def relative_change(self) -> np.ndarray:
        """``|v_k − v_{k−1}| / |v_k|`` (NaN for the first entry)."""
        v = self.values
        out = np.full(v.size, np.nan)
        out[1:] = np.abs(np.diff(v)) / np.abs(v[1:])
        return out

    @property
    def relative_error(self) -> np.ndarray | None:
        """``|v − reference| / |reference|`` if a reference value was given."""
        if self.reference is None:
            return None
        return np.abs(self.values - self.reference) / abs(self.reference)

    def converged(self, rtol: float = 1e-3) -> bool:
        """True if the last refinement changed the value by less than ``rtol``."""
        return bool(self.values.size > 1 and self.relative_change[-1] < rtol)

    def table(self, label: str = "value", scale: float = 1.0) -> str:
        head = f"{'size':>6} {'free DOFs':>10} {label:>14} {'rel. change':>12}"
        if self.reference is not None:
            head += f" {'rel. error':>11}"
        lines = [head, "-" * len(head)]
        err = self.relative_error
        for k, (n, d, v, c) in enumerate(zip(self.sizes, self.dofs, self.values,
                                             self.relative_change)):
            row = f"{n:>6d} {d:>10d} {v * scale:>14.6g} {'-' if np.isnan(c) else f'{c:.3e}':>12}"
            if err is not None:
                row += f" {err[k]:>11.3e}"
            lines.append(row)
        return "\n".join(lines)


def mesh_convergence(factory: Callable[[int], object], sizes: Sequence[int],
                     quantity: Callable[[object], float], reference: float | None = None,
                     method: str = "direct", **solver_kwargs) -> ConvergenceStudy:
    """Run a mesh-refinement study.

    Parameters
    ----------
    factory : callable
        ``factory(size)`` returns a fresh model (``BeamModel`` or ``PlaneStressModel``).
    sizes : sequence of int
        Refinement parameter for each run (e.g. number of elements along the length).
    quantity : callable
        Extracts the monitored scalar from a result, e.g. ``lambda r: r.tip_deflection``.
    reference : float, optional
        Analytical value for error reporting.
    """
    vals, dofs, results = [], [], []
    for n in sizes:
        res = factory(int(n)).solve(method=method, **solver_kwargs)
        results.append(res)
        vals.append(float(quantity(res)))
        dofs.append(res.solver_info.n)
    return ConvergenceStudy(np.asarray(sizes, dtype=int), np.asarray(dofs, dtype=int),
                            np.asarray(vals), reference, results)
