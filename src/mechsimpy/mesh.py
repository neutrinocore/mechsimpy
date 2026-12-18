"""Structured meshes for beams (1-D) and rectangular plates (2-D), plus CSV/VTK export.

Node numbering for :class:`RectMesh` runs column-by-column (``node = i·(ny+1) + j``
with ``i`` along x, ``j`` along y) so long slender domains give a narrow
stiffness-matrix bandwidth.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np

__all__ = ["BeamMesh", "RectMesh", "beam_mesh", "rectangle_mesh", "export_csv", "export_vtk"]


@dataclass(frozen=True)
class BeamMesh:
    """1-D mesh: ``nodes`` are x-coordinates, ``elements`` are ``(n_elements, 2)`` node pairs."""

    nodes: np.ndarray
    elements: np.ndarray

    @property
    def n_nodes(self) -> int:
        return int(self.nodes.size)

    @property
    def n_elements(self) -> int:
        return int(self.elements.shape[0])

    @property
    def element_lengths(self) -> np.ndarray:
        return self.nodes[self.elements[:, 1]] - self.nodes[self.elements[:, 0]]


@dataclass(frozen=True)
class RectMesh:
    """Structured mesh of bilinear quadrilaterals on a rectangle.

    ``nodes`` is ``(n_nodes, 2)``; ``elements`` is ``(n_elements, 4)`` with
    counter-clockwise connectivity (bottom-left, bottom-right, top-right, top-left).
    """

    nodes: np.ndarray
    elements: np.ndarray
    nx: int
    ny: int
    lx: float
    ly: float
    origin: tuple[float, float] = (0.0, 0.0)

    @property
    def n_nodes(self) -> int:
        return int(self.nodes.shape[0])

    @property
    def n_elements(self) -> int:
        return int(self.elements.shape[0])

    def node_index(self, i: int, j: int) -> int:
        """Index of the node in column ``i`` (0..nx) and row ``j`` (0..ny)."""
        return i * (self.ny + 1) + j

    def edge_nodes(self, edge: str) -> np.ndarray:
        """Node indices on ``"left"``, ``"right"``, ``"bottom"`` or ``"top"``, ordered
        by increasing coordinate along the edge."""
        if edge == "left":
            return np.array([self.node_index(0, j) for j in range(self.ny + 1)])
        if edge == "right":
            return np.array([self.node_index(self.nx, j) for j in range(self.ny + 1)])
        if edge == "bottom":
            return np.array([self.node_index(i, 0) for i in range(self.nx + 1)])
        if edge == "top":
            return np.array([self.node_index(i, self.ny) for i in range(self.nx + 1)])
        raise ValueError(f"unknown edge {edge!r}")

    def element_centroids(self) -> np.ndarray:
        return self.nodes[self.elements].mean(axis=1)


def beam_mesh(length: float, n_elements: int, *, include=None) -> BeamMesh:
    """Uniform 1-D mesh on ``[0, length]`` with ``n_elements`` elements.

    ``include`` is an optional list of extra x-positions (e.g. load points) that
    are merged into the node set so loads and supports can sit exactly on nodes.
    """
    if length <= 0:
        raise ValueError("length must be positive")
    if int(n_elements) != n_elements or n_elements < 1:
        raise ValueError("n_elements must be a positive integer")
    x = np.linspace(0.0, length, int(n_elements) + 1)
    if include is not None:
        extra = np.asarray(include, dtype=float).ravel()
        if np.any((extra < 0) | (extra > length)):
            raise ValueError("include points must lie within [0, length]")
        x = np.unique(np.concatenate([x, extra]))
        # drop near-duplicates created by round-off
        keep = np.concatenate([[True], np.diff(x) > 1e-12 * length])
        x = x[keep]
    elements = np.column_stack([np.arange(x.size - 1), np.arange(1, x.size)])
    return BeamMesh(x, elements)


def rectangle_mesh(lx: float, ly: float, nx: int, ny: int,
                   origin: tuple[float, float] = (0.0, 0.0)) -> RectMesh:
    """Structured ``nx × ny`` quad mesh of the rectangle ``[x0, x0+lx] × [y0, y0+ly]``."""
    if lx <= 0 or ly <= 0:
        raise ValueError("lx and ly must be positive")
    if nx < 1 or ny < 1:
        raise ValueError("nx and ny must be >= 1")
    x0, y0 = origin
    xs = x0 + np.linspace(0.0, lx, nx + 1)
    ys = y0 + np.linspace(0.0, ly, ny + 1)
    X, Y = np.meshgrid(xs, ys, indexing="ij")          # shape (nx+1, ny+1)
    nodes = np.column_stack([X.ravel(), Y.ravel()])     # index = i*(ny+1)+j
    i, j = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    i, j = i.ravel(), j.ravel()
    n0 = i * (ny + 1) + j
    elements = np.column_stack([n0, n0 + ny + 1, n0 + ny + 2, n0 + 1])
    return RectMesh(nodes, elements, nx, ny, float(lx), float(ly), (float(x0), float(y0)))


# ---------------------------------------------------------------------------
# Export helpers
# ---------------------------------------------------------------------------
def export_csv(path, coords, **fields) -> Path:
    """Write node coordinates and per-node fields to CSV.

    ``coords`` is ``(n,)`` (1-D, column ``x``) or ``(n, 2|3)``; each keyword is an
    ``(n,)`` array written as its own column.

    Example: ``export_csv("beam.csv", res.x, deflection=res.deflection)``
    """
    path = Path(path)
    coords = np.asarray(coords, dtype=float)
    if coords.ndim == 1:
        coords = coords[:, None]
    names = ["x", "y", "z"][: coords.shape[1]]
    cols = [coords[:, k] for k in range(coords.shape[1])]
    for name, val in fields.items():
        val = np.asarray(val, dtype=float)
        if val.shape != (coords.shape[0],):
            raise ValueError(f"field {name!r} must have shape ({coords.shape[0]},)")
        names.append(name)
        cols.append(val)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, np.column_stack(cols), delimiter=",", header=",".join(names),
               comments="", fmt="%.10g")
    return path


def _vtk_data_block(data: Mapping[str, np.ndarray], n: int) -> list[str]:
    out = []
    for name, val in data.items():
        val = np.asarray(val, dtype=float)
        safe = name.replace(" ", "_")
        if val.shape == (n,):
            out.append(f"SCALARS {safe} double 1")
            out.append("LOOKUP_TABLE default")
            out.extend(f"{v:.10g}" for v in val)
        elif val.ndim == 2 and val.shape[0] == n and val.shape[1] in (2, 3):
            if val.shape[1] == 2:
                val = np.column_stack([val, np.zeros(n)])
            out.append(f"VECTORS {safe} double")
            out.extend(f"{a:.10g} {b:.10g} {c:.10g}" for a, b, c in val)
        else:
            raise ValueError(f"field {name!r} has unsupported shape {val.shape}")
    return out


def export_vtk(path, mesh: BeamMesh | RectMesh, point_data: Mapping[str, np.ndarray] | None = None,
               cell_data: Mapping[str, np.ndarray] | None = None,
               title: str = "MechSimPy result") -> Path:
    """Write a legacy ASCII ``.vtk`` unstructured grid readable by ParaView/VisIt.

    Scalars are ``(n,)`` arrays; vectors are ``(n, 2)`` or ``(n, 3)``.
    """
    path = Path(path)
    if isinstance(mesh, BeamMesh):
        pts = np.column_stack([mesh.nodes, np.zeros(mesh.n_nodes), np.zeros(mesh.n_nodes)])
        cells, ctype = mesh.elements, 3     # VTK_LINE
    elif isinstance(mesh, RectMesh):
        pts = np.column_stack([mesh.nodes, np.zeros(mesh.n_nodes)])
        cells, ctype = mesh.elements, 9     # VTK_QUAD
    else:
        raise TypeError("mesh must be a BeamMesh or RectMesh")
    npts, ncell, nper = pts.shape[0], cells.shape[0], cells.shape[1]
    lines = ["# vtk DataFile Version 3.0", title[:255], "ASCII", "DATASET UNSTRUCTURED_GRID",
             f"POINTS {npts} double"]
    lines.extend(f"{a:.10g} {b:.10g} {c:.10g}" for a, b, c in pts)
    lines.append(f"CELLS {ncell} {ncell * (nper + 1)}")
    lines.extend(f"{nper} " + " ".join(str(int(v)) for v in c) for c in cells)
    lines.append(f"CELL_TYPES {ncell}")
    lines.extend([str(ctype)] * ncell)
    if point_data:
        lines.append(f"POINT_DATA {npts}")
        lines.extend(_vtk_data_block(point_data, npts))
    if cell_data:
        lines.append(f"CELL_DATA {ncell}")
        lines.extend(_vtk_data_block(cell_data, ncell))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return path
