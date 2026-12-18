"""Mesh generation, export helpers and linear solvers."""

import numpy as np
import pytest
import scipy.sparse as sp

from mechsimpy import (
    beam_mesh,
    conjugate_gradient,
    direct_solve,
    export_csv,
    export_vtk,
    rectangle_mesh,
)
from mechsimpy.solvers import solve


def test_beam_mesh_with_included_points():
    m = beam_mesh(1.0, 4, include=[0.3, 0.5])
    assert np.allclose(m.nodes, [0, 0.25, 0.3, 0.5, 0.75, 1.0])
    assert m.n_elements == 5
    assert np.isclose(m.element_lengths.sum(), 1.0)
    with pytest.raises(ValueError):
        beam_mesh(1.0, 0)


def test_rectangle_mesh_layout_and_ccw_elements():
    m = rectangle_mesh(2.0, 1.0, nx=4, ny=2)
    assert m.n_nodes == 15 and m.n_elements == 8
    assert np.allclose(m.nodes[m.node_index(4, 2)], [2.0, 1.0])
    xy = m.nodes[m.elements]
    area = 0.5 * np.sum(xy[:, :, 0] * np.roll(xy[:, :, 1], -1, 1)
                        - np.roll(xy[:, :, 0], -1, 1) * xy[:, :, 1], axis=1)
    assert np.allclose(area, 0.25)                         # positive → counter-clockwise
    assert list(m.edge_nodes("left")) == [0, 1, 2]
    assert np.allclose(m.nodes[m.edge_nodes("right")][:, 0], 2.0)


def test_export_csv_and_vtk(tmp_path):
    bm = beam_mesh(1.0, 3)
    p = export_csv(tmp_path / "beam.csv", bm.nodes, w=np.arange(4.0))
    rows = np.loadtxt(p, delimiter=",", skiprows=1)
    assert rows.shape == (4, 2)
    assert p.read_text().splitlines()[0] == "x,w"

    rm = rectangle_mesh(1.0, 0.5, 2, 1)
    v = export_vtk(tmp_path / "plate.vtk", rm,
                   point_data={"u": np.ones((rm.n_nodes, 2)), "vm": np.zeros(rm.n_nodes)},
                   cell_data={"sx": np.arange(rm.n_elements, dtype=float)})
    text = v.read_text()
    assert "DATASET UNSTRUCTURED_GRID" in text
    assert f"POINTS {rm.n_nodes} double" in text
    assert "CELL_TYPES 2" in text and "VECTORS u double" in text and "SCALARS sx double 1" in text


def _spd(n, seed=0):
    rng = np.random.default_rng(seed)
    M = rng.standard_normal((n, n))
    return M @ M.T + n * np.eye(n), rng.standard_normal(n)


def test_direct_dense_and_sparse():
    A, b = _spd(30)
    x, info = direct_solve(A, b)
    assert np.allclose(A @ x, b)
    assert info.converged and info.relative_residual < 1e-12
    xs, _ = direct_solve(sp.csr_matrix(A), b)
    assert np.allclose(xs, x)


def test_cg_converges_with_history():
    A, b = _spd(60, seed=1)
    x, info = conjugate_gradient(sp.csr_matrix(A), b, tol=1e-12)
    assert info.converged
    assert np.allclose(x, np.linalg.solve(A, b), rtol=1e-8)
    assert len(info.history) == info.iterations + 1
    assert info.history[-1] < 1e-12


def test_cg_reports_non_convergence():
    A, b = _spd(50, seed=2)
    _, info = conjugate_gradient(A, b, tol=1e-14, maxiter=3, preconditioner=None)
    assert not info.converged and info.iterations == 3


def test_singular_and_indefinite_detection():
    A = np.array([[1.0, 1.0], [1.0, 1.0]])
    with pytest.raises(np.linalg.LinAlgError):
        direct_solve(sp.csr_matrix(A), np.array([1.0, 2.0]))
    with pytest.raises(np.linalg.LinAlgError):
        conjugate_gradient(np.array([[1.0, 0], [0, -1.0]]), np.array([1.0, 1.0]),
                           preconditioner=None)


def test_dispatch():
    A, b = _spd(10)
    for method in ("direct", "cg"):
        x, info = solve(A, b, method=method)
        assert info.method == method
        assert np.allclose(A @ x, b, atol=1e-8)
    with pytest.raises(ValueError):
        solve(A, b, method="gauss")
