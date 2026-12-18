"""Finite-element results against analytical beam theory."""

import numpy as np
import pytest

from mechsimpy import (
    ALUMINUM_6061_T6 as AL,
    BeamModel,
    PlaneStressModel,
    RectangularSection,
    STEEL_A36,
    CircularSection,
    mesh_convergence,
)
from mechsimpy.fem import beam_element_stiffness, plane_stress_matrix, q4_element_stiffness

L, B, H, P = 0.5, 0.025, 0.05, 2000.0          # m, m, m, N
SEC = RectangularSection(B, H)
EI = AL.E * SEC.I


def cantilever(n=20, method="direct"):
    return (BeamModel(L, AL, SEC, n).add_support(0.0, "fixed")
            .add_point_load(L, force=-P).solve(method=method))


def test_section_properties():
    assert SEC.I == pytest.approx(B * H**3 / 12)
    assert SEC.section_modulus == pytest.approx(B * H**2 / 6)
    c = CircularSection(0.02)
    assert c.I == pytest.approx(np.pi * 0.02**4 / 64)
    assert AL.G == pytest.approx(AL.E / (2 * 1.33))


def test_element_stiffness_symmetric_and_rigid_body_free():
    k = beam_element_stiffness(AL.E, SEC.I, 0.1)
    assert np.allclose(k, k.T)
    # rigid translation and rigid rotation produce no nodal forces
    assert np.allclose(k @ [1, 0, 1, 0], 0)
    assert np.allclose(k @ [0, 1, 0.1, 1], 0, atol=1e-6 * np.abs(k).max())


@pytest.mark.parametrize("n", [1, 4, 25])
def test_cantilever_tip_deflection_equals_PL3_over_3EI(n):
    res = cantilever(n)
    assert res.tip_deflection == pytest.approx(-P * L**3 / (3 * EI), rel=1e-9)
    assert res.rotation[-1] == pytest.approx(-P * L**2 / (2 * EI), rel=1e-9)


def test_cantilever_deflection_curve_matches_cubic():
    res = cantilever(10)
    x = res.x
    exact = -P * x**2 * (3 * L - x) / (6 * EI)
    assert np.allclose(res.deflection, exact, rtol=1e-9, atol=1e-15)
    s = res.sample(8)
    exact_s = -P * s["x"] ** 2 * (3 * L - s["x"]) / (6 * EI)
    assert np.allclose(s["deflection"], exact_s, rtol=1e-9, atol=1e-15)


def test_cantilever_moment_stress_reactions():
    res = cantilever(16)
    assert res.moment[0] == pytest.approx(-P * L)            # hogging at the wall
    assert res.moment[-1] == pytest.approx(0.0, abs=1e-6)
    assert np.allclose(res.moment, -P * (L - res.x), atol=1e-6)
    sigma = P * L * SEC.c / SEC.I                            # 96 MPa
    assert res.max_bending_stress == pytest.approx(sigma)
    assert res.max_bending_stress == pytest.approx(96e6)
    force, moment = res.reactions[0.0]
    assert force == pytest.approx(P)
    assert moment == pytest.approx(P * L)
    assert res.max_von_mises >= res.max_bending_stress
    assert res.factor_of_safety == pytest.approx(AL.yield_strength / res.max_von_mises)


def test_cantilever_uniform_load():
    q = -800.0
    res = BeamModel(L, AL, SEC, 6).add_support(0, "fixed").add_distributed_load(q).solve()
    assert res.tip_deflection == pytest.approx(q * L**4 / (8 * EI), rel=1e-9)
    assert res.moment[0] == pytest.approx(q * L**2 / 2)


def test_simply_supported_center_load_and_udl():
    span = 1.2
    sec = RectangularSection(0.03, 0.06)
    ei = STEEL_A36.E * sec.I
    r = (BeamModel(span, STEEL_A36, sec, 7).add_support(0, "pinned").add_support(span, "roller")
         .add_point_load(span / 2, force=-1500.0).solve())            # load node is inserted
    assert r.max_deflection == pytest.approx(-1500.0 * span**3 / (48 * ei), rel=1e-9)
    assert r.max_moment == pytest.approx(1500.0 * span / 4)
    assert sum(f for f, _ in r.reactions.values()) == pytest.approx(1500.0)

    q = -3000.0
    r = (BeamModel(span, STEEL_A36, sec, 8).add_support(0, "pinned").add_support(span, "roller")
         .add_distributed_load(q).solve())
    assert r.max_deflection == pytest.approx(5 * q * span**4 / (384 * ei), rel=1e-9)
    assert r.max_moment == pytest.approx(abs(q) * span**2 / 8)


def test_interior_moment_extremum_between_nodes():
    # 3 elements: midspan is not a node, yet max |M| = qL^2/8 must be found exactly
    span, q = 1.0, -1000.0
    r = (BeamModel(span, AL, SEC, 3).add_support(0, "pinned").add_support(span, "roller")
         .add_distributed_load(q).solve())
    assert r.max_moment == pytest.approx(abs(q) * span**2 / 8)


def test_fixed_fixed_center_load():
    r = (BeamModel(L, AL, SEC, 10).add_support(0, "fixed").add_support(L, "fixed")
         .add_point_load(L / 2, force=-P).solve())
    assert r.max_deflection == pytest.approx(-P * L**3 / (192 * EI), rel=1e-9)
    assert r.max_moment == pytest.approx(P * L / 8)


def test_cg_matches_direct():
    d, c = cantilever(40, "direct"), cantilever(40, "cg")
    assert c.solver_info.converged
    assert c.solver_info.iterations > 0
    assert np.allclose(c.deflection, d.deflection, rtol=1e-7, atol=1e-12)


def test_unsupported_beam_raises():
    with pytest.raises(ValueError):
        BeamModel(L, AL, SEC, 4).add_point_load(L, force=-1).solve()
    with pytest.raises(ValueError, match="mechanism"):
        BeamModel(L, AL, SEC, 4).add_support(0, "pinned").add_point_load(L, force=-1).solve()


def test_beam_mesh_convergence_study():
    study = mesh_convergence(lambda n: BeamModel(L, AL, SEC, n).add_support(0, "fixed")
                             .add_distributed_load(-800.0),
                             [2, 4, 8, 16], quantity=lambda r: r.tip_deflection,
                             reference=-800.0 * L**4 / (8 * EI))
    assert np.all(study.relative_error < 1e-9)
    assert list(study.dofs) == [4, 8, 16, 32]
    assert "rel. error" in study.table()


# --- 2-D plane stress --------------------------------------------------------
def test_plane_stress_matrix_and_q4_rigid_body_modes():
    D = plane_stress_matrix(AL.E, AL.nu)
    assert D[0, 0] == pytest.approx(AL.E / (1 - AL.nu**2))
    xy = np.array([[0, 0], [0.02, 0], [0.02, 0.01], [0, 0.01]], float)
    ke = q4_element_stiffness(xy, D, 0.01)
    assert np.allclose(ke, ke.T)
    eig = np.linalg.eigvalsh(ke)
    assert np.sum(np.abs(eig) < 1e-8 * eig.max()) == 3       # 2 translations + 1 rotation


def test_plane_stress_patch_test_uniform_tension():
    # uniform traction on a free bar must give exactly uniform sigma_x = F / A
    m = PlaneStressModel.cantilever(0.2, 0.04, 0.01, AL, nx=6, ny=3)
    m.fixed.clear()
    left = m.mesh.edge_nodes("left")
    m.fix_nodes(left, ux=True, uy=False)
    m.fix_nodes(left[0], ux=True, uy=True)
    m.add_edge_load("right", fx=1000.0, distribution="uniform")
    r = m.solve()
    assert np.allclose(r.element_stress[:, 0], 1000.0 / (0.04 * 0.01), rtol=1e-8)
    assert np.allclose(r.element_stress[:, 1:], 0.0, atol=1e-3)
    assert r.edge_displacement("right")[0] == pytest.approx(1000.0 * 0.2 / (AL.E * 0.04 * 0.01))


def test_plane_stress_cantilever_converges_to_beam_theory():
    timoshenko = -(P * L**3 / (3 * EI) + P * L / (5 / 6 * AL.G * SEC.area))
    study = mesh_convergence(
        lambda n: PlaneStressModel.cantilever(L, H, B, AL, nx=n, ny=max(1, n // 10), tip_force=-P),
        [10, 20, 40, 80], quantity=lambda r: r.tip_deflection, reference=timoshenko)
    err = study.relative_error
    assert np.all(np.diff(err) < 0)                     # monotonic convergence
    assert err[-1] < 0.015                              # within 1.5 % at 80 x 8
    r = study.results[-1]
    assert np.sum(r.reactions[:, 1]) == pytest.approx(P, rel=1e-8)


def test_plane_stress_bending_stress_mid_span():
    m = PlaneStressModel.cantilever(L, H, B, AL, nx=80, ny=8, tip_force=-P)
    r = m.solve()
    c = r.mesh.element_centroids()
    # top-row element nearest x = L/2: sigma_x = -M y / I with M = -P (L - x)
    k = np.argmin(np.abs(c[:, 0] - L / 2) + np.abs(c[:, 1] - c[:, 1].max()))
    x, y = c[k]
    expected = P * (L - x) * y / SEC.I
    assert r.element_stress[k, 0] == pytest.approx(expected, rel=0.03)


def test_plane_stress_cg_matches_direct():
    m = PlaneStressModel.cantilever(L, H, B, AL, nx=20, ny=2, tip_force=-P)
    d = m.solve("direct")
    c = m.solve("cg", tol=1e-12)
    assert c.solver_info.converged
    assert np.allclose(c.displacement, d.displacement, rtol=1e-6, atol=1e-12)
