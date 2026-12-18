"""MechSimPy — spur-gear kinematics and introductory finite-element analysis.

Modules
-------
kinematics : involute spur-gear geometry, meshes and compound gear trains
fem        : Euler–Bernoulli beam and Q4 plane-stress finite-element models
mesh       : structured beam/plate meshes and CSV/VTK export
solvers    : direct and conjugate-gradient linear solvers with diagnostics
"""

from .kinematics import (
    GearStage,
    GearTrain,
    GearTrainResult,
    ShaftState,
    SpurGear,
    center_distance,
    contact_ratio,
    gear_ratio,
    involute,
    min_teeth_no_undercut,
    output_speed,
    output_torque,
    pitch_line_velocity,
    shaft_power,
    undercut_limit,
)
from .fem import (
    ALUMINUM_6061_T6,
    STEEL_A36,
    BeamModel,
    BeamResult,
    CircularSection,
    ConvergenceStudy,
    Material,
    PlaneStressModel,
    PlaneStressResult,
    RectangularSection,
    mesh_convergence,
)
from .mesh import BeamMesh, RectMesh, beam_mesh, export_csv, export_vtk, rectangle_mesh
from .solvers import SolverInfo, conjugate_gradient, direct_solve

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # kinematics
    "SpurGear", "GearStage", "GearTrain", "GearTrainResult", "ShaftState",
    "center_distance", "contact_ratio", "gear_ratio", "involute", "min_teeth_no_undercut",
    "output_speed", "output_torque", "pitch_line_velocity", "shaft_power", "undercut_limit",
    # fem
    "Material", "ALUMINUM_6061_T6", "STEEL_A36", "RectangularSection", "CircularSection",
    "BeamModel", "BeamResult", "PlaneStressModel", "PlaneStressResult",
    "ConvergenceStudy", "mesh_convergence",
    # mesh
    "BeamMesh", "RectMesh", "beam_mesh", "rectangle_mesh", "export_csv", "export_vtk",
    # solvers
    "SolverInfo", "direct_solve", "conjugate_gradient",
]
