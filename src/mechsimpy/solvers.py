"""Linear solver wrappers with convergence diagnostics.

Both solvers accept a dense ``numpy`` array or any ``scipy.sparse`` matrix and
return ``(x, SolverInfo)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.linalg
import scipy.sparse as sp
import scipy.sparse.linalg as spla

__all__ = ["SolverInfo", "direct_solve", "conjugate_gradient", "solve"]


@dataclass
class SolverInfo:
    """Diagnostics returned by every solver.

    Attributes
    ----------
    method : str
        ``"direct"`` or ``"cg"``.
    converged : bool
        Whether the requested tolerance was reached (always True for a successful direct solve).
    iterations : int
        CG iterations performed (0 for direct).
    relative_residual : float
        ``‖b − A x‖ / ‖b‖`` of the returned solution, recomputed explicitly.
    n : int
        System size.
    nnz : int
        Stored non-zeros of ``A``.
    history : list[float]
        Relative residual after each CG iteration (empty for direct).
    """

    method: str
    converged: bool
    iterations: int
    relative_residual: float
    n: int
    nnz: int
    history: list[float] = field(default_factory=list)

    def __str__(self) -> str:
        state = "converged" if self.converged else "NOT converged"
        return (f"{self.method} solve ({state}): n={self.n}, nnz={self.nnz}, "
                f"iterations={self.iterations}, relative residual={self.relative_residual:.3e}")


def _nnz(A) -> int:
    return int(A.nnz) if sp.issparse(A) else int(np.count_nonzero(A))


def _rel_residual(A, x, b) -> float:
    bn = np.linalg.norm(b)
    r = np.linalg.norm(b - A @ x)
    return float(r / bn) if bn > 0 else float(r)


def direct_solve(A, b):
    """Solve ``A x = b`` with a direct factorisation.

    Sparse matrices use ``scipy.sparse.linalg.spsolve`` (SuperLU); dense matrices
    use LU via ``scipy.linalg.solve``.  Raises ``numpy.linalg.LinAlgError`` if the
    system is singular (e.g. an under-constrained structure).
    """
    b = np.asarray(b, dtype=float)
    if sp.issparse(A):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("error", spla.MatrixRankWarning)
            try:
                x = spla.spsolve(sp.csc_matrix(A), b)
            except spla.MatrixRankWarning as exc:
                raise np.linalg.LinAlgError("matrix is singular (check boundary conditions)") from exc
    else:
        try:
            x = scipy.linalg.solve(np.asarray(A, dtype=float), b)
        except scipy.linalg.LinAlgError as exc:
            raise np.linalg.LinAlgError("matrix is singular (check boundary conditions)") from exc
    x = np.asarray(x, dtype=float)
    if not np.all(np.isfinite(x)):
        raise np.linalg.LinAlgError("solution is not finite (singular or ill-conditioned matrix)")
    info = SolverInfo("direct", True, 0, _rel_residual(A, x, b), b.size, _nnz(A))
    return x, info


def conjugate_gradient(A, b, x0=None, *, tol: float = 1e-10, maxiter: int | None = None,
                       preconditioner: str | None = "jacobi"):
    """Preconditioned Conjugate Gradient for symmetric positive-definite ``A``.

    Parameters
    ----------
    A : (n, n) array or sparse matrix (SPD)
    b : (n,) array
    x0 : (n,) array, optional
        Initial guess (default zeros).
    tol : float
        Stop when ``‖r_k‖ / ‖b‖ < tol``.
    maxiter : int, optional
        Iteration cap (default ``10 n``).
    preconditioner : {"jacobi", None}
        Diagonal (Jacobi) scaling greatly helps FE matrices that mix
        translational and rotational DOFs.

    Returns
    -------
    x, SolverInfo
        ``info.converged`` is False if ``maxiter`` was hit; ``info.history`` holds the
        relative residual at every iteration for convergence plots.
    """
    b = np.asarray(b, dtype=float)
    n = b.size
    if sp.issparse(A):
        A = sp.csr_matrix(A)
    else:
        A = np.asarray(A, dtype=float)
    maxiter = 10 * n if maxiter is None else int(maxiter)
    x = np.zeros(n) if x0 is None else np.array(x0, dtype=float)

    if preconditioner == "jacobi":
        d = np.asarray(A.diagonal(), dtype=float)
        if np.any(d <= 0):
            raise np.linalg.LinAlgError("Jacobi preconditioner needs a positive diagonal")
        minv = 1.0 / d
    elif preconditioner is None:
        minv = np.ones(n)
    else:
        raise ValueError(f"unknown preconditioner {preconditioner!r}")

    bnorm = np.linalg.norm(b)
    if bnorm == 0.0:
        return np.zeros(n), SolverInfo("cg", True, 0, 0.0, n, _nnz(A), [0.0])

    r = b - A @ x
    z = minv * r
    p = z.copy()
    rz = r @ z
    history = [float(np.linalg.norm(r) / bnorm)]
    converged = history[0] < tol
    k = 0
    while not converged and k < maxiter:
        k += 1
        Ap = A @ p
        pAp = p @ Ap
        if pAp <= 0:
            raise np.linalg.LinAlgError("matrix is not positive definite (p·Ap <= 0)")
        alpha = rz / pAp
        x += alpha * p
        r -= alpha * Ap
        rel = float(np.linalg.norm(r) / bnorm)
        history.append(rel)
        if rel < tol:
            converged = True
            break
        z = minv * r
        rz_new = r @ z
        p = z + (rz_new / rz) * p
        rz = rz_new

    info = SolverInfo("cg", converged, k, _rel_residual(A, x, b), n, _nnz(A), history)
    return x, info


def solve(A, b, method: str = "direct", **kwargs):
    """Dispatch to :func:`direct_solve` (``method="direct"``) or
    :func:`conjugate_gradient` (``method="cg"``)."""
    if method == "direct":
        if kwargs:
            raise TypeError(f"direct solver takes no options, got {sorted(kwargs)}")
        return direct_solve(A, b)
    if method == "cg":
        return conjugate_gradient(A, b, **kwargs)
    raise ValueError(f"unknown method {method!r}; use 'direct' or 'cg'")
