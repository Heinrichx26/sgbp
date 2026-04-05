from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.linalg import expm, qr
from scipy.sparse import spmatrix


@dataclass
class BlockKrylovStats:
    basis_dim: int
    block_rank: int
    expansions: int
    matvecs: int
    restarts: int
    accepted_segments: int
    embedded_error: float
    converged: bool
    recycled: bool
    recycle_dim: int
    relative_operator_shift: float


class BlockKrylovPropagator:
    """
    Block Krylov exp-action with adaptive substepping and subspace recycling.

    The propagator constructs an orthonormal basis for a block Krylov space
    K_r(A, B) = span{B, AB, ..., A^{r-1} B}. A recycled basis can be injected as
    a seed space when two neighboring generators are close.
    """

    def __init__(
        self,
        rtol: float = 1.0e-9,
        atol: float = 1.0e-11,
        max_basis_dim: int = 96,
        max_expansions: int = 8,
        max_restarts: int = 8,
        recycle_dim: int = 24,
        recycle_shift_tol: float = 8.0e-2,
        orth_tol: float = 1.0e-12,
    ) -> None:
        self.rtol = float(rtol)
        self.atol = float(atol)
        self.max_basis_dim = int(max_basis_dim)
        self.max_expansions = int(max_expansions)
        self.max_restarts = int(max_restarts)
        self.recycle_dim = int(recycle_dim)
        self.recycle_shift_tol = float(recycle_shift_tol)
        self.orth_tol = float(orth_tol)

    def expm_action(
        self,
        operator: spmatrix,
        block: np.ndarray,
        recycle_basis: Optional[np.ndarray] = None,
        relative_operator_shift: float = np.inf,
    ) -> Tuple[np.ndarray, np.ndarray, BlockKrylovStats]:
        accepted_recycle = (
            recycle_basis is not None
            and recycle_basis.size > 0
            and relative_operator_shift <= self.recycle_shift_tol
        )
        seed = recycle_basis if accepted_recycle else None

        remaining = 1.0
        current = np.array(block, dtype=complex, copy=True)
        restarts = 0
        accepted_segments = 0
        total_expansions = 0
        total_matvecs = 0
        last_error = np.inf
        converged = True
        last_basis: Optional[np.ndarray] = None

        while remaining > 1.0e-14:
            segment = remaining
            step_ok = False
            while not step_ok:
                action, basis, embedded_error, seg_expansions, seg_matvecs, seg_converged = self._single_segment(
                    operator * segment,
                    current,
                    seed,
                )
                total_expansions += seg_expansions
                total_matvecs += seg_matvecs

                tol = self.atol + self.rtol * max(np.linalg.norm(action, ord="fro"), 1.0)
                if seg_converged or embedded_error <= tol or restarts >= self.max_restarts:
                    current = action
                    remaining -= segment
                    last_basis = basis
                    last_error = float(embedded_error)
                    step_ok = True
                    accepted_segments += 1
                    seed = self._truncate_basis(basis)
                    converged = converged and (seg_converged or embedded_error <= tol)
                else:
                    segment *= 0.5
                    restarts += 1

        if last_basis is None:
            last_basis = self._truncate_basis(self._orthonormalize(current)[0])

        stats = BlockKrylovStats(
            basis_dim=int(last_basis.shape[1]),
            block_rank=int(np.linalg.matrix_rank(block)),
            expansions=int(total_expansions),
            matvecs=int(total_matvecs),
            restarts=int(restarts),
            accepted_segments=int(accepted_segments),
            embedded_error=float(last_error),
            converged=bool(converged),
            recycled=bool(accepted_recycle),
            recycle_dim=int(seed.shape[1]) if seed is not None else 0,
            relative_operator_shift=float(relative_operator_shift),
        )
        return current, self._truncate_basis(last_basis), stats

    def _single_segment(
        self,
        operator: spmatrix,
        block: np.ndarray,
        recycle_basis: Optional[np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray, float, int, int, bool]:
        q_seed, _ = self._orthonormalize(recycle_basis) if recycle_basis is not None else (None, None)
        residual = self._remove_projection(block, q_seed)
        q0, _ = self._orthonormalize(residual)
        q = self._merge_bases(q_seed, q0)
        if q is None or q.size == 0:
            zeros = np.zeros_like(block)
            empty = np.zeros((block.shape[0], 0), dtype=complex)
            return zeros, empty, 0.0, 0, 0, True

        prev_action = self._projected_action(operator, q, block)
        expansions = 0
        matvecs = 0
        converged = False
        error = np.inf
        current_block = q0 if q0 is not None and q0.size else q

        while q.shape[1] < self.max_basis_dim and expansions < self.max_expansions:
            w = operator @ current_block
            matvecs += current_block.shape[1]
            w = self._remove_projection(w, q)
            q_new, _ = self._orthonormalize(w)
            if q_new is None or q_new.size == 0:
                error = 0.0
                converged = True
                break

            q = self._merge_bases(q, q_new)
            current_action = self._projected_action(operator, q, block)
            error = float(np.linalg.norm(current_action - prev_action, ord="fro"))
            tol = self.atol + self.rtol * max(np.linalg.norm(current_action, ord="fro"), 1.0)
            prev_action = current_action
            current_block = q_new
            expansions += 1
            if error <= tol:
                converged = True
                break

        if not np.isfinite(error):
            error = 0.0
        return prev_action, q, error, expansions, matvecs, converged

    def _projected_action(
        self,
        operator: spmatrix,
        basis: np.ndarray,
        block: np.ndarray,
    ) -> np.ndarray:
        projected = basis.conj().T @ (operator @ basis)
        coeff = basis.conj().T @ block
        return basis @ (expm(projected) @ coeff)

    def _orthonormalize(
        self,
        block: Optional[np.ndarray],
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if block is None:
            return None, None
        if block.size == 0:
            return None, None

        q, r, piv = qr(block, mode="economic", pivoting=True)
        diag = np.abs(np.diag(r)) if r.size else np.array([], dtype=float)
        if diag.size == 0:
            return None, None
        cutoff = self.orth_tol * max(diag.max(), 1.0)
        rank = int(np.sum(diag > cutoff))
        if rank == 0:
            return None, None

        q = q[:, :rank]
        r = r[:rank, :]
        inv_perm = np.argsort(piv)
        r = r[:, inv_perm]
        return q, r

    def _remove_projection(
        self,
        block: np.ndarray,
        basis: Optional[np.ndarray],
    ) -> np.ndarray:
        if basis is None or basis.size == 0:
            return np.array(block, dtype=complex, copy=True)

        residual = np.array(block, dtype=complex, copy=True)
        for _ in range(2):
            residual -= basis @ (basis.conj().T @ residual)
        return residual

    def _merge_bases(
        self,
        left: Optional[np.ndarray],
        right: Optional[np.ndarray],
    ) -> Optional[np.ndarray]:
        if left is None or left.size == 0:
            return right
        if right is None or right.size == 0:
            return left
        merged = np.hstack([left, right])
        q, _ = self._orthonormalize(merged)
        return q

    def _truncate_basis(self, basis: Optional[np.ndarray]) -> np.ndarray:
        if basis is None or basis.size == 0:
            return np.zeros((0, 0), dtype=complex)
        keep = min(self.recycle_dim, basis.shape[1])
        return np.array(basis[:, :keep], dtype=complex, copy=True)


def relative_affine_shift(
    current_coeffs: Dict[str, float],
    previous_coeffs: Optional[Dict[str, float]],
    component_norms: Dict[str, float],
    floor: float = 1.0e-12,
) -> float:
    if previous_coeffs is None:
        return np.inf

    delta = 0.0
    scale = floor
    for key, value in current_coeffs.items():
        norm = float(component_norms.get(key, 0.0))
        scale += abs(value) * norm
        delta += abs(value - previous_coeffs.get(key, 0.0)) * norm
    return float(delta / max(scale, floor))
