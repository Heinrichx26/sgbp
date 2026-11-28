from __future__ import annotations

import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import qutip as qt
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import expm_multiply

from block_krylov import BlockKrylovPropagator, relative_affine_shift


class DispersiveCNOTPulseGraderFast:
    """
    Shared-generator ensemble grader built around a block Krylov propagator.

    The implementation keeps the physical model and score definition aligned
    with the reference mesolve grader while exposing several propagation modes:

    - block_krylov_recycling: proposed method
    - block_krylov: block Krylov without recycling
    - block_expm: generic sparse expm action on a block
    - sparse_serial_fresh: rebuild each Liouvillian inside the state loop
    - sparse_serial_preassembled: assemble step matrices once per realization
    """

    def __init__(
        self,
        target_gate: str = "cnot",
        nq_levels: int = 3,
        n_steps: int = 300,
        dt: float = 5e-10,
        omega1_GHz: float = 4.380,
        omega2_GHz: float = 4.614,
        omega_d_GHz: float = 4.498,
        alpha1_GHz: float = 0.210,
        alpha2_GHz: float = 0.215,
        J_GHz: float = -0.003,
        lambda_coupling: float = 1.03,
        T1_q1: float = 50e-6,
        T1_q2: float = 50e-6,
        Tphi_q1: float = 30e-6,
        Tphi_q2: float = 30e-6,
        nbar_q1: float = 0.0,
        nbar_q2: float = 0.0,
        n_shots: int = 10,
        sigma_detune_q1_Hz: float = 0.5e6,
        sigma_detune_q2_Hz: float = 0.5e6,
        detuning_correlation: float = 0.0,
        A_penalty: float = 0.1,
        h_a_Hz: float = 200e6,
        h_d_Hz: float = 2.7e6,
        krylov_rtol: float = 1.0e-9,
        krylov_atol: float = 1.0e-11,
        krylov_max_basis_dim: int = 96,
        krylov_max_expansions: int = 8,
        krylov_max_restarts: int = 8,
        krylov_recycle_dim: int = 24,
        krylov_recycle_shift_tol: float = 8.0e-2,
        structure_guard_trace_tol: float = 5.0e-4,
        structure_guard_neg_tol: float = 1.0e-4,
    ) -> None:
        self.nq = int(nq_levels)
        self.n_steps = int(n_steps)
        self.dt = float(dt)
        self.times = np.arange(self.n_steps + 1) * self.dt

        two_pi = 2 * np.pi
        self.omega1 = two_pi * omega1_GHz * 1e9
        self.omega2 = two_pi * omega2_GHz * 1e9
        self.omega_d = two_pi * omega_d_GHz * 1e9
        self.alpha1 = two_pi * alpha1_GHz * 1e9
        self.alpha2 = two_pi * alpha2_GHz * 1e9
        self.J = two_pi * J_GHz * 1e9
        self.lambda_coupling = float(lambda_coupling)

        self.delta1 = self.omega1 - self.omega_d
        self.delta2 = self.omega2 - self.omega_d

        self.T1_q1 = T1_q1
        self.T1_q2 = T1_q2
        self.Tphi_q1 = Tphi_q1
        self.Tphi_q2 = Tphi_q2
        self.nbar_q1 = nbar_q1
        self.nbar_q2 = nbar_q2

        self.n_shots = int(n_shots)
        self.sigma_detune_q1 = float(sigma_detune_q1_Hz)
        self.sigma_detune_q2 = float(sigma_detune_q2_Hz)
        self.detuning_correlation = float(detuning_correlation)

        self.A_penalty = float(A_penalty)
        self.h_a = two_pi * h_a_Hz
        self.h_d = two_pi * h_d_Hz
        self.h_a_hz = float(h_a_Hz)
        self.h_d_hz = float(h_d_Hz)
        self.target_gate = str(target_gate).lower()

        self.krylov = BlockKrylovPropagator(
            rtol=krylov_rtol,
            atol=krylov_atol,
            max_basis_dim=krylov_max_basis_dim,
            max_expansions=krylov_max_expansions,
            max_restarts=krylov_max_restarts,
            recycle_dim=krylov_recycle_dim,
            recycle_shift_tol=krylov_recycle_shift_tol,
        )
        self.structure_guard_trace_tol = float(structure_guard_trace_tol)
        self.structure_guard_neg_tol = float(structure_guard_neg_tol)

        self._initial_states_cache: Optional[List[qt.Qobj]] = None
        self.last_run_info: Dict[str, object] = {}

        self._build_operators()
        self._precompute_superops()
        self.U_target = self._build_target_gate()
        self.P_comp = self._build_P_comp()

    def _build_operators(self) -> None:
        b1 = qt.destroy(self.nq)
        b2 = qt.destroy(self.nq)
        ident = qt.qeye(self.nq)

        self.b1 = qt.tensor(b1, ident)
        self.b2 = qt.tensor(ident, b2)
        self.b1_dag = self.b1.dag()
        self.b2_dag = self.b2.dag()
        self.n1 = self.b1_dag * self.b1
        self.n2 = self.b2_dag * self.b2

        h_anh = -(self.alpha1 / 2.0) * (self.n1 * self.n1) - (self.alpha2 / 2.0) * (self.n2 * self.n2)
        h_coupling = self.J * (self.b1_dag * self.b2 + self.b1 * self.b2_dag)

        self.H_drift_base = (
            (self.delta1 + self.alpha1 / 2.0) * self.n1
            + (self.delta2 + self.alpha2 / 2.0) * self.n2
            + h_anh
            + h_coupling
        )
        self.H_drive_re = 0.5 * (
            (self.b1 + self.b1_dag)
            + self.lambda_coupling * (self.b2 + self.b2_dag)
        )
        self.H_drive_im = 0.5j * (
            (self.b1_dag - self.b1)
            + self.lambda_coupling * (self.b2_dag - self.b2)
        )
        self.c_ops = self._setup_collapse_operators()

    def _setup_collapse_operators(self) -> List[qt.Qobj]:
        c_ops: List[qt.Qobj] = []
        if self.T1_q1 and self.T1_q1 > 0:
            gamma_down = (1 + self.nbar_q1) / self.T1_q1
            c_ops.append(np.sqrt(gamma_down) * self.b1)
            if self.nbar_q1 > 0:
                gamma_up = self.nbar_q1 / self.T1_q1
                c_ops.append(np.sqrt(gamma_up) * self.b1_dag)
        if self.Tphi_q1 and self.Tphi_q1 > 0:
            c_ops.append(np.sqrt(1.0 / self.Tphi_q1) * self.n1)

        if self.T1_q2 and self.T1_q2 > 0:
            gamma_down = (1 + self.nbar_q2) / self.T1_q2
            c_ops.append(np.sqrt(gamma_down) * self.b2)
            if self.nbar_q2 > 0:
                gamma_up = self.nbar_q2 / self.T1_q2
                c_ops.append(np.sqrt(gamma_up) * self.b2_dag)
        if self.Tphi_q2 and self.Tphi_q2 > 0:
            c_ops.append(np.sqrt(1.0 / self.Tphi_q2) * self.n2)
        return c_ops

    def _precompute_superops(self) -> None:
        def to_csc(op: qt.Qobj) -> csc_matrix:
            data = op.data
            if hasattr(data, "tocsc"):
                return data.tocsc()
            return csc_matrix(data.to_array())

        def spre_minus_spost(op: qt.Qobj) -> csc_matrix:
            return to_csc(-1j * (qt.spre(op) - qt.spost(op)))

        h_zero = 0 * self.H_drift_base
        self.L_diss_sparse = to_csc(qt.liouvillian(h_zero, self.c_ops))
        self.L_drift_base = spre_minus_spost(self.H_drift_base)
        self.L_drive_re = spre_minus_spost(self.H_drive_re)
        self.L_drive_im = spre_minus_spost(self.H_drive_im)
        self.L_n1 = spre_minus_spost(self.n1)
        self.L_n2 = spre_minus_spost(self.n2)
        self.L_static = self.L_diss_sparse + self.L_drift_base

        self.hilbert_dim = self.nq * self.nq
        self.dim_liouv = self.hilbert_dim * self.hilbert_dim
        self.component_norms = {
            "n1": self._operator_norm_estimate(self.L_n1),
            "n2": self._operator_norm_estimate(self.L_n2),
            "re": self._operator_norm_estimate(self.L_drive_re),
            "im": self._operator_norm_estimate(self.L_drive_im),
        }
        self.static_norm = self._operator_norm_estimate(self.L_static)

    def _operator_norm_estimate(self, operator: csc_matrix) -> float:
        col_sum = np.abs(operator).sum(axis=0)
        return float(np.max(np.asarray(col_sum).ravel()))

    def _build_affine_base(self, d1_rad: float, d2_rad: float) -> csc_matrix:
        return self.L_static + d1_rad * self.L_n1 + d2_rad * self.L_n2

    def _build_step_liouvillian(self, base: csc_matrix, a_re: float, a_im: float) -> csc_matrix:
        return base + a_re * self.L_drive_re + a_im * self.L_drive_im

    def _build_target_gate(self) -> qt.Qobj:
        if self.target_gate == "cnot":
            gate = np.array(
                [
                    [1, 0, 0, 0],
                    [0, 1, 0, 0],
                    [0, 0, 0, 1],
                    [0, 0, 1, 0],
                ],
                dtype=complex,
            )
        elif self.target_gate == "cz":
            gate = np.diag([1.0, 1.0, 1.0, -1.0]).astype(complex)
        else:
            raise ValueError(f"Unsupported target gate: {self.target_gate}")
        embedded = np.eye(self.nq * self.nq, dtype=complex)
        idx_map = [0, 1, self.nq, self.nq + 1]
        for i in range(4):
            for j in range(4):
                embedded[idx_map[i], idx_map[j]] = gate[i, j]
        return qt.Qobj(embedded, dims=[[self.nq, self.nq], [self.nq, self.nq]])

    def _build_P_comp(self) -> qt.Qobj:
        projector = 0 * qt.tensor(qt.qeye(self.nq), qt.qeye(self.nq))
        for i in [0, 1]:
            for j in [0, 1]:
                ket_ij = qt.tensor(qt.basis(self.nq, i), qt.basis(self.nq, j))
                projector += qt.ket2dm(ket_ij)
        return projector

    def _vec(self, rho: qt.Qobj) -> np.ndarray:
        return qt.operator_to_vector(rho).full().ravel()

    def _mat(self, vec: np.ndarray) -> qt.Qobj:
        dims = [[self.nq, self.nq], [self.nq, self.nq]]
        return qt.vector_to_operator(qt.Qobj(vec.reshape(-1, 1), dims=[dims, [1]]))

    def _matrix_from_vec(self, vec: np.ndarray) -> np.ndarray:
        return np.asarray(vec).reshape((self.hilbert_dim, self.hilbert_dim), order="F")

    def _initial_kets_36(self) -> List[qt.Qobj]:
        if self._initial_states_cache is not None:
            return self._initial_states_cache
        b0 = qt.basis(self.nq, 0)
        b1 = qt.basis(self.nq, 1)
        plus = (b0 + b1).unit()
        minus = (b0 - b1).unit()
        plus_i = (b0 + 1j * b1).unit()
        minus_i = (b0 - 1j * b1).unit()
        single = [b0, b1, plus, minus, plus_i, minus_i]
        self._initial_states_cache = [qt.tensor(s1, s2) for s1 in single for s2 in single]
        return self._initial_states_cache

    def _normalize_inputs(self, input_states: Optional[Sequence[qt.Qobj]]) -> List[qt.Qobj]:
        if input_states is None:
            return list(self._initial_kets_36())
        return list(input_states)

    def _build_initial_block(self, input_states: Optional[Sequence[qt.Qobj]]) -> Tuple[np.ndarray, List[qt.Qobj]]:
        states = self._normalize_inputs(input_states)
        block = np.zeros((self.dim_liouv, len(states)), dtype=complex)
        for idx, state in enumerate(states):
            rho0 = qt.ket2dm(state) if state.isket else state
            block[:, idx] = self._vec(rho0)
        return block, states

    def _sample_detuning_pair(self, rng: np.random.RandomState) -> Tuple[float, float]:
        if abs(self.detuning_correlation) < 1.0e-15:
            d1 = float(rng.normal(0.0, self.sigma_detune_q1))
            d2 = float(rng.normal(0.0, self.sigma_detune_q2))
            return d1, d2
        cov = np.array(
            [
                [self.sigma_detune_q1 ** 2, self.detuning_correlation * self.sigma_detune_q1 * self.sigma_detune_q2],
                [self.detuning_correlation * self.sigma_detune_q1 * self.sigma_detune_q2, self.sigma_detune_q2 ** 2],
            ],
            dtype=float,
        )
        sample = rng.multivariate_normal(np.zeros(2, dtype=float), cov)
        return float(sample[0]), float(sample[1])

    def _init_run_info(self, method: str, input_count: int, n_shots: int) -> Dict[str, object]:
        return {
            "method": method,
            "input_count": int(input_count),
            "n_shots": int(n_shots),
            "trace_deviation_max": 0.0,
            "negativity_max": 0.0,
            "structure_refresh_count": 0,
            "structure_refresh_steps": [],
            "bin_actions_total": 0,
            "krylov_basis_dim_mean": 0.0,
            "krylov_basis_dim_max": 0,
            "krylov_embedded_error_max": 0.0,
            "krylov_restarts_total": 0,
            "krylov_matvecs_total": 0,
            "krylov_expansions_total": 0,
            "recycle_hit_count": 0,
            "recycle_attempt_count": 0,
            "relative_shift_mean": 0.0,
            "relative_shift_max": 0.0,
            "accepted_segments_total": 0,
        }

    def _block_structure_metrics(self, block: np.ndarray) -> Tuple[float, float]:
        trace_max = 0.0
        neg_max = 0.0
        for column in range(block.shape[1]):
            rho = self._matrix_from_vec(block[:, column])
            rho_h = 0.5 * (rho + rho.conj().T)
            trace_err = abs(np.trace(rho_h) - 1.0)
            eigvals = np.linalg.eigvalsh(rho_h)
            negativity = float(np.sum(np.abs(eigvals[eigvals < 0.0])))
            trace_max = max(trace_max, float(trace_err))
            neg_max = max(neg_max, negativity)
        return float(trace_max), float(neg_max)

    def _structure_refresh_needed(self, block: np.ndarray) -> bool:
        trace_err, negativity = self._block_structure_metrics(block)
        return bool(
            trace_err > self.structure_guard_trace_tol
            or negativity > self.structure_guard_neg_tol
        )

    def _update_structure_tracker(self, block: np.ndarray, info: Dict[str, object]) -> None:
        trace_err, negativity = self._block_structure_metrics(block)
        info["trace_deviation_max"] = max(float(info["trace_deviation_max"]), trace_err)
        info["negativity_max"] = max(float(info["negativity_max"]), negativity)

    def _finalize_krylov_tracker(self, info: Dict[str, object], total_steps: int) -> None:
        denom = max(total_steps, 1)
        info["krylov_basis_dim_mean"] = float(info["krylov_basis_dim_mean"]) / denom
        info["relative_shift_mean"] = float(info["relative_shift_mean"]) / denom
        info["recycle_hit_rate"] = float(info["recycle_hit_count"]) / max(int(info["recycle_attempt_count"]), 1)

    def _apply_block_krylov(
        self,
        pulses: np.ndarray,
        detunings_hz: Tuple[float, float],
        block0: np.ndarray,
        use_recycling: bool,
        realization_cache: Optional[List[Optional[np.ndarray]]] = None,
        realization_coeffs: Optional[List[Optional[Dict[str, float]]]] = None,
        run_info: Optional[Dict[str, object]] = None,
    ) -> Tuple[np.ndarray, List[Optional[np.ndarray]], List[Optional[Dict[str, float]]]]:
        d1_rad = 2 * np.pi * detunings_hz[0]
        d2_rad = 2 * np.pi * detunings_hz[1]
        base = self._build_affine_base(d1_rad, d2_rad)

        local_cache = realization_cache if realization_cache is not None else [None] * self.n_steps
        local_coeffs = realization_coeffs if realization_coeffs is not None else [None] * self.n_steps
        prev_basis: Optional[np.ndarray] = None
        prev_coeffs: Optional[Dict[str, float]] = None
        block = np.array(block0, dtype=complex, copy=True)

        for step in range(self.n_steps):
            a_re = float(pulses[step, 0])
            a_im = float(pulses[step, 1])
            coeffs = {"n1": d1_rad, "n2": d2_rad, "re": a_re, "im": a_im}
            operator = self._build_step_liouvillian(base, a_re, a_im)

            recycle_basis = None
            shift = np.inf
            if use_recycling:
                shift_time = relative_affine_shift(coeffs, prev_coeffs, self.component_norms, floor=self.static_norm)
                shift_real = relative_affine_shift(coeffs, local_coeffs[step], self.component_norms, floor=self.static_norm)
                candidate_basis = prev_basis
                shift = shift_time
                if local_cache[step] is not None and shift_real < shift_time:
                    candidate_basis = local_cache[step]
                    shift = shift_real
                recycle_basis = candidate_basis

            step_input = block
            block, basis, stats = self.krylov.expm_action(
                operator * self.dt,
                step_input,
                recycle_basis=recycle_basis,
                relative_operator_shift=shift,
            )
            if self._structure_refresh_needed(block):
                block = expm_multiply(operator * self.dt, step_input)
                q_refresh, _ = self.krylov._orthonormalize(block)
                basis = self.krylov._truncate_basis(q_refresh)
                if run_info is not None:
                    run_info["structure_refresh_count"] = int(run_info["structure_refresh_count"]) + 1
                    run_info["structure_refresh_steps"].append(int(step))
            if run_info is not None:
                run_info["bin_actions_total"] = int(run_info["bin_actions_total"]) + 1

            if use_recycling:
                local_cache[step] = basis
                local_coeffs[step] = coeffs
                prev_basis = basis
                prev_coeffs = coeffs

            if run_info is not None:
                run_info["krylov_basis_dim_mean"] = float(run_info["krylov_basis_dim_mean"]) + stats.basis_dim
                run_info["krylov_basis_dim_max"] = max(int(run_info["krylov_basis_dim_max"]), stats.basis_dim)
                run_info["krylov_embedded_error_max"] = max(
                    float(run_info["krylov_embedded_error_max"]),
                    stats.embedded_error,
                )
                run_info["krylov_restarts_total"] = int(run_info["krylov_restarts_total"]) + stats.restarts
                run_info["krylov_matvecs_total"] = int(run_info["krylov_matvecs_total"]) + stats.matvecs
                run_info["krylov_expansions_total"] = int(run_info["krylov_expansions_total"]) + stats.expansions
                run_info["accepted_segments_total"] = int(run_info["accepted_segments_total"]) + stats.accepted_segments
                run_info["relative_shift_mean"] = float(run_info["relative_shift_mean"]) + (
                    0.0 if not np.isfinite(stats.relative_operator_shift) else stats.relative_operator_shift
                )
                run_info["relative_shift_max"] = max(
                    float(run_info["relative_shift_max"]),
                    0.0 if not np.isfinite(stats.relative_operator_shift) else stats.relative_operator_shift,
                )
                if use_recycling:
                    run_info["recycle_attempt_count"] = int(run_info["recycle_attempt_count"]) + 1
                    run_info["recycle_hit_count"] = int(run_info["recycle_hit_count"]) + int(stats.recycled)
                self._update_structure_tracker(block, run_info)

        return block, local_cache, local_coeffs

    def _apply_block_expm(self, pulses: np.ndarray, detunings_hz: Tuple[float, float], block0: np.ndarray) -> np.ndarray:
        d1_rad = 2 * np.pi * detunings_hz[0]
        d2_rad = 2 * np.pi * detunings_hz[1]
        base = self._build_affine_base(d1_rad, d2_rad)
        block = np.array(block0, dtype=complex, copy=True)
        for step in range(self.n_steps):
            operator = self._build_step_liouvillian(base, float(pulses[step, 0]), float(pulses[step, 1]))
            block = expm_multiply(operator * self.dt, block)
        return block

    def _apply_sparse_serial(
        self,
        pulses: np.ndarray,
        detunings_hz: Tuple[float, float],
        block0: np.ndarray,
        preassemble_steps: bool,
    ) -> np.ndarray:
        d1_rad = 2 * np.pi * detunings_hz[0]
        d2_rad = 2 * np.pi * detunings_hz[1]
        base = self._build_affine_base(d1_rad, d2_rad)

        steps: Optional[List[csc_matrix]] = None
        if preassemble_steps:
            steps = [
                self._build_step_liouvillian(base, float(pulses[step, 0]), float(pulses[step, 1]))
                for step in range(self.n_steps)
            ]

        out = np.zeros_like(block0, dtype=complex)
        for column in range(block0.shape[1]):
            vec = np.array(block0[:, column], dtype=complex, copy=True)
            for step in range(self.n_steps):
                operator = steps[step] if steps is not None else self._build_step_liouvillian(
                    base,
                    float(pulses[step, 0]),
                    float(pulses[step, 1]),
                )
                vec = expm_multiply(operator * self.dt, vec)
            out[:, column] = vec
        return out

    def simulate_ensemble_method(
        self,
        pulses: np.ndarray,
        n_shots: Optional[int] = None,
        seed: Optional[int] = None,
        input_states: Optional[Sequence[qt.Qobj]] = None,
        method: str = "block_krylov_recycling",
    ) -> List[qt.Qobj]:
        if n_shots is None:
            n_shots = self.n_shots
        if pulses.ndim != 2 or pulses.shape[1] != 2:
            raise ValueError(f"Pulses must have shape (n_steps, 2), got {pulses.shape}")
        if len(pulses) != self.n_steps:
            raise ValueError(f"Pulse has {len(pulses)} steps, expected {self.n_steps}")

        rng = np.random.RandomState(seed)
        block0, states = self._build_initial_block(input_states)
        accum = np.zeros_like(block0, dtype=complex)
        run_info = self._init_run_info(method, input_count=len(states), n_shots=n_shots)

        time_bin_cache: List[Optional[np.ndarray]] = [None] * self.n_steps
        time_bin_coeffs: List[Optional[Dict[str, float]]] = [None] * self.n_steps

        for _ in range(n_shots):
            detunings = self._sample_detuning_pair(rng)
            if method == "block_krylov_recycling":
                final_block, time_bin_cache, time_bin_coeffs = self._apply_block_krylov(
                    pulses,
                    detunings,
                    block0,
                    use_recycling=True,
                    realization_cache=time_bin_cache,
                    realization_coeffs=time_bin_coeffs,
                    run_info=run_info,
                )
            elif method == "block_krylov":
                final_block, _, _ = self._apply_block_krylov(
                    pulses,
                    detunings,
                    block0,
                    use_recycling=False,
                    run_info=run_info,
                )
            elif method == "block_expm":
                final_block = self._apply_block_expm(pulses, detunings, block0)
                self._update_structure_tracker(final_block, run_info)
            elif method == "sparse_serial_fresh":
                final_block = self._apply_sparse_serial(pulses, detunings, block0, preassemble_steps=False)
                self._update_structure_tracker(final_block, run_info)
            elif method == "sparse_serial_preassembled":
                final_block = self._apply_sparse_serial(pulses, detunings, block0, preassemble_steps=True)
                self._update_structure_tracker(final_block, run_info)
            else:
                raise ValueError(f"Unknown propagation method: {method}")

            accum += final_block

        total_steps = n_shots * self.n_steps
        self._finalize_krylov_tracker(run_info, total_steps)
        self.last_run_info = run_info

        average_block = accum / max(n_shots, 1)
        return [self._mat(average_block[:, column]) for column in range(average_block.shape[1])]

    def simulate_ensemble_fast(
        self,
        pulses: np.ndarray,
        n_shots: Optional[int],
        seed: Optional[int],
        input_states: Optional[Sequence[qt.Qobj]] = None,
        method: str = "block_krylov_recycling",
    ) -> List[qt.Qobj]:
        return self.simulate_ensemble_method(
            pulses,
            n_shots=n_shots,
            seed=seed,
            input_states=input_states,
            method=method,
        )

    def gate_error_fast(
        self,
        pulses: np.ndarray,
        n_shots: Optional[int],
        seed: Optional[int],
        method: str = "block_krylov_recycling",
    ) -> Tuple[float, List[float]]:
        avg_states = self.simulate_ensemble_fast(pulses, n_shots, seed, method=method)
        inputs = self._initial_kets_36()
        fidelities: List[float] = []
        for idx, rho in enumerate(avg_states):
            rho_corr = self.U_target.dag() * rho * self.U_target
            fidelity = qt.expect(qt.ket2dm(inputs[idx]), rho_corr)
            fidelities.append(float(np.real(fidelity)))
        gate_fidelity = float(np.mean(fidelities))
        return 1.0 - gate_fidelity, fidelities

    def leakage_fast(
        self,
        pulses: np.ndarray,
        n_shots: Optional[int],
        seed: Optional[int],
        method: str = "block_krylov_recycling",
    ) -> Tuple[float, List[float]]:
        avg_states = self.simulate_ensemble_fast(pulses, n_shots, seed, method=method)
        leakages: List[float] = []
        for rho in avg_states:
            pop_comp = np.real((self.P_comp * rho).tr())
            leakages.append(float(1.0 - pop_comp))
        return float(np.mean(leakages)), leakages

    def amplitude_penalty(self, pulses: np.ndarray) -> float:
        n_steps = pulses.shape[0]
        penalty = 0.0
        for step in range(n_steps):
            for channel in range(2):
                ratio_sq = (pulses[step, channel] / self.h_a) ** 2
                penalty += np.exp(min(ratio_sq, 50.0)) - 1.0
        return self.A_penalty * penalty / n_steps

    def derivative_penalty(self, pulses: np.ndarray) -> float:
        n_steps = pulses.shape[0]
        penalty = 0.0
        for step in range(n_steps - 1):
            for channel in range(2):
                diff = pulses[step + 1, channel] - pulses[step, channel]
                ratio_sq = (diff / self.h_d) ** 2
                penalty += np.exp(min(ratio_sq, 50.0)) - 1.0
        return self.A_penalty * penalty / n_steps

    def grade_submission(
        self,
        pulses: np.ndarray,
        n_shots: Optional[int] = None,
        seed: Optional[int] = None,
        verbose: bool = True,
        method: str = "block_krylov_recycling",
    ) -> Dict[str, object]:
        if n_shots is None:
            n_shots = self.n_shots
        if verbose:
            start = time.time()
            print(f"\n[Fast Grader] Simulating with {n_shots} shots using {method} ...")

        epsilon_g, individual_fidelities = self.gate_error_fast(pulses, n_shots, seed, method=method)
        leakage, individual_leakages = self.leakage_fast(pulses, n_shots, seed, method=method)
        p_a = self.amplitude_penalty(pulses)
        p_d = self.derivative_penalty(pulses)

        if verbose:
            print(f"[Fast Grader] Simulation completed in {time.time() - start:.2f} seconds")

        gate_fidelity = 1.0 - epsilon_g
        total_penalty = p_a + p_d
        leakage_score = max(0.0, 1.0 - leakage * 5.0)
        penalty_score = max(0.0, 1.0 - total_penalty)
        overall_score = 0.80 * gate_fidelity + 0.15 * leakage_score + 0.05 * penalty_score

        results: Dict[str, object] = {
            "gate_error": epsilon_g,
            "gate_fidelity": gate_fidelity,
            "individual_fidelities": individual_fidelities,
            "leakage": leakage,
            "individual_leakages": individual_leakages,
            "amplitude_penalty": p_a,
            "derivative_penalty": p_d,
            "total_penalty": total_penalty,
            "leakage_score": leakage_score,
            "penalty_score": penalty_score,
            "overall_score": overall_score,
            "pulse_duration_ns": len(pulses) * self.dt * 1e9,
            "n_steps": len(pulses),
            "n_shots": n_shots,
            "sigma_detune_q1_mhz": self.sigma_detune_q1 / 1e6,
            "sigma_detune_q2_mhz": self.sigma_detune_q2 / 1e6,
            "detuning_correlation": self.detuning_correlation,
            "h_a_hz": self.h_a_hz,
            "h_d_hz": self.h_d_hz,
            "propagation_method": method,
            "run_info": dict(self.last_run_info),
        }
        if verbose:
            self.print_results(results)
        return results

    def print_results(self, results: Dict[str, object]) -> None:
        print("\n" + "=" * 70)
        print(f"PULSE GRADING RESULTS ({self.target_gate.upper()} shared-generator evaluator)")
        print("=" * 70)
        print(f"\n{'PRIMARY METRICS':-^70}")
        print(f"Gate Error:                  {results['gate_error']:.6f}")
        print(f"Gate Fidelity:               {results['gate_fidelity']:.6f} ({results['gate_fidelity'] * 100:.4f}%)")
        print(f"Leakage:                     {results['leakage']:.6f} ({results['leakage'] * 100:.4f}%)")
        print(f"\n{'PULSE QUALITY METRICS':-^70}")
        print(f"Amplitude Penalty:           {results['amplitude_penalty']:.6f}")
        print(f"Derivative Penalty:          {results['derivative_penalty']:.6f}")
        print(f"Total Penalty:               {results['total_penalty']:.6f}")
        print(f"\n{'OVERALL SCORE':-^70}")
        print(f"Overall Score:               {results['overall_score']:.6f} ({results['overall_score'] * 100:.2f}%)")
        print("=" * 70 + "\n")
