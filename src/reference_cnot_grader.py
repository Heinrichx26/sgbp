from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import qutip as qt
from scipy.interpolate import interp1d


class DispersiveCNOTPulseGrader:
    """
    Reference mesolve-based grader for the dissipative two-transmon CNOT model.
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

        self._initial_states_cache: Optional[List[qt.Qobj]] = None
        self.last_run_info: Dict[str, object] = {}

        self._build_operators()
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

    def _build_time_dependent_H(
        self,
        pulses: np.ndarray,
        detune_offsets_Hz: Tuple[float, float] = (0.0, 0.0),
    ) -> List:
        assert pulses.shape == (self.n_steps, 2), f"Pulses must have shape ({self.n_steps}, 2), got {pulses.shape}"

        t_bins = np.arange(self.n_steps) * self.dt
        t_ext = np.append(t_bins, t_bins[-1] + self.dt)
        omega_re = pulses[:, 0]
        omega_im = pulses[:, 1]

        def step_interp(samples: np.ndarray):
            return interp1d(
                t_ext,
                np.append(samples, samples[-1]),
                kind="previous",
                bounds_error=False,
                fill_value=0.0,
            )

        f_omega_re = step_interp(omega_re)
        f_omega_im = step_interp(omega_im)

        d1 = 2 * np.pi * detune_offsets_Hz[0]
        d2 = 2 * np.pi * detune_offsets_Hz[1]
        h0 = self.H_drift_base + d1 * self.n1 + d2 * self.n2
        return [
            h0,
            [self.H_drive_re, lambda t, args=None: float(f_omega_re(t))],
            [self.H_drive_im, lambda t, args=None: float(f_omega_im(t))],
        ]

    def _sample_detuning_pair(self, rng: np.random.RandomState) -> Tuple[float, float]:
        if abs(self.detuning_correlation) < 1.0e-15:
            return float(rng.normal(0.0, self.sigma_detune_q1)), float(rng.normal(0.0, self.sigma_detune_q2))
        cov = np.array(
            [
                [self.sigma_detune_q1 ** 2, self.detuning_correlation * self.sigma_detune_q1 * self.sigma_detune_q2],
                [self.detuning_correlation * self.sigma_detune_q1 * self.sigma_detune_q2, self.sigma_detune_q2 ** 2],
            ],
            dtype=float,
        )
        sample = rng.multivariate_normal(np.zeros(2, dtype=float), cov)
        return float(sample[0]), float(sample[1])

    def simulate_one_shot_states(
        self,
        pulses: np.ndarray,
        input_states: Sequence[qt.Qobj],
        detune_offsets_Hz: Tuple[float, float] = (0.0, 0.0),
    ) -> List[qt.Qobj]:
        hamiltonian = self._build_time_dependent_H(pulses, detune_offsets_Hz)
        outputs: List[qt.Qobj] = []
        for state in input_states:
            rho0 = qt.ket2dm(state) if state.isket else state
            result = qt.mesolve(hamiltonian, rho0, self.times, self.c_ops, e_ops=[])
            outputs.append(result.states[-1])
        return outputs

    def simulate_ensemble_states(
        self,
        pulses: np.ndarray,
        input_states: Sequence[qt.Qobj],
        n_shots: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> List[qt.Qobj]:
        if n_shots is None:
            n_shots = self.n_shots
        rng = np.random.RandomState(seed)

        states = self._normalize_inputs(input_states)
        accum: Optional[List[qt.Qobj]] = None
        trace_max = 0.0
        negativity_max = 0.0
        for _ in range(n_shots):
            detunings = self._sample_detuning_pair(rng)
            finals = self.simulate_one_shot_states(pulses, states, detunings)
            for rho in finals:
                dense = rho.full()
                hermitian = 0.5 * (dense + dense.conj().T)
                trace_max = max(trace_max, float(abs(np.trace(hermitian) - 1.0)))
                eigvals = np.linalg.eigvalsh(hermitian)
                negativity_max = max(negativity_max, float(np.sum(np.abs(eigvals[eigvals < 0.0]))))
            if accum is None:
                accum = finals
            else:
                accum = [accum[idx] + finals[idx] for idx in range(len(finals))]

        assert accum is not None
        self.last_run_info = {
            "method": "reference_mesolve",
            "input_count": len(states),
            "n_shots": int(n_shots),
            "trace_deviation_max": trace_max,
            "negativity_max": negativity_max,
        }
        return [rho / n_shots for rho in accum]

    def simulate_ensemble(
        self,
        pulses: np.ndarray,
        n_shots: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> List[qt.Qobj]:
        return self.simulate_ensemble_states(
            pulses,
            input_states=self._initial_kets_36(),
            n_shots=n_shots,
            seed=seed,
        )

    def gate_error(
        self,
        pulses: np.ndarray,
        n_shots: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> Tuple[float, List[float]]:
        avg_states = self.simulate_ensemble(pulses, n_shots, seed)
        inputs = self._initial_kets_36()
        fidelities: List[float] = []
        for idx, rho in enumerate(avg_states):
            rho_corr = self.U_target.dag() * rho * self.U_target
            fidelity = qt.expect(qt.ket2dm(inputs[idx]), rho_corr)
            fidelities.append(float(np.real(fidelity)))
        gate_fidelity = float(np.mean(fidelities))
        return 1.0 - gate_fidelity, fidelities

    def leakage(
        self,
        pulses: np.ndarray,
        n_shots: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> Tuple[float, List[float]]:
        avg_states = self.simulate_ensemble(pulses, n_shots, seed)
        leakages: List[float] = []
        for rho in avg_states:
            pop_comp = np.real((self.P_comp * rho).tr())
            leakages.append(float(1.0 - pop_comp))
        return float(np.mean(leakages)), leakages

    def amplitude_penalty(self, pulses: np.ndarray) -> float:
        penalty = 0.0
        for step in range(pulses.shape[0]):
            for channel in range(2):
                ratio_sq = (pulses[step, channel] / self.h_a) ** 2
                penalty += np.exp(min(ratio_sq, 50.0)) - 1.0
        return self.A_penalty * penalty / pulses.shape[0]

    def derivative_penalty(self, pulses: np.ndarray) -> float:
        penalty = 0.0
        for step in range(pulses.shape[0] - 1):
            for channel in range(2):
                diff = pulses[step + 1, channel] - pulses[step, channel]
                ratio_sq = (diff / self.h_d) ** 2
                penalty += np.exp(min(ratio_sq, 50.0)) - 1.0
        return self.A_penalty * penalty / pulses.shape[0]

    def grade_submission(
        self,
        pulses: np.ndarray,
        n_shots: Optional[int] = None,
        seed: Optional[int] = None,
        verbose: bool = True,
    ) -> Dict[str, object]:
        if n_shots is None:
            n_shots = self.n_shots
        epsilon_g, individual_fidelities = self.gate_error(pulses, n_shots, seed)
        leakage, individual_leakages = self.leakage(pulses, n_shots, seed)
        p_a = self.amplitude_penalty(pulses)
        p_d = self.derivative_penalty(pulses)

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
            "run_info": dict(self.last_run_info),
        }
        if verbose:
            print(results)
        return results
