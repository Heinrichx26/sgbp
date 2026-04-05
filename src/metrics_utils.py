from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import qutip as qt


def weighted_score(
    gate_fidelity: float,
    leakage: float,
    amplitude_penalty: float,
    derivative_penalty: float,
    lambda_f: float = 0.80,
    lambda_l: float = 0.15,
    lambda_p: float = 0.05,
    leakage_scale: float = 5.0,
) -> float:
    leakage_score = max(0.0, 1.0 - leakage_scale * leakage)
    penalty_score = max(0.0, 1.0 - amplitude_penalty - derivative_penalty)
    return (
        float(lambda_f) * float(gate_fidelity)
        + float(lambda_l) * leakage_score
        + float(lambda_p) * penalty_score
    )


def state_labels() -> List[str]:
    single = ["0", "1", "+", "-", "+i", "-i"]
    return [f"{a}{b}" for a in single for b in single]


def _initial_inputs(grader: Any) -> List[qt.Qobj]:
    return grader._initial_kets_36()


def _trace_negativity_diagnostics(states: Sequence[qt.Qobj]) -> Dict[str, float]:
    trace_deviation = 0.0
    negativity = 0.0
    for rho in states:
        dense = rho.full()
        hermitian = 0.5 * (dense + dense.conj().T)
        trace_deviation = max(trace_deviation, float(abs(np.trace(hermitian) - 1.0)))
        eigvals = np.linalg.eigvalsh(hermitian)
        negativity = max(negativity, float(np.sum(np.abs(eigvals[eigvals < 0.0]))))
    return {
        "trace_deviation_final": trace_deviation,
        "negativity_final": negativity,
    }


def _compute_metric_bundle(
    grader: Any,
    pulses: np.ndarray,
    avg_states: Sequence[qt.Qobj],
    n_shots: int,
    input_states: Optional[Sequence[qt.Qobj]] = None,
) -> Dict[str, Any]:
    inputs = list(input_states) if input_states is not None else _initial_inputs(grader)

    fidelities: List[float] = []
    leakages: List[float] = []
    for idx, rho in enumerate(avg_states):
        rho_corr = grader.U_target.dag() * rho * grader.U_target
        fidelity = qt.expect(qt.ket2dm(inputs[idx]), rho_corr)
        fidelities.append(float(np.real(fidelity)))

        pop_comp = np.real((grader.P_comp * rho).tr())
        leakages.append(float(1.0 - pop_comp))

    gate_fidelity = float(np.mean(fidelities))
    gate_error = 1.0 - gate_fidelity
    leakage = float(np.mean(leakages))
    amplitude_penalty = float(grader.amplitude_penalty(pulses))
    derivative_penalty = float(grader.derivative_penalty(pulses))
    total_penalty = amplitude_penalty + derivative_penalty
    leakage_score = max(0.0, 1.0 - leakage * 5.0)
    penalty_score = max(0.0, 1.0 - total_penalty)
    overall_score = 0.80 * gate_fidelity + 0.15 * leakage_score + 0.05 * penalty_score

    payload: Dict[str, Any] = {
        "target_gate": getattr(grader, "target_gate", "cnot"),
        "gate_error": gate_error,
        "gate_fidelity": gate_fidelity,
        "individual_fidelities": fidelities,
        "leakage": leakage,
        "individual_leakages": leakages,
        "amplitude_penalty": amplitude_penalty,
        "derivative_penalty": derivative_penalty,
        "total_penalty": total_penalty,
        "leakage_score": leakage_score,
        "penalty_score": penalty_score,
        "overall_score": overall_score,
        "pulse_duration_ns": float(len(pulses) * grader.dt * 1e9),
        "n_steps": int(len(pulses)),
        "n_shots": int(n_shots),
        "input_count": int(len(inputs)),
        "sigma_detune_q1_mhz": float(grader.sigma_detune_q1 / 1e6),
        "sigma_detune_q2_mhz": float(grader.sigma_detune_q2 / 1e6),
        "detuning_correlation": float(getattr(grader, "detuning_correlation", 0.0)),
        "h_a_hz": float(grader.h_a_hz),
        "h_d_hz": float(grader.h_d_hz),
    }
    payload.update(_trace_negativity_diagnostics(avg_states))
    if hasattr(grader, "last_run_info") and grader.last_run_info:
        payload["run_info"] = make_serializable(dict(grader.last_run_info))
        payload["trace_deviation_path"] = float(grader.last_run_info.get("trace_deviation_max", payload["trace_deviation_final"]))
        payload["negativity_path"] = float(grader.last_run_info.get("negativity_max", payload["negativity_final"]))
    else:
        payload["trace_deviation_path"] = payload["trace_deviation_final"]
        payload["negativity_path"] = payload["negativity_final"]
    return payload


def metric_bundle_from_states(
    grader: Any,
    pulses: np.ndarray,
    avg_states: Sequence[qt.Qobj],
    n_shots: int,
    input_states: Optional[Sequence[qt.Qobj]] = None,
) -> Dict[str, Any]:
    return _compute_metric_bundle(
        grader,
        pulses,
        avg_states,
        n_shots,
        input_states=input_states,
    )


def evaluate_reference_case(
    grader: Any,
    pulses: np.ndarray,
    n_shots: int,
    seed: int,
    input_states: Optional[Sequence[qt.Qobj]] = None,
) -> Tuple[Dict[str, Any], Sequence[qt.Qobj]]:
    start = time.perf_counter()
    if input_states is None:
        avg_states = grader.simulate_ensemble(pulses, n_shots=n_shots, seed=seed)
    else:
        avg_states = grader.simulate_ensemble_states(pulses, input_states=input_states, n_shots=n_shots, seed=seed)
    elapsed = time.perf_counter() - start
    metrics = _compute_metric_bundle(grader, pulses, avg_states, n_shots, input_states=input_states)
    metrics["method"] = "reference"
    metrics["runtime_s"] = float(elapsed)
    return metrics, avg_states


def evaluate_batched_case(
    grader: Any,
    pulses: np.ndarray,
    n_shots: int,
    seed: int,
    method: str = "block_krylov_recycling",
    input_states: Optional[Sequence[qt.Qobj]] = None,
) -> Tuple[Dict[str, Any], Sequence[qt.Qobj]]:
    start = time.perf_counter()
    avg_states = grader.simulate_ensemble_fast(
        pulses,
        n_shots=n_shots,
        seed=seed,
        input_states=input_states,
        method=method,
    )
    elapsed = time.perf_counter() - start
    metrics = _compute_metric_bundle(grader, pulses, avg_states, n_shots, input_states=input_states)
    metrics["method"] = method
    metrics["runtime_s"] = float(elapsed)
    return metrics, avg_states


def metric_differences(
    reference: Dict[str, Any],
    accelerated: Dict[str, Any],
    metric_names: Iterable[str],
) -> Dict[str, float]:
    output: Dict[str, float] = {}
    for metric in metric_names:
        ref_val = float(reference[metric])
        fast_val = float(accelerated[metric])
        abs_err = abs(ref_val - fast_val)
        rel_err = abs_err / max(abs(ref_val), 1.0e-12)
        output[f"{metric}_abs_err"] = abs_err
        output[f"{metric}_rel_err"] = rel_err
    return output


def pulse_stats(pulses: np.ndarray) -> Dict[str, float]:
    diffs = np.diff(pulses, axis=0) if len(pulses) > 1 else np.zeros_like(pulses)
    return {
        "pulse_l2": float(np.linalg.norm(pulses)),
        "pulse_max_abs": float(np.abs(pulses).max()),
        "pulse_mean_abs": float(np.abs(pulses).mean()),
        "pulse_diff_l2": float(np.linalg.norm(diffs)),
        "pulse_diff_max_abs": float(np.abs(diffs).max()) if len(diffs) else 0.0,
    }


def structure_stats(grader: Any) -> Dict[str, Any]:
    return {
        "nq_levels": int(grader.nq),
        "hilbert_dim": int(grader.hilbert_dim),
        "liouville_dim": int(grader.dim_liouv),
        "L_static_nnz": int(grader.L_static.nnz),
        "L_diss_nnz": int(grader.L_diss_sparse.nnz),
        "L_drift_nnz": int(grader.L_drift_base.nnz),
        "L_drive_re_nnz": int(grader.L_drive_re.nnz),
        "L_drive_im_nnz": int(grader.L_drive_im.nnz),
        "L_n1_nnz": int(grader.L_n1.nnz),
        "L_n2_nnz": int(grader.L_n2.nnz),
        "nnz_total_affine": int(
            grader.L_static.nnz
            + grader.L_drive_re.nnz
            + grader.L_drive_im.nnz
            + grader.L_n1.nnz
            + grader.L_n2.nnz
        ),
        "krylov_rtol": float(grader.krylov.rtol),
        "krylov_atol": float(grader.krylov.atol),
        "krylov_max_basis_dim": int(grader.krylov.max_basis_dim),
        "krylov_recycle_dim": int(grader.krylov.recycle_dim),
        "krylov_recycle_shift_tol": float(grader.krylov.recycle_shift_tol),
        "structure_guard_trace_tol": float(getattr(grader, "structure_guard_trace_tol", 0.0)),
        "structure_guard_neg_tol": float(getattr(grader, "structure_guard_neg_tol", 0.0)),
    }


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def dump_json(path: Path, payload: Dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def make_serializable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: make_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [make_serializable(v) for v in obj]
    if isinstance(obj, tuple):
        return [make_serializable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj
