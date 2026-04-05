from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def load_reference_pulse(path: Path) -> np.ndarray:
    return np.load(path)


def resample_pulse(pulses: np.ndarray, new_steps: int) -> np.ndarray:
    if len(pulses) == new_steps:
        return pulses.copy()

    old_grid = np.linspace(0.0, 1.0, len(pulses))
    new_grid = np.linspace(0.0, 1.0, new_steps)
    out = np.zeros((new_steps, pulses.shape[1]), dtype=float)
    for channel in range(pulses.shape[1]):
        out[:, channel] = np.interp(new_grid, old_grid, pulses[:, channel])
    return out


def scale_pulse(pulses: np.ndarray, scale: float) -> np.ndarray:
    return pulses * float(scale)


def rotate_iq(pulses: np.ndarray, phase_rad: float) -> np.ndarray:
    c = np.cos(phase_rad)
    s = np.sin(phase_rad)
    out = np.zeros_like(pulses)
    out[:, 0] = c * pulses[:, 0] - s * pulses[:, 1]
    out[:, 1] = s * pulses[:, 0] + c * pulses[:, 1]
    return out


def add_drag_like_quadrature(pulses: np.ndarray, strength: float) -> np.ndarray:
    out = pulses.copy()
    deriv = np.gradient(pulses[:, 0])
    out[:, 1] = out[:, 1] + strength * deriv
    return out


def generate_fourier_pulse(
    n_steps: int,
    amplitude: float,
    seed: int,
    harmonics: int = 5,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 1.0, n_steps, endpoint=False)
    pulse = np.zeros((n_steps, 2), dtype=float)

    for channel in range(2):
        series = np.zeros(n_steps, dtype=float)
        for k in range(1, harmonics + 1):
            a = rng.normal(0.0, 1.0) / k
            b = rng.normal(0.0, 1.0) / k
            series += a * np.sin(2.0 * np.pi * k * t) + b * np.cos(2.0 * np.pi * k * t)
        window = np.sin(np.pi * t) ** 2
        series *= window
        peak = np.max(np.abs(series))
        if peak > 0:
            series = amplitude * series / peak
        pulse[:, channel] = series
    return pulse


def build_representative_pulse_suite(reference_pulse: np.ndarray) -> List[Tuple[str, np.ndarray]]:
    amp = float(np.max(np.abs(reference_pulse)))
    suite = [
        ("reference", reference_pulse.copy()),
        ("scaled_0p85", scale_pulse(reference_pulse, 0.85)),
        ("rotated_20deg", rotate_iq(reference_pulse, np.deg2rad(20.0))),
        ("drag_augmented", add_drag_like_quadrature(reference_pulse, 0.25)),
        ("fourier_seed11", generate_fourier_pulse(len(reference_pulse), amp, seed=11)),
        ("fourier_seed29", generate_fourier_pulse(len(reference_pulse), amp, seed=29)),
    ]
    return suite


def build_screening_candidates(
    reference_pulse: np.ndarray,
    count: int,
    base_seed: int = 100,
) -> List[Tuple[str, np.ndarray]]:
    amp = float(np.max(np.abs(reference_pulse)))
    candidates: List[Tuple[str, np.ndarray]] = []

    phase_angles = [0.0, 10.0, -10.0, 20.0]
    scales = [0.8, 0.9, 1.0, 1.1]
    for i, (phase_deg, scale) in enumerate(zip(phase_angles, scales)):
        pulse = rotate_iq(scale_pulse(reference_pulse, scale), np.deg2rad(phase_deg))
        candidates.append((f"reference_family_{i:02d}", pulse))

    seed = base_seed
    while len(candidates) < count:
        pulse = generate_fourier_pulse(len(reference_pulse), amp, seed=seed)
        candidates.append((f"fourier_family_{seed}", pulse))
        seed += 1

    return candidates[:count]


def build_near_tie_candidates(
    reference_pulse: np.ndarray,
    count: int,
    seed: int = 314,
) -> List[Tuple[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    candidates: List[Tuple[str, np.ndarray]] = []
    amp = float(np.max(np.abs(reference_pulse)))

    for idx in range(count):
        scale = 1.0 + rng.normal(0.0, 0.025)
        phase = np.deg2rad(rng.normal(0.0, 4.0))
        drag = rng.normal(0.0, 0.06)
        low_rank_noise = generate_fourier_pulse(
            n_steps=len(reference_pulse),
            amplitude=0.08 * amp,
            seed=seed + idx,
            harmonics=2,
        )
        pulse = rotate_iq(scale_pulse(reference_pulse, scale), phase)
        pulse = add_drag_like_quadrature(pulse, drag)
        pulse = pulse + 0.18 * low_rank_noise
        candidates.append((f"near_tie_{idx:02d}", pulse))
    return candidates


def mutate_pulse(
    pulse: np.ndarray,
    rng: np.random.Generator,
    amplitude_jitter: float = 0.03,
    phase_jitter_deg: float = 5.0,
    drag_jitter: float = 0.08,
    noise_scale: float = 0.05,
) -> np.ndarray:
    amp = float(np.max(np.abs(pulse)))
    scale = 1.0 + rng.normal(0.0, amplitude_jitter)
    phase = np.deg2rad(rng.normal(0.0, phase_jitter_deg))
    drag = rng.normal(0.0, drag_jitter)
    mutated = rotate_iq(scale_pulse(pulse, scale), phase)
    mutated = add_drag_like_quadrature(mutated, drag)
    if noise_scale > 0.0:
        noise = generate_fourier_pulse(
            n_steps=len(pulse),
            amplitude=noise_scale * max(amp, 1.0),
            seed=int(rng.integers(1, 10_000_000)),
            harmonics=3,
        )
        mutated = mutated + noise
    return mutated
