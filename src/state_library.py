from __future__ import annotations

from typing import List

import numpy as np
import qutip as qt


def build_cardinal_product_states(nq_levels: int) -> List[qt.Qobj]:
    b0 = qt.basis(nq_levels, 0)
    b1 = qt.basis(nq_levels, 1)
    plus = (b0 + b1).unit()
    minus = (b0 - b1).unit()
    plus_i = (b0 + 1j * b1).unit()
    minus_i = (b0 - 1j * b1).unit()
    single = [b0, b1, plus, minus, plus_i, minus_i]
    return [qt.tensor(s1, s2) for s1 in single for s2 in single]


def _random_embedded_two_qubit_state(nq_levels: int, rng: np.random.Generator) -> qt.Qobj:
    vec4 = rng.normal(size=4) + 1j * rng.normal(size=4)
    vec4 /= np.linalg.norm(vec4)
    full = np.zeros(nq_levels * nq_levels, dtype=complex)
    index_map = [0, 1, nq_levels, nq_levels + 1]
    full[index_map] = vec4
    return qt.Qobj(full, dims=[[nq_levels, nq_levels], [1, 1]]).unit()


def build_shared_generator_probe_states(
    nq_levels: int,
    count: int,
    seed: int = 2026,
) -> List[qt.Qobj]:
    cardinal = build_cardinal_product_states(nq_levels)
    if count <= len(cardinal):
        return cardinal[:count]

    rng = np.random.default_rng(seed)
    states = list(cardinal)
    while len(states) < count:
        states.append(_random_embedded_two_qubit_state(nq_levels, rng))
    return states[:count]
