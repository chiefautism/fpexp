#!/usr/bin/env python3
"""
shannon_dispersion.py — Exact second-order Shannon coding & varentropy checks.

Implements Theorem 5(2):
- Exact factorization-free test of whether natural varentropy V_e(p) or binary
  varentropy (dispersion) V_2(p) is algebraic, returning the exact Fraction value
  of V_2(p) whenever p_i / p_j in 2^Q.
- Factorization-free polynomial-time test of V(p) == V(q) even on unfactored
  1024-bit rational probabilities.
- Exact transcendence degree of (Capacity, Dispersion) for a Binary Symmetric Channel BSC(q).
"""

from __future__ import annotations

import os
import sys
from fractions import Fraction
from typing import Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zero_test import coprime_log_basis, is_zero_log_polynomial


def is_natural_varentropy_algebraic(probs: Sequence[Fraction]) -> bool:
    """
    By Theorem 5(2), V_e(p) is algebraic over Q iff p is uniform (p_1 == ... == p_m).
    """
    p_list = [Fraction(x) for x in probs]
    if not p_list or any(x <= 0 for x in p_list) or sum(p_list) != 1:
        raise ValueError("probs must be strictly positive rationals summing to 1")
    return all(x == p_list[0] for x in p_list)


def check_binary_varentropy(probs: Sequence[Fraction]) -> Tuple[bool, Optional[Fraction]]:
    """
    By Theorem 5(2), binary varentropy V_2(p) = Var(-log_2 p_i) is algebraic iff
    p_i / p_j in 2^Q for all i, j. For rational probabilities p_i in Q_{>0},
    p_i / p_j in 2^Q iff p_i / p_j = 2^{k_i - k_j} with integer exponents k_i in Z,
    in which case V_2(p) is an exact rational number returned here as a Fraction.
    """
    p_list = [Fraction(x) for x in probs]
    if not p_list or any(x <= 0 for x in p_list) or sum(p_list) != 1:
        raise ValueError("probs must be strictly positive rationals summing to 1")

    shifts = []
    for p in p_list:
        ratio = p / p_list[0]
        num, den = ratio.numerator, ratio.denominator
        if (num & (num - 1)) != 0 or (den & (den - 1)) != 0:
            return (False, None)
        k = (num.bit_length() - 1) - (den.bit_length() - 1)
        shifts.append(k)

    # Since log_2(p_i) - log_2(p_j) = shifts[i] - shifts[j],
    # V_2(p) = (1/2) * sum_{i,j} p_i * p_j * (shifts[i] - shifts[j])^2
    v2 = Fraction(0)
    m = len(p_list)
    for i in range(m):
        for j in range(m):
            diff = shifts[i] - shifts[j]
            v2 += p_list[i] * p_list[j] * (diff * diff)
    return (True, v2 / 2)


def are_varentropies_equal(probs_a: Sequence[Fraction], probs_b: Sequence[Fraction]) -> bool:
    """
    Factorization-free deterministic polynomial-time test deciding V_e(p) == V_e(q)
    (equivalently V_2(p) == V_2(q)) via Bernstein's coprime basis.
    """
    pa = [Fraction(x) for x in probs_a]
    pb = [Fraction(x) for x in probs_b]
    if sum(pa) != 1 or sum(pb) != 1 or any(x <= 0 for x in pa + pb):
        raise ValueError("Both distributions must be strictly positive rationals summing to 1")

    all_args = pa + pb
    na, nb = len(pa), len(pb)
    total = na + nb
    monomials = []

    def unit_vec(idx: int, deg: int = 1):
        v = [0] * total
        v[idx] = deg
        return tuple(v)

    def pair_vec(i1: int, i2: int):
        v = [0] * total
        v[i1] += 1
        v[i2] += 1
        return tuple(v)

    # V(pa) = sum_i pa_i (ln pa_i)^2 - (sum_i pa_i ln pa_i)^2
    for i in range(na):
        monomials.append((pa[i], unit_vec(i, 2)))
        for j in range(na):
            monomials.append((-pa[i] * pa[j], pair_vec(i, j)))

    # - V(pb)
    for i in range(nb):
        monomials.append((-pb[i], unit_vec(na + i, 2)))
        for j in range(nb):
            monomials.append((pb[i] * pb[j], pair_vec(na + i, na + j)))

    return is_zero_log_polynomial(monomials, all_args)


def bsc_capacity_dispersion_trdeg(q: Fraction) -> int:
    """
    Returns exact transcendence degree over Q of (C_2(q), V_2(q)) for BSC(q) with q in Q cap (0, 1):
      trdeg_Q Q(C_2(q), V_2(q)) = dim_Q span_Q{ln 2, ln q, ln(1 - q)} - 1:
      - q = 1/2 -> C_2 = 0, V_2 = 0 -> trdeg = 0
      - q in {1/(2^k + 1), 2^k/(2^k + 1) : k >= 1} -> V_2 rational, C_2 transcendental -> trdeg = 1
      - q in {1/2^k, (2^k - 1)/2^k : k >= 2} -> (2^k - 1)*V_2 = (C_2 + k - 1)^2 -> trdeg = 1
      - all other rational q in (0, 1) -> C_2 and V_2 algebraically independent -> trdeg = 2
    """
    q = Fraction(q)
    if not (0 < q < 1):
        raise ValueError("BSC crossover probability q must lie in (0, 1)")
    if q == Fraction(1, 2):
        return 0
    a, b = q.numerator, q.denominator
    triple = (a, b - a, b)
    has_one = 1 in triple
    has_even_pow2 = any(x >= 2 and (x & (x - 1)) == 0 for x in triple)
    return 1 if (has_one and has_even_pow2) else 2


if __name__ == "__main__":
    # Non-trivial example from Theorem 5(2): p = (1/6, 1/6, 1/3, 1/3) -> H_2 transcendental, V_2 = 2/9
    is_alg, val = check_binary_varentropy([Fraction(1, 6), Fraction(1, 6), Fraction(1, 3), Fraction(1, 3)])
    assert is_alg is True and val == Fraction(2, 9)

    assert bsc_capacity_dispersion_trdeg(Fraction(1, 2)) == 0
    assert bsc_capacity_dispersion_trdeg(Fraction(1, 5)) == 1   # 1 / (2^2 + 1): V_2 rational
    assert bsc_capacity_dispersion_trdeg(Fraction(1, 4)) == 1   # 1 / 2^2: 3*V_2 = (C_2 + 1)^2
    assert bsc_capacity_dispersion_trdeg(Fraction(1, 6)) == 2
    assert bsc_capacity_dispersion_trdeg(Fraction(1, 100)) == 2 # 1% bit-flip channel

    # 1024-bit unfactored semiprime distribution permutation invariance
    N = ((1 << 511) + 111) * ((1 << 513) + 75)
    d1 = [Fraction(1, N), Fraction(2, N), Fraction(N - 3, N)]
    d2 = [Fraction(N - 3, N), Fraction(1, N), Fraction(2, N)]
    assert are_varentropies_equal(d1, d2) is True
    print("shannon_dispersion.py: all self-tests passed.")
