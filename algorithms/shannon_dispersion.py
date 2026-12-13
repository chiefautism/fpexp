#!/usr/bin/env python3
"""Exact transcendence and equality tests for Shannon channel dispersion / varentropy (Theorem 5.2)."""

from __future__ import annotations

from fractions import Fraction
from typing import Optional, Sequence, Tuple

try:
    from .zero_test import is_zero_log_polynomial
except ImportError:
    from zero_test import is_zero_log_polynomial


def _check_probs(probs: Sequence[Fraction]) -> list[Fraction]:
    ps = [Fraction(x) for x in probs]
    if not ps or any(x <= 0 for x in ps) or sum(ps) != 1:
        raise ValueError("probs must be strictly positive rationals summing to 1")
    return ps


def is_natural_varentropy_algebraic(probs: Sequence[Fraction]) -> bool:
    """V_e(p) is algebraic over Q iff p is uniform."""
    ps = _check_probs(probs)
    return all(x == ps[0] for x in ps)


def check_binary_varentropy(probs: Sequence[Fraction]) -> Tuple[bool, Optional[Fraction]]:
    """V_2(p) is algebraic iff p_i / p_j in 2^Q for all i, j; returns exact Fraction when algebraic."""
    ps = _check_probs(probs)
    shifts = []
    for p in ps:
        ratio = p / ps[0]
        num, den = ratio.numerator, ratio.denominator
        if (num & (num - 1)) != 0 or (den & (den - 1)) != 0:
            return (False, None)
        shifts.append((num.bit_length() - 1) - (den.bit_length() - 1))
    v2 = sum(
        (ps[i] * ps[j] * (shifts[i] - shifts[j]) ** 2 for i in range(len(ps)) for j in range(len(ps))),
        Fraction(0),
    )
    return (True, v2 / 2)


def are_varentropies_equal(probs_a: Sequence[Fraction], probs_b: Sequence[Fraction]) -> bool:
    """Factorization-free deterministic polynomial-time test for V_e(p) == V_e(q)."""
    pa, pb = _check_probs(probs_a), _check_probs(probs_b)
    na, nb = len(pa), len(pb)
    total = na + nb

    def mono(i: int, j: int) -> Tuple[int, ...]:
        v = [0] * total
        v[i] += 1
        v[j] += 1
        return tuple(v)

    monomials = []
    for i in range(na):
        monomials.append((pa[i], mono(i, i)))
        for j in range(na):
            monomials.append((-pa[i] * pa[j], mono(i, j)))
    for i in range(nb):
        monomials.append((-pb[i], mono(na + i, na + i)))
        for j in range(nb):
            monomials.append((pb[i] * pb[j], mono(na + i, na + j)))
    return is_zero_log_polynomial(monomials, pa + pb)


def bsc_capacity_dispersion_trdeg(q: Fraction) -> int:
    """Exact trdeg_Q Q(C_2(q), V_2(q)) for BSC(q) with rational q in (0, 1)."""
    q = Fraction(q)
    if not (0 < q < 1):
        raise ValueError("q must lie in (0, 1)")
    if q == Fraction(1, 2):
        return 0
    a, b = q.numerator, q.denominator
    triple = (a, b - a, b)
    has_one = 1 in triple
    has_pow2 = any(x >= 2 and (x & (x - 1)) == 0 for x in triple)
    return 1 if (has_one and has_pow2) else 2


if __name__ == "__main__":
    assert check_binary_varentropy([Fraction(1, 6), Fraction(1, 6), Fraction(1, 3), Fraction(1, 3)]) == (True, Fraction(2, 9))
    assert bsc_capacity_dispersion_trdeg(Fraction(1, 2)) == 0
    assert bsc_capacity_dispersion_trdeg(Fraction(1, 5)) == 1
    assert bsc_capacity_dispersion_trdeg(Fraction(1, 4)) == 1
    assert bsc_capacity_dispersion_trdeg(Fraction(1, 6)) == 2
    assert bsc_capacity_dispersion_trdeg(Fraction(1, 100)) == 2

    N = ((1 << 511) + 111) * ((1 << 513) + 75)
    assert are_varentropies_equal(
        [Fraction(1, N), Fraction(2, N), Fraction(N - 3, N)],
        [Fraction(N - 3, N), Fraction(1, N), Fraction(2, N)],
    )
    print("shannon_dispersion.py: ok")
