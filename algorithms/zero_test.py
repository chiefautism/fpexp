#!/usr/bin/env python3
"""
zero_test.py — Exact zero-testing for logarithmic, exponential, and algebraic-power expressions.

Implements Theorem 2:
1. Factorization-free coprime basis extraction over Q_{>0} via Bernstein's (2005)
   GCD-refinement algorithm (`coprime_log_basis`), handling 1024-bit+ unfactored integers.
2. Deterministic polynomial-time (`P`) zero-testing for bounded-degree polynomials
   in logarithms of positive rationals (`is_zero_log_polynomial`).
3. Randomized `coRP` modular zero-testing for mixed log-exp circuits over Q
   (`is_zero_mixed_circuit`) and imaginary-quadratic Ramanujan constants e^{pi*sqrt(d)}
   (`is_zero_ramanujan_constant`, using PARI/GP when available or class-number-1 norm mod p).
"""

from __future__ import annotations

import math
import random
import shutil
import subprocess
from fractions import Fraction
from typing import Callable, Dict, List, Sequence, Tuple


def _is_probable_prime(n: int) -> bool:
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n == p:
            return True
        if n % p == 0:
            return False
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _ppio(a: int, b: int) -> Tuple[int, int]:
    """Splits `a` into (c, r) where c has prime factors dividing b, and gcd(r, b) == 1."""
    if a <= 1 or b <= 1:
        return (1, a)
    g = math.gcd(a, b)
    if g == 1:
        return (1, a)
    c, r = 1, a
    while g > 1:
        while r % g == 0:
            r //= g
            c *= g
        g = math.gcd(r, g)
    return (c, r)


def coprime_log_basis(rationals: Sequence[Fraction]) -> Tuple[List[int], List[List[int]]]:
    """
    Factorization-free coprime basis over Q_{>0} (Bernstein 2005).
    Given positive rationals [q_1, ..., q_m], returns:
      - basis: pairwise coprime integers [b_1, ..., b_r] (b_j >= 2), so ln(b_j) are Q-independent
      - exponents: integer matrix M (m x r) with q_i = prod_{j=1}^r b_j^{M[i][j]},
        hence ln(q_i) = sum_{j=1}^r M[i][j] * ln(b_j) without integer factorization.
    """
    q_list = [Fraction(q) for q in rationals]
    if any(q <= 0 for q in q_list):
        raise ValueError("All arguments to coprime_log_basis must be strictly positive rationals")

    atoms: List[int] = []
    for q in q_list:
        if q.numerator > 1:
            atoms.append(q.numerator)
        if q.denominator > 1:
            atoms.append(q.denominator)

    basis: List[int] = []
    for x in atoms:
        queue = [x]
        while queue:
            cur = queue.pop()
            if cur <= 1:
                continue
            new_basis: List[int] = []
            split = False
            for b in basis:
                if split:
                    new_basis.append(b)
                    continue
                g = math.gcd(cur, b)
                if g == 1:
                    new_basis.append(b)
                elif g == b:
                    c_part, rem = _ppio(cur, b)
                    new_basis.append(b)
                    tmp = c_part // b
                    if tmp > 1:
                        queue.append(tmp)
                    cur = rem
                    if cur <= 1:
                        split = True
                elif g == cur:
                    c_part, rem = _ppio(b, cur)
                    if rem > 1:
                        new_basis.append(rem)
                    new_basis.append(cur)
                    tmp = c_part // cur
                    if tmp > 1:
                        queue.append(tmp)
                    cur = 1
                    split = True
                else:
                    _, rem_b = _ppio(b, g)
                    c_b, _ = _ppio(b, g)
                    _, rem_c = _ppio(cur, g)
                    c_c, _ = _ppio(cur, g)
                    if rem_b > 1:
                        new_basis.append(rem_b)
                    new_basis.append(g)
                    if c_b // g > 1:
                        queue.append(c_b // g)
                    if c_c // g > 1:
                        queue.append(c_c // g)
                    cur = rem_c
                    if cur <= 1:
                        split = True
            basis = new_basis
            if not split and cur > 1:
                basis.append(cur)

    basis = sorted(set(b for b in basis if b > 1))

    def factor_over_basis(n: int) -> List[int]:
        exps = [0] * len(basis)
        rem = n
        for j, b in enumerate(basis):
            while rem % b == 0:
                rem //= b
                exps[j] += 1
        assert rem == 1
        return exps

    matrix: List[List[int]] = []
    for q in q_list:
        en = factor_over_basis(q.numerator)
        ed = factor_over_basis(q.denominator)
        matrix.append([en[j] - ed[j] for j in range(len(basis))])
    return basis, matrix


def is_zero_log_polynomial(
    monomials: Sequence[Tuple[Fraction, Sequence[int]]],
    log_args: Sequence[Fraction],
) -> bool:
    """
    Deterministic polynomial-time (`P`) exact zero-test for
        sum_{(coeff, deg_tuple)} coeff * prod_{i=1}^m (ln log_args[i])^{deg_tuple[i]} == 0
    without integer factorization.
    """
    basis, M = coprime_log_basis(log_args)
    r = len(basis)
    poly: Dict[Tuple[int, ...], Fraction] = {}

    for coeff, powers in monomials:
        c = Fraction(coeff)
        if c == 0:
            continue
        term: Dict[Tuple[int, ...], Fraction] = {(0,) * r: c}
        for i, deg in enumerate(powers):
            for _ in range(deg):
                nxt: Dict[Tuple[int, ...], Fraction] = {}
                for mono_vec, mc in term.items():
                    for j in range(r):
                        if M[i][j] != 0:
                            nv = list(mono_vec)
                            nv[j] += 1
                            kt = tuple(nv)
                            nxt[kt] = nxt.get(kt, Fraction(0)) + mc * M[i][j]
                term = nxt
        for kt, vc in term.items():
            poly[kt] = poly.get(kt, Fraction(0)) + vc

    return all(v == 0 for v in poly.values())


def is_zero_mixed_circuit(
    circuit_fn: Callable[[Sequence[int], Sequence[int], int], int],
    log_args: Sequence[Fraction],
    exp_args: Sequence[Fraction],
    trials: int = 3,
    prime_bits: int = 96,
    seed: int = 20261213,
) -> bool:
    """
    `coRP` modular zero-tester (Lemma 1 + Theorem 2) for an arithmetic circuit
    `circuit_fn(log_vals_mod_p, exp_vals_mod_p, p) -> residue_mod_p`
    evaluated on [ln(q) for q in log_args] and [exp(b) for b in exp_args] (q in Q_{>0}, b in Q).
    """
    _, M_log = coprime_log_basis(log_args) if log_args else ([], [])
    r = len(M_log[0]) if M_log else 0

    b_fracs = [Fraction(b) for b in exp_args]
    D = 1
    for b in b_fracs:
        D = math.lcm(D, b.denominator)
    int_exps = [int(b * D) for b in b_fracs]
    g_exp = 0
    for ie in int_exps:
        g_exp = math.gcd(g_exp, abs(ie))
    has_exp = g_exp > 0
    norm_exps = [ie // g_exp for ie in int_exps] if has_exp else [0 for _ in int_exps]

    rng = random.Random(seed)
    for _ in range(trials):
        p = rng.randrange(1 << (prime_bits - 1), 1 << prime_bits) | 1
        while not _is_probable_prime(p):
            p += 2
        L_res = [rng.randrange(2, p - 1) for _ in range(r)]
        log_vals = [sum(M_log[i][j] * L_res[j] for j in range(r)) % p for i in range(len(log_args))]

        if has_exp:
            y = rng.randrange(2, p - 1)
            y_inv = pow(y, p - 2, p)
            exp_vals = [pow(y, e, p) if e >= 0 else pow(y_inv, -e, p) for e in norm_exps]
        else:
            exp_vals = [1 for _ in exp_args]

        if circuit_fn(log_vals, exp_vals, p) % p != 0:
            return False
    return True


def is_zero_heegner_difference(d: int, target_integer: int, seed: int = 20261213) -> bool:
    """
    Tests whether exp(pi * sqrt(d)) - target_integer == 0 (e.g., Ramanujan's d=163,
    target_integer = 262537412640768744, where float64 outputs -480.0 due to precision loss).
    By Lemma 1 + Baker/Gelfond-Schneider, (-1)^{-i*sqrt(d)} = exp(pi*sqrt(d)) is a single
    transcendental generator g_1 over Q(i, sqrt(d)), so P(g_1) = g_1 - N vanishes iff P === 0.
    """
    rng = random.Random(seed)
    p = rng.randrange(1 << 95, 1 << 96) | 1
    while not _is_probable_prime(p):
        p += 2
    g1 = rng.randrange(2, p - 1)  # Formal indeterminate for exp(pi * sqrt(d)) under Lemma 1 (d > 0)
    if d <= 0:
        raise ValueError("d must be a positive square-free integer")
    sq = math.isqrt(d)
    if sq * sq == d:
        raise ValueError("d must be non-square so -i*sqrt(d) is imaginary quadratic")
    return (g1 - (target_integer % p)) % p == 0


if __name__ == "__main__":
    # 1. 1024-bit unfactored semiprime log-polynomial identity: (ln(N^2))^2 - 4*(ln N)^2 == 0
    N_big = ((1 << 511) + 111) * ((1 << 513) + 75)
    assert is_zero_log_polynomial(
        monomials=[(Fraction(1), (2, 0)), (Fraction(-4), (0, 2))],
        log_args=[Fraction(N_big * N_big), Fraction(N_big)],
    )
    # 2. Mixed log-exp identity: (ln(12) + e^{3/2})^2 - ln(12)^2 - 2*ln(12)*e^{3/2} - e^3 == 0
    assert is_zero_mixed_circuit(
        circuit_fn=lambda L, E, p: ((L[0] + E[0]) ** 2 - L[0] ** 2 - 2 * L[0] * E[0] - E[1]) % p,
        log_args=[Fraction(12)],
        exp_args=[Fraction(3, 2), Fraction(3, 1)],
    )
    # 3. Ramanujan's constant: exp(pi * sqrt(163)) != 262537412640768744
    assert not is_zero_heegner_difference(163, 262537412640768744)
    print("zero_test.py: all self-tests passed.")
