#!/usr/bin/env python3
"""Exact zero-testing for logarithmic and mixed log-exp circuits (Theorem 2)."""

from __future__ import annotations

from fractions import Fraction
import math
import random
from typing import Callable, Dict, List, Sequence, Tuple

_MR_BASES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)


def is_probable_prime(n: int) -> bool:
    if n < 2:
        return False
    for p in _MR_BASES:
        if n == p:
            return True
        if n % p == 0:
            return False
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in _MR_BASES:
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


def find_prime(bits: int, seed: int) -> int:
    rng = random.Random(seed)
    p = rng.randrange(1 << (bits - 1), 1 << bits) | 1
    while not is_probable_prime(p):
        p += 2
    return p


def ppio(a: int, b: int) -> Tuple[int, int]:
    """Split a into (c, d) where rad(c) | b and gcd(d, b) = 1."""
    if a <= 1 or b <= 1:
        return (1, a)
    g = math.gcd(a, b)
    if g <= 1:
        return (1, a)
    c, d = g, a // g
    while (g := math.gcd(d, c)) > 1:
        c *= g
        d //= g
    return (c, d)


def _insert_atom(atoms: List[int], n: int) -> List[int]:
    if n <= 1:
        return atoms
    nxt: List[int] = []
    rem = n
    for b in atoms:
        if rem <= 1:
            nxt.append(b)
            continue
        g = math.gcd(b, rem)
        if g <= 1:
            nxt.append(b)
            continue
        cb, db = ppio(b, g)
        if db > 1:
            nxt.append(db)
        cr, dr = ppio(rem, g)
        rem = dr
        nxt = _insert_atom(nxt, g)
        if cb // g > 1:
            nxt = _insert_atom(nxt, cb // g)
        if cr // g > 1:
            nxt = _insert_atom(nxt, cr // g)
    if rem > 1:
        nxt.append(rem)
    return nxt


def coprime_log_basis(rationals: Sequence[Fraction]) -> Tuple[List[int], List[List[int]]]:
    """Factorization-free coprime basis over Q_{>0} (Bernstein 2005)."""
    qs = [Fraction(q) for q in rationals]
    if any(q <= 0 for q in qs):
        raise ValueError("log arguments must be strictly positive rationals")
    atoms: List[int] = []
    for q in qs:
        if q.numerator > 1:
            atoms = _insert_atom(atoms, q.numerator)
        if q.denominator > 1:
            atoms = _insert_atom(atoms, q.denominator)
    basis = sorted(set(atoms))

    def exps(n: int) -> List[int]:
        out = [0] * len(basis)
        for j, b in enumerate(basis):
            while n % b == 0:
                n //= b
                out[j] += 1
        assert n == 1
        return out

    matrix = [[en - ed for en, ed in zip(exps(q.numerator), exps(q.denominator))] for q in qs]
    return basis, matrix


def is_zero_log_polynomial(
    monomials: Sequence[Tuple[Fraction, Sequence[int]]],
    log_args: Sequence[Fraction],
) -> bool:
    """Deterministic polynomial-time zero-test for bounded-degree polynomials in ln(Q_{>0})."""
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
                for mono, mc in term.items():
                    for j, mij in enumerate(M[i]):
                        if mij:
                            nv = list(mono)
                            nv[j] += 1
                            kt = tuple(nv)
                            nxt[kt] = nxt.get(kt, Fraction(0)) + mc * mij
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
    """coRP modular zero-test for arithmetic circuits on ln(Q_{>0}) and exp(Q)."""
    _, M_log = coprime_log_basis(log_args) if log_args else ([], [])
    r = len(M_log[0]) if M_log else 0

    b_fracs = [Fraction(b) for b in exp_args]
    D = math.lcm(*(b.denominator for b in b_fracs)) if b_fracs else 1
    int_exps = [int(b * D) for b in b_fracs]
    g_exp = math.gcd(*int_exps) if int_exps else 0
    norm_exps = [ie // g_exp for ie in int_exps] if g_exp else [0] * len(int_exps)

    rng = random.Random(seed)
    for _ in range(trials):
        p = rng.randrange(1 << (prime_bits - 1), 1 << prime_bits) | 1
        while not is_probable_prime(p):
            p += 2
        L_res = [rng.randrange(2, p - 1) for _ in range(r)]
        log_vals = [sum(M_log[i][j] * L_res[j] for j in range(r)) % p for i in range(len(log_args))]
        if g_exp:
            y = rng.randrange(2, p - 1)
            y_inv = pow(y, p - 2, p)
            exp_vals = [pow(y, e, p) if e >= 0 else pow(y_inv, -e, p) for e in norm_exps]
        else:
            exp_vals = [1] * len(exp_args)
        if circuit_fn(log_vals, exp_vals, p) % p != 0:
            return False
    return True


if __name__ == "__main__":
    N = ((1 << 511) + 111) * ((1 << 513) + 75)
    assert is_zero_log_polynomial([(Fraction(1), (2, 0)), (Fraction(-4), (0, 2))], [Fraction(N * N), Fraction(N)])
    assert not is_zero_log_polynomial([(Fraction(1), (1, 0)), (Fraction(-1), (0, 1))], [Fraction(6), Fraction(5)])
    assert is_zero_mixed_circuit(
        lambda L, E, p: ((L[0] + E[0]) ** 2 - L[0] ** 2 - 2 * L[0] * E[0] - E[1]) % p,
        [Fraction(12)],
        [Fraction(3, 2), Fraction(3)],
    )
    assert not is_zero_mixed_circuit(lambda L, E, p: (E[0] - E[1]) % p, [], [Fraction(1, 2), Fraction(1, 3)])
    print("zero_test.py: ok")
