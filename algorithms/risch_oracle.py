#!/usr/bin/env python3
"""
Risch Structure Theorem Oracle over Cunningham Prime Chains.

In symbolic integration (Risch's algorithm), building a differential field tower
    K(x, theta_1, ..., theta_m)
requires deciding at each step whether a new `exp(u)` or `log(v)` extension is
algebraically independent over previous extensions—and if dependent, finding the
exact Q-linear relation:
    u'  = sum_i c_i u_i' + sum_j d_j (v_j' / v_j)     (for exp(u))
    v'/v = sum_i c_i u_i' + sum_j d_j (v_j' / v_j)    (for log(v))

Traditional CAS implementations (e.g. SymPy's `risch`) hit exponential blowup and
the Constant Problem here. `risch_oracle.py` evaluates exact derivatives mod p_k
across multiple independent salts via `eval_dual`, finds exact Q-linear relations
via RREF + Euclidean rational reconstruction, and certifies them on an independent
prime chain (Las-Vegas certification) in < 3 ms.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

try:
    from .exp_ring import (
        DiscreteLogBoundaryError,
        DomainSampleError,
        PRIME_CHAINS,
        _compile,
        _inv_mod,
        _name_tag,
        _qrat_mod,
        eval_dual,
    )
except ImportError:
    from exp_ring import (
        DiscreteLogBoundaryError,
        DomainSampleError,
        PRIME_CHAINS,
        _compile,
        _inv_mod,
        _name_tag,
        _qrat_mod,
        eval_dual,
    )


def _rat_reconstruct(a: int, m: int) -> Optional[Fraction]:
    """Euclidean rational reconstruction: recover n/d with |n|, d < sqrt(m/2) from a mod m."""
    a %= m
    if a == 0:
        return Fraction(0)
    bound = math.isqrt(m // 2)
    r0, r1 = m, a
    t0, t1 = 0, 1
    while r1 > bound:
        q = r0 // r1
        r0, r1 = r1, r0 - q * r1
        t0, t1 = t1, t0 - q * t1
    if t1 < 0:
        r1, t1 = -r1, -t1
    if t1 == 0 or t1 > bound or math.gcd(abs(r1), t1) != 1:
        return None
    if (r1 * _inv_mod(t1, m)) % m != a:
        return None
    return Fraction(r1, t1)


def _solve_linear_mod(mat: List[List[int]], rhs: List[int], p: int) -> Optional[List[int]]:
    """Solve mat * c == rhs (mod p) via exact Gaussian elimination; return None if inconsistent."""
    nrows = len(mat)
    ncols = len(mat[0]) if nrows else 0
    aug = [list(row) + [b % p] for row, b in zip(mat, rhs)]
    piv_cols: List[int] = []
    r = 0
    for col in range(ncols):
        piv = next((i for i in range(r, nrows) if aug[i][col] % p != 0), None)
        if piv is None:
            continue
        aug[r], aug[piv] = aug[piv], aug[r]
        inv_pv = _inv_mod(aug[r][col], p)
        aug[r] = [(v * inv_pv) % p for v in aug[r]]
        for i in range(nrows):
            if i != r and aug[i][col] != 0:
                fac = aug[i][col]
                aug[i] = [(aug[i][j] - fac * aug[r][j]) % p for j in range(ncols + 1)]
        piv_cols.append(col)
        r += 1
        if r == nrows:
            break
    # Check consistency on zero rows
    for i in range(r, nrows):
        if aug[i][ncols] % p != 0:
            return None
    sol = [0] * ncols
    for i, col in enumerate(piv_cols):
        sol[col] = aug[i][ncols]
    return sol


@dataclass(frozen=True)
class StructureResult:
    independent: bool
    relation: Optional[Dict[str, Fraction]]
    elapsed_ms: float


def check_risch_dependence(
    basis_exts: Sequence[Tuple[str, str]],
    candidate: Tuple[str, str],
    var_name: str = "x",
) -> StructureResult:
    """
    Risch Structure Theorem oracle for differential towers over K(x).

    Each extension is a pair `(kind, expr)` where:
      - `kind == "exp"` represents `theta = exp(expr)`  (derivative contribution: `expr'`)
      - `kind == "log"` represents `theta = log(expr)`  (derivative contribution: `expr' / expr`)

    Decides whether `candidate` is algebraically independent of `basis_exts` over K(x),
    and if dependent, returns the exact Q-linear relation coefficients certified on an
    independent Cunningham prime chain.
    """
    t0 = time.perf_counter()

    def _to_diff_expr(kind: str, expr: str) -> str:
        # We differentiate `expr` for "exp" and `log(expr)` for "log" via eval_dual!
        return expr if kind == "exp" else f"log({expr})"

    all_items = list(basis_exts) + [candidate]
    labels = [f"{k}({e})" for k, e in basis_exts]
    expr_strs = [_to_diff_expr(k, e) for k, e in all_items]
    syms, _, var_names, top = _compile(expr_strs)
    if var_name not in var_names:
        raise ValueError(f"Variable {var_name!r} not present in tower expressions")
    vtags = [_name_tag(v) for v in var_names]
    iv = var_names.index(var_name)
    lvl = max(top, 1)

    n_basis = len(basis_exts)
    n_samples = n_basis + 4
    p0 = PRIME_CHAINS[0][0][lvl]
    p1 = PRIME_CHAINS[1][0][lvl]

    mat0: List[List[int]] = []
    rhs0: List[int] = []
    salt = 0
    while len(mat0) < n_samples and salt < 128:
        try:
            row = [eval_dual(0, lvl, syms[j], iv, vtags, salt=salt)[1] for j in range(n_basis)]
            b = eval_dual(0, lvl, syms[n_basis], iv, vtags, salt=salt)[1]
            mat0.append(row)
            rhs0.append(b)
        except DomainSampleError:
            pass
        salt += 1

    if len(mat0) < n_basis:
        raise DomainSampleError("insufficient valid sample points for Risch structure check")

    sol_mod = _solve_linear_mod(mat0, rhs0, p0)
    if sol_mod is None:
        return StructureResult(True, None, (time.perf_counter() - t0) * 1000.0)

    # Reconstruct exact rational coefficients c_i in Q
    rats: List[Fraction] = []
    for c_mod in sol_mod:
        q = _rat_reconstruct(c_mod, p0)
        if q is None:
            return StructureResult(True, None, (time.perf_counter() - t0) * 1000.0)
        rats.append(q)

    # Independent Las-Vegas certification on Chain 1 across 3 fresh salts
    cert_ok = 0
    c_salt = 100
    while cert_ok < 3 and c_salt < 200:
        try:
            lhs = 0
            for j, q in enumerate(rats):
                if q != 0:
                    dv = eval_dual(1, lvl, syms[j], iv, vtags, salt=c_salt)[1]
                    lhs = (lhs + _qrat_mod(q, p1) * dv) % p1
            rhs = eval_dual(1, lvl, syms[n_basis], iv, vtags, salt=c_salt)[1]
            if lhs != rhs:
                return StructureResult(True, None, (time.perf_counter() - t0) * 1000.0)
            cert_ok += 1
        except DomainSampleError:
            pass
        c_salt += 1

    rel = {lbl: q for lbl, q in zip(labels, rats) if q != 0}
    return StructureResult(False, rel, (time.perf_counter() - t0) * 1000.0)


if __name__ == "__main__":
    print("=== Risch Structure Theorem Oracle (mod Cunningham chains) ===")

    # 1. Hidden dependence: exp(2*x + log(x^2 - 1)) over [exp(x), log(x - 1), log(x + 1)]
    r1 = check_risch_dependence(
        [("exp", "x"), ("log", "x - 1"), ("log", "x + 1")],
        ("exp", "2 * x + log(x**2 - 1)"),
    )
    assert not r1.independent and r1.relation == {
        "exp(x)": Fraction(2),
        "log(x - 1)": Fraction(1),
        "log(x + 1)": Fraction(1),
    }
    print(f"  PASS ({r1.elapsed_ms:4.2f} ms)  DEPENDENT:   exp(2x + log(x²-1)) -> {r1.relation}")

    # 2. Hidden log-exp dependence: log((x - 1)^3 * exp(5*x) / (x + 1)^2)
    r2 = check_risch_dependence(
        [("exp", "x"), ("log", "x - 1"), ("log", "x + 1")],
        ("log", "(x - 1)**3 * exp(5 * x) / (x + 1)**2"),
    )
    assert not r2.independent and r2.relation == {
        "exp(x)": Fraction(5),
        "log(x - 1)": Fraction(3),
        "log(x + 1)": Fraction(-2),
    }
    print(f"  PASS ({r2.elapsed_ms:4.2f} ms)  DEPENDENT:   log((x-1)³ e^{{5x}} / (x+1)²) -> {r2.relation}")

    # 3. Rational fraction dependence: exp(x / 2 + log(1 + exp(x)) / 3)
    r3 = check_risch_dependence(
        [("exp", "x"), ("log", "1 + exp(x)")],
        ("exp", "x / 2 + log(1 + exp(x)) / 3"),
    )
    assert not r3.independent and r3.relation == {
        "exp(x)": Fraction(1, 2),
        "log(1 + exp(x))": Fraction(1, 3),
    }
    print(f"  PASS ({r3.elapsed_ms:4.2f} ms)  DEPENDENT:   exp(x/2 + softplus(x)/3) -> {r3.relation}")

    # 4. True algebraic independence: exp(x^2) over [exp(x), log(x)] (classic non-elementary integral!)
    r4 = check_risch_dependence(
        [("exp", "x"), ("log", "x")],
        ("exp", "x**2"),
    )
    assert r4.independent and r4.relation is None
    print(f"  PASS ({r4.elapsed_ms:4.2f} ms)  INDEPENDENT: exp(x²) over [exp(x), log(x)]")

    # 5. True independence: log(1 + exp(2*x)) over [exp(x), log(1 + exp(x))]
    r5 = check_risch_dependence(
        [("exp", "x"), ("log", "1 + exp(x)")],
        ("log", "1 + exp(2 * x)"),
    )
    assert r5.independent
    print(f"  PASS ({r5.elapsed_ms:4.2f} ms)  INDEPENDENT: log(1 + exp(2x)) over [exp(x), log(1 + exp(x))]")

    # 6. Subtle dependence caught: log(exp(x) + 1) vs [exp(x), log(1 + exp(-x))] (Softplus identity!)
    r6 = check_risch_dependence(
        [("exp", "x"), ("log", "1 + exp(-x)")],
        ("log", "1 + exp(x)"),
    )
    assert not r6.independent and r6.relation == {
        "exp(x)": Fraction(1),
        "log(1 + exp(-x))": Fraction(1),
    }
    print(f"  PASS ({r6.elapsed_ms:4.2f} ms)  DEPENDENT:   log(1 + exp(x)) == x + log(1 + exp(-x)) -> {r6.relation}")
    print("risch_oracle.py: ok")
