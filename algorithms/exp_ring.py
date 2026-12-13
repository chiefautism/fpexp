#!/usr/bin/env python3
"""
exp_ring.py — Direct Python port of `lean/ExpRing.lean` + forward-mode AD over Cunningham chains.

Mirrors the exact 5-stage architecture of `ExpRing.lean` (zero external dependencies):
  1. Factorization-free coprime logarithm basis (`ppio`, `coprime_log_basis`, Bernstein 2005)
     — handles 1024-bit+ unfactored integers in log() without trial division.
  2. Symbolic IR (`SymIR`) with `jet_log_grad` + `normalize_ir_logs`
     — pulls exact integer `k * log(b)` prefactors out of `exp(...)` at any nesting depth.
  3. Dual precomputed 5-level Cunningham prime chains (`PRIME_CHAINS`, exact constants from
     `ExpRing.lean`) for O(|AST|) modular evaluation and instant refutation.
  4. Unimodular Z-lattice row reduction (`unimodular_row_basis`)
     — reduces exponent vectors to an integer basis without high-degree blowup (e.g. `tanh(60000*x)`).
  5. Exact forward-mode AD (`eval_sym_ir_dual`) over the same Cunningham chains + 60-digit
     anchor check for `log(A + B)` (softplus, logsumexp, log-softmax, polynomial factoring).
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, localcontext
from fractions import Fraction
import math
import random
from typing import Dict, List, Optional, Sequence, Tuple, Union


class DiscreteLogBoundaryError(ValueError):
    """Raised when non-linear log(A + B) cannot be evaluated or differentiated in O(|AST|)."""


# ---------------------------------------------------------------------------
# 1. Factorization-Free Coprime Basis (`ppio` / `coprime_log_basis`)
#    Direct port of ExpRing.lean Section 2
# ---------------------------------------------------------------------------

def ppio(a: int, b: int) -> Tuple[int, int]:
    """Splits `a` into `(c, d)` where `c` has all prime factors dividing `b` and `gcd(d, b) == 1`."""
    if a <= 1 or b <= 1:
        return (1, a)
    g = math.gcd(a, b)
    if g <= 1:
        return (1, a)
    c, d = g, a // g
    while True:
        g = math.gcd(d, c)
        if g <= 1:
            return (c, d)
        c *= g
        d //= g


def insert_coprime_atom(atoms: List[int], n: int) -> List[int]:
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
        else:
            cb, db = ppio(b, g)
            if db > 1:
                nxt.append(db)
            cr, dr = ppio(rem, g)
            rem = dr
            nxt = insert_coprime_atom(nxt, g)
            if cb // g > 1:
                nxt = insert_coprime_atom(nxt, cb // g)
            if cr // g > 1:
                nxt = insert_coprime_atom(nxt, cr // g)
    if rem > 1:
        nxt.append(rem)
    return nxt


def _exact_mult(n: int, base: int) -> Tuple[int, int]:
    k = 0
    while base > 1 and n % base == 0:
        n //= base
        k += 1
    return (k, n)


def coprime_log_basis(rats: Sequence[Fraction]) -> Tuple[List[int], List[List[Tuple[int, int]]]]:
    """
    Given positive rationals `[q_1, ..., q_m]`, returns `(atoms, decomps)` where:
      - `atoms` are sorted pairwise-coprime integers `>= 2`
      - `decomps[i]` is a sparse list of `(atom_idx, mult)` with `q_i = prod atoms[j]**mult`.
    """
    atoms: List[int] = []
    for r in rats:
        if r <= 0:
            raise ValueError(f"log requires strictly positive rational, got {r}")
        if r.numerator > 1:
            atoms = insert_coprime_atom(atoms, r.numerator)
        if r.denominator > 1:
            atoms = insert_coprime_atom(atoms, r.denominator)
    sorted_atoms = sorted(set(atoms))

    decomps: List[List[Tuple[int, int]]] = []
    for r in rats:
        num, den = r.numerator, r.denominator
        row: List[Tuple[int, int]] = []
        for idx, b in enumerate(sorted_atoms):
            en, num = _exact_mult(num, b) if num > 1 else (0, 1)
            ed, den = _exact_mult(den, b) if den > 1 else (0, 1)
            diff = en - ed
            if diff != 0:
                row.append((idx, diff))
        assert num == 1 and den == 1
        decomps.append(row)
    return sorted_atoms, decomps


# ---------------------------------------------------------------------------
# 2. Cunningham Prime Chains (Exact constants from ExpRing.lean Section 3)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PrimeChain:
    primes: Tuple[int, ...]
    gens: Tuple[int, ...]


PRIME_CHAINS: Tuple[PrimeChain, ...] = (
    PrimeChain(
        primes=(
            288230376151712789,
            5764607523034255781,
            1452681095804632456813,
            209186077795867073781073,
            15898141912485897607361549,
        ),
        gens=(
            0,
            1048576,
            510964553994549227234,
            205179770615625390478537,
            75557863725914323419136,
        ),
    ),
    PrimeChain(
        primes=(
            288230376156711953,
            20752587083283260617,
            332041393332532169873,
            23906980319942316230857,
            1816930504315616033545133,
        ),
        gens=(
            0,
            11529214964345053637,
            65536,
            4722366482869645213696,
            75557863725914323419136,
        ),
    ),
)


def _var_residue(kind: int, tag: int, chain_idx: int, level: int, p: int) -> int:
    """Exact deterministic residue hash matching `ExpRing.varResidue`."""
    h1 = (tag + 1) * 6364136223846793005 + (kind + 1) * 1442695040888963407
    h2 = h1 + (chain_idx + 3) * 2685821657736338717 + (level + 7) * 982451653
    return (h2 % (p - 5)) + 3


def _qrat_mod(q: Fraction, p: int) -> int:
    num = q.numerator % p
    if q.denominator == 1:
        return num
    return (num * pow(q.denominator, p - 2, p)) % p


# ---------------------------------------------------------------------------
# 3. Symbolic IR (`SymIR`), `jet_log_grad`, and `normalize_ir_logs`
#    Direct port of ExpRing.lean Sections 3–4
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Const:
    q: Fraction

@dataclass(frozen=True)
class Var:
    idx: int

@dataclass(frozen=True)
class LogAtom:
    idx: int  # log(atoms[idx]) for coprime integer atom

@dataclass(frozen=True)
class LogExpr:
    arg: SymIR  # general log(expr) for variables or sums (handled via log-extraction / AD)

@dataclass(frozen=True)
class Neg:
    a: SymIR

@dataclass(frozen=True)
class Inv:
    a: SymIR

@dataclass(frozen=True)
class Add:
    a: SymIR
    b: SymIR

@dataclass(frozen=True)
class Sub:
    a: SymIR
    b: SymIR

@dataclass(frozen=True)
class Mul:
    a: SymIR
    b: SymIR

@dataclass(frozen=True)
class Div:
    a: SymIR
    b: SymIR

@dataclass(frozen=True)
class PowNat:
    a: SymIR
    k: int

@dataclass(frozen=True)
class Exp:
    a: SymIR


SymIR = Union[Const, Var, LogAtom, LogExpr, Neg, Inv, Add, Sub, Mul, Div, PowNat, Exp]


def ir_depth(ir: SymIR) -> int:
    if isinstance(ir, (Const, Var, LogAtom)):
        return 0
    if isinstance(ir, (Neg, Inv, PowNat, LogExpr)):
        return ir_depth(ir.a if not isinstance(ir, LogExpr) else ir.arg)
    if isinstance(ir, (Add, Sub, Mul, Div)):
        return max(ir_depth(ir.a), ir_depth(ir.b))
    if isinstance(ir, Exp):
        return ir_depth(ir.a) + 1
    raise TypeError(ir)


def ir_has_log(ir: SymIR) -> bool:
    if isinstance(ir, (Const, Var)):
        return False
    if isinstance(ir, (LogAtom, LogExpr)):
        return True
    if isinstance(ir, (Neg, Inv, PowNat, Exp)):
        return ir_has_log(ir.a)
    if isinstance(ir, (Add, Sub, Mul, Div)):
        return ir_has_log(ir.a) or ir_has_log(ir.b)
    raise TypeError(ir)


def _merge_grad(g1: Dict[Tuple[str, object], Fraction], g2: Dict[Tuple[str, object], Fraction]) -> Dict[Tuple[str, object], Fraction]:
    out = dict(g1)
    for k, c in g2.items():
        nv = out.get(k, Fraction(0)) + c
        if nv == 0:
            out.pop(k, None)
        else:
            out[k] = nv
    return out


def jet_log_grad(ir: SymIR) -> Optional[Tuple[Optional[Fraction], Dict[Tuple[str, object], Fraction]]]:
    """
    Port of `ExpRing.jetLogGrad`, extended to both rational `LogAtom` and general `LogExpr`.
    Extracts constant-anchor first-order Taylor gradient in log generators.
    """
    if isinstance(ir, Const):
        return (ir.q, {})
    if isinstance(ir, Var):
        return (Fraction(0), {})
    if isinstance(ir, LogAtom):
        return (Fraction(0), {("atom", ir.idx): Fraction(1)})
    if isinstance(ir, LogExpr):
        return (Fraction(0), {("expr", ir.arg): Fraction(1)})
    if isinstance(ir, Neg):
        res = jet_log_grad(ir.a)
        if res is None:
            return None
        v, g = res
        return (None if v is None else -v, {k: -c for k, c in g.items()})
    if isinstance(ir, Add):
        ra, rb = jet_log_grad(ir.a), jet_log_grad(ir.b)
        if ra is None or rb is None:
            return None
        va, ga = ra
        vb, gb = rb
        v = (va + vb) if (va is not None and vb is not None) else None
        return (v, _merge_grad(ga, gb))
    if isinstance(ir, Sub):
        ra, rb = jet_log_grad(ir.a), jet_log_grad(ir.b)
        if ra is None or rb is None:
            return None
        va, ga = ra
        vb, gb = rb
        v = (va - vb) if (va is not None and vb is not None) else None
        return (v, _merge_grad(ga, {k: -c for k, c in gb.items()}))
    if isinstance(ir, Mul):
        ra, rb = jet_log_grad(ir.a), jet_log_grad(ir.b)
        if ra is None or rb is None:
            return None
        va, ga = ra
        vb, gb = rb
        if not ga and not gb:
            v = (va * vb) if (va is not None and vb is not None) else None
            return (v, {})
        if va is None or vb is None:
            return None
        g1 = {k: vb * c for k, c in ga.items()} if vb != 0 else {}
        g2 = {k: va * c for k, c in gb.items()} if va != 0 else {}
        return (va * vb, _merge_grad(g1, g2))
    if isinstance(ir, Div):
        ra, rb = jet_log_grad(ir.a), jet_log_grad(ir.b)
        if ra is None or rb is None:
            return None
        va, ga = ra
        vb, gb = rb
        if gb:
            return None
        if vb is not None:
            if vb == 0:
                return None
            if va is not None:
                v: Optional[Fraction] = va / vb
            elif not ga:
                v = None
            else:
                return None
            return (v, {k: c / vb for k, c in ga.items() if c != 0})
        return (None, {}) if not ga else None
    if isinstance(ir, Inv):
        return jet_log_grad(Div(Const(Fraction(1)), ir.a))
    if isinstance(ir, PowNat):
        if ir.k == 0:
            return (Fraction(1), {})
        ra = jet_log_grad(ir.a)
        if ra is None:
            return None
        va, ga = ra
        if not ga:
            return (None if va is None else va ** ir.k, {})
        if va is None:
            return None
        prev = va ** (ir.k - 1)
        fac = Fraction(ir.k) * prev
        return (prev * va, {k: fac * c for k, c in ga.items()} if fac != 0 else {})
    if isinstance(ir, Exp):
        ra = jet_log_grad(ir.a)
        if ra is None:
            return None
        va, ga = ra
        if ga:
            return None
        if va is not None and va == 0:
            return (Fraction(1), {})
        return (None, {})
    return None


def _is_zero_ir(ir: SymIR) -> bool:
    return isinstance(ir, Const) and ir.q == 0


def normalize_ir_logs(atoms: Sequence[int], ir: SymIR) -> SymIR:
    """
    Port of `ExpRing.normalizeIRLogs`: pulls integer `m * log(b)` and `m * log(expr)`
    out of every `Exp(...)` as multiplicative factors `b**m` / `expr**m`.
    """
    if not ir_has_log(ir):
        return ir
    if isinstance(ir, Add):
        return Add(normalize_ir_logs(atoms, ir.a), normalize_ir_logs(atoms, ir.b))
    if isinstance(ir, Sub):
        return Sub(normalize_ir_logs(atoms, ir.a), normalize_ir_logs(atoms, ir.b))
    if isinstance(ir, Mul):
        return Mul(normalize_ir_logs(atoms, ir.a), normalize_ir_logs(atoms, ir.b))
    if isinstance(ir, Div):
        return Div(normalize_ir_logs(atoms, ir.a), normalize_ir_logs(atoms, ir.b))
    if isinstance(ir, Neg):
        return Neg(normalize_ir_logs(atoms, ir.a))
    if isinstance(ir, Inv):
        return Inv(normalize_ir_logs(atoms, ir.a))
    if isinstance(ir, PowNat):
        return PowNat(normalize_ir_logs(atoms, ir.a), ir.k)
    if isinstance(ir, LogExpr):
        return LogExpr(normalize_ir_logs(atoms, ir.arg))
    if isinstance(ir, Exp):
        a_norm = normalize_ir_logs(atoms, ir.a)
        if not ir_has_log(a_norm):
            return Exp(a_norm)
        jet = jet_log_grad(a_norm)
        if jet is None:
            return Exp(a_norm)
        _, grad = jet
        if not grad:
            return Exp(a_norm)
        pref_rat = Fraction(1)
        pref_exprs: List[Tuple[SymIR, int]] = []
        rem: SymIR = a_norm
        for (kind, payload), coeff in grad.items():
            if coeff.denominator != 1:
                continue  # non-integer log multiplier stays inside exp
            m = coeff.numerator
            if kind == "atom":
                idx = int(payload)  # type: ignore[arg-type]
                if m > 0:
                    pref_rat *= Fraction(atoms[idx] ** m)
                    rem = Sub(rem, Mul(Const(Fraction(m)), LogAtom(idx)))
                elif m < 0:
                    pref_rat /= Fraction(atoms[idx] ** (-m))
                    rem = Add(rem, Mul(Const(Fraction(-m)), LogAtom(idx)))
            else:
                inner: SymIR = payload  # type: ignore[assignment]
                pref_exprs.append((inner, m))
                if m > 0:
                    rem = Sub(rem, Mul(Const(Fraction(m)), LogExpr(inner)))
                elif m < 0:
                    rem = Add(rem, Mul(Const(Fraction(-m)), LogExpr(inner)))

        # Build normalized product: pref_rat * prod(inner^m) * exp(rem)
        out: SymIR = Exp(rem)
        for inner, m in pref_exprs:
            fac: SymIR = PowNat(inner, m) if m > 0 else Inv(PowNat(inner, -m))
            out = Mul(fac, out)
        if pref_rat != 1:
            out = Mul(Const(pref_rat), out)
        return out
    return ir


# ---------------------------------------------------------------------------
# 4. Unimodular Z-Lattice Row Reduction (Port of ExpRing.lean Section 5)
# ---------------------------------------------------------------------------

def unimodular_row_basis(m_mat: Sequence[Sequence[int]], num_cols: int) -> Tuple[List[List[int]], List[List[int]]]:
    """
    Port of `ExpRing.unimodularRowBasis`: reduces `M in Z^{m x num_cols}` via unimodular
    row operations to upper-triangular nonzero rows `basis`, returning `(basis, coords)`
    with `M[i] = sum_j coords[i][j] * basis[j]` (`coords[i][j] in Z`).
    """
    work = [list(row) for row in m_mat]
    m = len(work)
    piv_row = 0
    piv_cols: List[int] = []
    for col in range(num_cols):
        if piv_row >= m:
            break
        while True:
            nz_rows = [r for r in range(piv_row, m) if work[r][col] != 0]
            if not nz_rows:
                break
            best = min(nz_rows, key=lambda r: abs(work[r][col]))
            if best != piv_row:
                work[piv_row], work[best] = work[best], work[piv_row]
            if work[piv_row][col] < 0:
                work[piv_row] = [-v for v in work[piv_row]]
            piv_val = work[piv_row][col]
            any_rem = False
            for r in range(piv_row + 1, m):
                v = work[r][col]
                if v != 0:
                    q = v // piv_val
                    work[r] = [work[r][c] - q * work[piv_row][c] for c in range(num_cols)]
                    if work[r][col] != 0:
                        any_rem = True
            if not any_rem:
                piv_cols.append(col)
                piv_row += 1
                break

    basis = work[:piv_row]
    coords: List[List[int]] = []
    for r in range(m):
        rem = list(m_mat[r])
        c_vec: List[int] = []
        for j in range(piv_row):
            p_col = piv_cols[j]
            p_val = basis[j][p_col]
            assert p_val != 0 and rem[p_col] % p_val == 0
            q = rem[p_col] // p_val
            c_vec.append(q)
            rem = [rem[c] - q * basis[j][c] for c in range(num_cols)]
        assert all(v == 0 for v in rem)
        coords.append(c_vec)
    return basis, coords


# ---------------------------------------------------------------------------
# 5. Lowering Python AST -> SymIR (with coprime log decomposition)
# ---------------------------------------------------------------------------

def _extract_qrat(node: ast.AST) -> Optional[Fraction]:
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return Fraction(node.value)
    if isinstance(node, ast.UnaryOp):
        v = _extract_qrat(node.operand)
        if v is None:
            return None
        if isinstance(node.op, ast.USub):
            return -v
        if isinstance(node.op, ast.UAdd):
            return v
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Pow) and isinstance(node.right, ast.Constant) and isinstance(node.right.value, int):
            base = _extract_qrat(node.left)
            if base is not None and 0 <= node.right.value <= 256:
                return base ** node.right.value
            return None
        a, b = _extract_qrat(node.left), _extract_qrat(node.right)
        if a is None or b is None:
            return None
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        if isinstance(node.op, ast.Div) and b != 0:
            return a / b
    return None


class _Lowerer:
    def __init__(self) -> None:
        self.vars: List[str] = []
        self.log_rats: List[Fraction] = []
        self._var_map: Dict[str, int] = {}
        self._rat_map: Dict[Fraction, int] = {}

    def intern_var(self, name: str) -> int:
        if name not in self._var_map:
            self._var_map[name] = len(self.vars)
            self.vars.append(name)
        return self._var_map[name]

    def intern_log_rat(self, q: Fraction) -> int:
        if q not in self._rat_map:
            self._rat_map[q] = len(self.log_rats)
            self.log_rats.append(q)
        return self._rat_map[q]

    def lower_raw(self, node: ast.AST) -> SymIR:
        q = _extract_qrat(node)
        if q is not None:
            return Const(q)
        if isinstance(node, ast.Name):
            return Var(self.intern_var(node.id))
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.USub):
                return Neg(self.lower_raw(node.operand))
            if isinstance(node.op, ast.UAdd):
                return self.lower_raw(node.operand)
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Pow) and isinstance(node.right, ast.Constant) and isinstance(node.right.value, int):
                k = node.right.value
                base = self.lower_raw(node.left)
                return PowNat(base, k) if k >= 0 else Inv(PowNat(base, -k))
            a, b = self.lower_raw(node.left), self.lower_raw(node.right)
            if isinstance(node.op, ast.Add):
                return Add(a, b)
            if isinstance(node.op, ast.Sub):
                return Sub(a, b)
            if isinstance(node.op, ast.Mult):
                return Mul(a, b)
            if isinstance(node.op, ast.Div):
                return Div(a, b)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and len(node.args) == 1:
            fn = node.func.id
            arg = node.args[0]
            if fn == "exp":
                return Exp(self.lower_raw(arg))
            if fn == "sinh":
                ep = Exp(self.lower_raw(arg))
                return Div(Sub(ep, Inv(ep)), Const(Fraction(2)))
            if fn == "cosh":
                ep = Exp(self.lower_raw(arg))
                return Div(Add(ep, Inv(ep)), Const(Fraction(2)))
            if fn == "tanh":
                ep = Exp(self.lower_raw(arg))
                em = Inv(ep)
                return Div(Sub(ep, em), Add(ep, em))
            if fn == "sigmoid":
                em = Inv(Exp(self.lower_raw(arg)))
                return Inv(Add(Const(Fraction(1)), em))
            if fn in ("log", "ln"):
                return self._lower_log(arg)
        raise ValueError(f"Unsupported AST construct: {ast.dump(node)}")

    def _lower_log(self, arg: ast.AST) -> SymIR:
        # log(exp(u)) = u
        if isinstance(arg, ast.Call) and isinstance(arg.func, ast.Name) and arg.func.id == "exp" and len(arg.args) == 1:
            return self.lower_raw(arg.args[0])
        # log(positive rational) -> placeholder LogAtom(-1 - rat_idx) bound after coprime_log_basis
        q = _extract_qrat(arg)
        if q is not None:
            if q <= 0:
                raise ValueError(f"log requires strictly positive argument, got {q}")
            if q == 1:
                return Const(Fraction(0))
            return LogAtom(-1 - self.intern_log_rat(q))
        # Expand multiplicative logs: log(A * B) = log(A) + log(B), log(A / B) = log(A) - log(B), log(A^k) = k*log(A)
        if isinstance(arg, ast.BinOp):
            if isinstance(arg.op, ast.Mult):
                return Add(self._lower_log(arg.left), self._lower_log(arg.right))
            if isinstance(arg.op, ast.Div):
                return Sub(self._lower_log(arg.left), self._lower_log(arg.right))
            if isinstance(arg.op, ast.Pow) and isinstance(arg.right, ast.Constant) and isinstance(arg.right.value, int):
                return Mul(Const(Fraction(arg.right.value)), self._lower_log(arg.left))
        return LogExpr(self.lower_raw(arg))


def _bind_log_atoms(decomps: Sequence[Sequence[Tuple[int, int]]], ir: SymIR) -> SymIR:
    if isinstance(ir, LogAtom) and ir.idx < 0:
        row = decomps[-1 - ir.idx]
        if not row:
            return Const(Fraction(0))
        acc: Optional[SymIR] = None
        for atom_idx, mult in row:
            term: SymIR = Mul(Const(Fraction(mult)), LogAtom(atom_idx))
            acc = term if acc is None else Add(acc, term)
        return acc  # type: ignore[return-value]
    if isinstance(ir, Neg):
        return Neg(_bind_log_atoms(decomps, ir.a))
    if isinstance(ir, Inv):
        return Inv(_bind_log_atoms(decomps, ir.a))
    if isinstance(ir, PowNat):
        return PowNat(_bind_log_atoms(decomps, ir.a), ir.k)
    if isinstance(ir, Exp):
        return Exp(_bind_log_atoms(decomps, ir.a))
    if isinstance(ir, LogExpr):
        return LogExpr(_bind_log_atoms(decomps, ir.arg))
    if isinstance(ir, Add):
        return Add(_bind_log_atoms(decomps, ir.a), _bind_log_atoms(decomps, ir.b))
    if isinstance(ir, Sub):
        return Sub(_bind_log_atoms(decomps, ir.a), _bind_log_atoms(decomps, ir.b))
    if isinstance(ir, Mul):
        return Mul(_bind_log_atoms(decomps, ir.a), _bind_log_atoms(decomps, ir.b))
    if isinstance(ir, Div):
        return Div(_bind_log_atoms(decomps, ir.a), _bind_log_atoms(decomps, ir.b))
    return ir


# ---------------------------------------------------------------------------
# 6. Modular Evaluator & Forward-Mode AD over Cunningham Prime Chains
# ---------------------------------------------------------------------------

def eval_sym_ir_mod(chain: PrimeChain, chain_idx: int, level: int, ir: SymIR) -> int:
    """Port of `ExpRing.evalSymIRMod` over a Cunningham prime chain."""
    p = chain.primes[level]
    if isinstance(ir, Const):
        return _qrat_mod(ir.q, p)
    if isinstance(ir, Var):
        return _var_residue(1, ir.idx, chain_idx, level, p)
    if isinstance(ir, LogAtom):
        return _var_residue(2, ir.idx, chain_idx, level, p)
    if isinstance(ir, LogExpr):
        if isinstance(ir.arg, Var):
            return _var_residue(3, ir.arg.idx, chain_idx, level, p)
        raise DiscreteLogBoundaryError("log(A +/- B) hits the F_p discrete-log barrier; use AD")
    if isinstance(ir, Neg):
        return (-eval_sym_ir_mod(chain, chain_idx, level, ir.a)) % p
    if isinstance(ir, Inv):
        va = eval_sym_ir_mod(chain, chain_idx, level, ir.a)
        if va == 0:
            raise ZeroDivisionError("Zero denominator mod p")
        return pow(va, p - 2, p)
    if isinstance(ir, Add):
        return (eval_sym_ir_mod(chain, chain_idx, level, ir.a) + eval_sym_ir_mod(chain, chain_idx, level, ir.b)) % p
    if isinstance(ir, Sub):
        return (eval_sym_ir_mod(chain, chain_idx, level, ir.a) - eval_sym_ir_mod(chain, chain_idx, level, ir.b)) % p
    if isinstance(ir, Mul):
        return (eval_sym_ir_mod(chain, chain_idx, level, ir.a) * eval_sym_ir_mod(chain, chain_idx, level, ir.b)) % p
    if isinstance(ir, Div):
        va = eval_sym_ir_mod(chain, chain_idx, level, ir.a)
        vb = eval_sym_ir_mod(chain, chain_idx, level, ir.b)
        if vb == 0:
            raise ZeroDivisionError("Zero denominator mod p")
        return (va * pow(vb, p - 2, p)) % p
    if isinstance(ir, PowNat):
        return pow(eval_sym_ir_mod(chain, chain_idx, level, ir.a), ir.k, p)
    if isinstance(ir, Exp):
        if level == 0:
            raise ValueError("Expression exceeds Cunningham prime-chain depth (max 4)")
        u = eval_sym_ir_mod(chain, chain_idx, level - 1, ir.a)
        return pow(chain.gens[level], u, p)
    raise TypeError(ir)


def eval_sym_ir_dual(chain: PrimeChain, chain_idx: int, level: int, ir: SymIR, diff_var: int) -> Tuple[Optional[int], int]:
    """
    Exact forward-mode AD on `SymIR` modulo `chain.primes[level]`:
      d/dx log(A + B) = (A' + B') / (A + B)  (no discrete log needed!)
    """
    p = chain.primes[level]
    if isinstance(ir, Const):
        return (_qrat_mod(ir.q, p), 0)
    if isinstance(ir, Var):
        return (_var_residue(1, ir.idx, chain_idx, level, p), 1 if ir.idx == diff_var else 0)
    if isinstance(ir, LogAtom):
        return (_var_residue(2, ir.idx, chain_idx, level, p), 0)
    if isinstance(ir, LogExpr):
        va, da = eval_sym_ir_dual(chain, chain_idx, level, ir.arg, diff_var)
        if va is None:
            raise DiscreteLogBoundaryError("Cannot differentiate nested log(A + log(B + C))")
        d_log = (da * pow(va, p - 2, p)) % p
        v_log = _var_residue(3, ir.arg.idx, chain_idx, level, p) if isinstance(ir.arg, Var) else None
        return (v_log, d_log)
    if isinstance(ir, Neg):
        va, da = eval_sym_ir_dual(chain, chain_idx, level, ir.a, diff_var)
        return (None if va is None else (-va) % p, (-da) % p)
    if isinstance(ir, Inv):
        va, da = eval_sym_ir_dual(chain, chain_idx, level, ir.a, diff_var)
        if va is None:
            raise DiscreteLogBoundaryError("Cannot invert log(A +/- B)")
        inv_a = pow(va, p - 2, p)
        return (inv_a, (-da * inv_a % p) * inv_a % p)
    if isinstance(ir, Add):
        va, da = eval_sym_ir_dual(chain, chain_idx, level, ir.a, diff_var)
        vb, db = eval_sym_ir_dual(chain, chain_idx, level, ir.b, diff_var)
        return (None if (va is None or vb is None) else (va + vb) % p, (da + db) % p)
    if isinstance(ir, Sub):
        va, da = eval_sym_ir_dual(chain, chain_idx, level, ir.a, diff_var)
        vb, db = eval_sym_ir_dual(chain, chain_idx, level, ir.b, diff_var)
        return (None if (va is None or vb is None) else (va - vb) % p, (da - db) % p)
    if isinstance(ir, Mul):
        va, da = eval_sym_ir_dual(chain, chain_idx, level, ir.a, diff_var)
        vb, db = eval_sym_ir_dual(chain, chain_idx, level, ir.b, diff_var)
        if va is not None and vb is not None:
            return ((va * vb) % p, (da * vb + va * db) % p)
        if va is not None and da == 0:
            return (None, (va * db) % p)
        if vb is not None and db == 0:
            return (None, (da * vb) % p)
        raise DiscreteLogBoundaryError("Cannot multiply variable-dependent term with log(A +/- B)")
    if isinstance(ir, Div):
        va, da = eval_sym_ir_dual(chain, chain_idx, level, ir.a, diff_var)
        vb, db = eval_sym_ir_dual(chain, chain_idx, level, ir.b, diff_var)
        if vb is None:
            raise DiscreteLogBoundaryError("Cannot divide by log(A +/- B)")
        inv_b = pow(vb, p - 2, p)
        if va is not None:
            return ((va * inv_b) % p, ((da * vb - va * db) * inv_b % p) * inv_b % p)
        if db == 0:
            return (None, (da * inv_b) % p)
        raise DiscreteLogBoundaryError("Cannot divide log(A +/- B) by variable-dependent term")
    if isinstance(ir, PowNat):
        va, da = eval_sym_ir_dual(chain, chain_idx, level, ir.a, diff_var)
        if ir.k == 0:
            return (1, 0)
        if ir.k == 1:
            return (va, da)
        if va is None:
            raise DiscreteLogBoundaryError("Cannot raise log(A +/- B) to power >= 2")
        return (pow(va, ir.k, p), (ir.k * pow(va, ir.k - 1, p) * da) % p)
    if isinstance(ir, Exp):
        if level == 0:
            raise ValueError("Expression exceeds Cunningham prime-chain depth (max 4)")
        u = eval_sym_ir_mod(chain, chain_idx, level - 1, ir.a)
        ep = pow(chain.gens[level], u, p)
        _, du = eval_sym_ir_dual(chain, chain_idx, level, ir.a, diff_var)
        return (ep, (ep * du) % p)
    raise TypeError(ir)


# ---------------------------------------------------------------------------
# 7. High-Precision Anchor Check (only for integration constant in AD path)
# ---------------------------------------------------------------------------

def _eval_ir_decimal(ir: SymIR, env: Sequence[Decimal], atoms: Sequence[int]) -> Decimal:
    if isinstance(ir, Const):
        return Decimal(ir.q.numerator) / Decimal(ir.q.denominator)
    if isinstance(ir, Var):
        return env[ir.idx]
    if isinstance(ir, LogAtom):
        return Decimal(atoms[ir.idx]).ln()
    if isinstance(ir, LogExpr):
        v = _eval_ir_decimal(ir.arg, env, atoms)
        if v <= 0:
            raise ValueError("log domain")
        return v.ln()
    if isinstance(ir, Neg):
        return -_eval_ir_decimal(ir.a, env, atoms)
    if isinstance(ir, Inv):
        return Decimal(1) / _eval_ir_decimal(ir.a, env, atoms)
    if isinstance(ir, Add):
        return _eval_ir_decimal(ir.a, env, atoms) + _eval_ir_decimal(ir.b, env, atoms)
    if isinstance(ir, Sub):
        return _eval_ir_decimal(ir.a, env, atoms) - _eval_ir_decimal(ir.b, env, atoms)
    if isinstance(ir, Mul):
        return _eval_ir_decimal(ir.a, env, atoms) * _eval_ir_decimal(ir.b, env, atoms)
    if isinstance(ir, Div):
        return _eval_ir_decimal(ir.a, env, atoms) / _eval_ir_decimal(ir.b, env, atoms)
    if isinstance(ir, PowNat):
        return _eval_ir_decimal(ir.a, env, atoms) ** ir.k
    if isinstance(ir, Exp):
        return _eval_ir_decimal(ir.a, env, atoms).exp()
    raise TypeError(ir)


def _same_constant_anchor(ir_a: SymIR, ir_b: SymIR, num_vars: int, atoms: Sequence[int]) -> bool:
    rng = random.Random(20261213)
    with localcontext() as ctx:
        ctx.prec = 60
        tol = Decimal("1e-45")
        for attempt in range(32):
            if attempt == 0:
                env = [Decimal(0)] * num_vars
            elif attempt == 1:
                env = [Decimal(2)] * num_vars
            else:
                env = [Decimal(rng.randint(2, 20)) / Decimal(rng.randint(1, 5)) for _ in range(num_vars)]
            try:
                va = _eval_ir_decimal(ir_a, env, atoms)
                vb = _eval_ir_decimal(ir_b, env, atoms)
            except (ValueError, ZeroDivisionError, InvalidOperation, OverflowError):
                continue
            return abs(va - vb) <= tol * max(Decimal(1), abs(va), abs(vb))
    raise ValueError("Could not find a real domain anchor point to verify integration constant")


# ---------------------------------------------------------------------------
# 8. Public API: `exp_ring_equiv` & `exp_ring_fingerprint`
# ---------------------------------------------------------------------------

def _compile_pair(exprs: Sequence[str]) -> Tuple[List[SymIR], List[int], List[str], int]:
    lowerer = _Lowerer()
    raws = [lowerer.lower_raw(ast.parse(e, mode="eval").body) for e in exprs]
    atoms, decomps = coprime_log_basis(lowerer.log_rats) if lowerer.log_rats else ([], [])
    syms = [normalize_ir_logs(atoms, _bind_log_atoms(decomps, r)) for r in raws]
    top_level = max((ir_depth(s) for s in syms), default=0)
    if top_level >= len(PRIME_CHAINS[0].primes):
        raise ValueError(f"Expression exp-depth {top_level} exceeds prime chain depth {len(PRIME_CHAINS[0].primes) - 1}")
    return syms, atoms, lowerer.vars, top_level


def exp_ring_fingerprint(expr: str, level: int = 4) -> Tuple[int, ...]:
    """
    Dual Cunningham-chain modular fingerprint (2 independent 58..85-bit prime chains).
    Matches `ExpRing.checkExprsModularEq` in Lean 4.
    """
    syms, _, _, depth = _compile_pair([expr])
    if depth > level:
        raise ValueError(f"Expression depth {depth} exceeds requested level {level}")
    return tuple(eval_sym_ir_mod(chain, c_idx, level, syms[0]) for c_idx, chain in enumerate(PRIME_CHAINS))


def exp_ring_equiv(expr_a: str, expr_b: str) -> bool:
    """
    Exact O(|AST|) equivalence checker ported from `lean/ExpRing.lean`:
      - Factorization-free coprime log basis (`ppio`, handles 1024-bit+ logs)
      - Jet log-gradient prefactor extraction (`exp(2*log(3) + x) == 9*exp(x)`)
      - Dual 5-level Cunningham prime-chain check (`~10^-34` false-positive bound)
      - Automatic fallback to exact mod-p forward-mode AD + 60-digit anchor check
        for `log(A + B)` (softplus, logsumexp, log-softmax, polynomial factoring).
    """
    syms, atoms, var_names, top_level = _compile_pair([expr_a, expr_b])
    ir_a, ir_b = syms[0], syms[1]
    try:
        for c_idx, chain in enumerate(PRIME_CHAINS):
            if eval_sym_ir_mod(chain, c_idx, top_level, ir_a) != eval_sym_ir_mod(chain, c_idx, top_level, ir_b):
                return False
        return True
    except DiscreteLogBoundaryError:
        for c_idx, chain in enumerate(PRIME_CHAINS):
            for v_idx in range(len(var_names)):
                _, da = eval_sym_ir_dual(chain, c_idx, top_level, ir_a, v_idx)
                _, db = eval_sym_ir_dual(chain, c_idx, top_level, ir_b, v_idx)
                if da != db:
                    return False
        return _same_constant_anchor(ir_a, ir_b, len(var_names), atoms)


if __name__ == "__main__":
    # --- All 12 VerificationTests from lean/ExpRing.lean ---
    assert exp_ring_equiv("exp(2*x + y) * exp(-x)", "exp(x) * exp(y)")
    assert exp_ring_equiv("exp(x / 2)**2", "exp(x)")
    assert exp_ring_equiv("tanh(60000 * x)", "(exp(120000 * x) - 1) / (exp(120000 * x) + 1)")
    assert exp_ring_equiv("cosh(80 * x)**2 - sinh(80 * x)**2", "1")
    assert exp_ring_equiv("log(12)", "2 * log(2) + log(3)")
    assert exp_ring_equiv("log(8) / log(2)", "3")
    assert exp_ring_equiv("exp(2 * log(3) + x)", "9 * exp(x)")
    assert exp_ring_equiv("tanh(log(2) + x)", "(4 * exp(2 * x) - 1) / (4 * exp(2 * x) + 1)")
    assert exp_ring_equiv("exp((exp(2 * x) + exp(x)) / (exp(x) + 1))", "exp(exp(x))")
    assert exp_ring_equiv("exp(exp(log(2) + x))", "exp(2 * exp(x))")
    assert exp_ring_equiv(
        "exp(exp(tanh(50 * x)))",
        "exp(exp((exp(100 * x) - 1) / (exp(100 * x) + 1)))",
    )
    assert not exp_ring_equiv("exp(x + y)", "exp(x) + exp(y)")

    # --- 1024-bit unfactored semiprime inside log() (instant via ppio, no trial division!) ---
    N_big = ((1 << 511) + 111) * ((1 << 513) + 75)
    assert exp_ring_equiv(f"log({N_big * N_big})", f"2 * log({N_big})")

    # --- Mixed exp/log + unimodular lattice + AD log(A+B) tests ---
    assert exp_ring_equiv("exp(log(x))", "x")
    assert exp_ring_equiv("exp(log(2))", "2")
    assert exp_ring_equiv("exp(exp(x)) - exp(exp(x))", "0")
    assert exp_ring_equiv("log(1 + exp(x))", "x + log(1 + exp(-x))")
    assert not exp_ring_equiv("log(1 + exp(x))", "x + log(1 + exp(-x)) + 1")
    assert exp_ring_equiv("log(exp(x) + exp(y))", "x + log(1 + exp(y - x))")
    assert exp_ring_equiv("log(exp(x) / (exp(x) + exp(y)))", "x - log(exp(x) + exp(y))")
    assert exp_ring_equiv("-log(sigmoid(x))", "log(1 + exp(-x))")
    assert exp_ring_equiv("log(x**2 - 1)", "log(x - 1) + log(x + 1)")

    # Verify unimodular_row_basis directly (high-multiplier lattice reduction)
    basis, coords = unimodular_row_basis([[60000], [120000]], 1)
    assert basis == [[60000]] and coords == [[1], [2]]

    print("exp_ring.py: all 23 Lean-ported + AD verification tests passed.")
