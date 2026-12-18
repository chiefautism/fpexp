#!/usr/bin/env python3
"""
Python port of `lean/ExpRing.lean` with forward-mode AD over Cunningham prime chains.

Supports O(|AST|) fingerprinting, deduplication, and equivalence checking for symbolic
expressions with +, -, *, /, integer and half-integer **, float/rational literals,
exp, log, sinh, cosh, tanh, sigmoid, silu, softplus, sin, cos, tan, sqrt, and rsqrt.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, localcontext
from fractions import Fraction
import hashlib
import math
import random
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

try:
    from .zero_test import coprime_log_basis
except ImportError:
    from zero_test import coprime_log_basis


class DiscreteLogBoundaryError(ValueError):
    """Raised when non-linear log(A + B) cannot be resolved without polynomial factoring."""


class DomainSampleError(ValueError):
    """Raised when a random sample point hits a zero denominator or quadratic non-residue."""


# Precomputed 8-level Cunningham prime chains p_0 | (p_1 - 1) | ... | (p_7 - 1)
# Levels 0..4 match `ExpRing.primeChains` in `lean/ExpRing.lean` identically;
# levels 5..7 extend exponential nesting up to depth 7 (for deep EML trees).
# Every prime in both chains satisfies p ≡ 1 (mod 4), so I_k = sqrt(-1) exists natively in F_{p_k}.
PRIME_CHAINS: Tuple[Tuple[Tuple[int, ...], Tuple[int, ...]], ...] = (
    (
        (
            288230376151712789,
            5764607523034255781,
            1452681095804632456813,
            209186077795867073781073,
            15898141912485897607361549,
            4324294600196164149202341329,
            103783070404707939580856191897,
            41513228161883175832342476758801,
        ),
        (
            0,
            1048576,
            510964553994549227234,
            205179770615625390478537,
            75557863725914323419136,
            3977461639633159133667436179,
            16777216,
            5170460382226354948125951979658,
        ),
    ),
    (
        (
            288230376156711953,
            20752587083283260617,
            332041393332532169873,
            23906980319942316230857,
            1816930504315616033545133,
            65409498155362177207624789,
            11773709667965191897372462021,
            4144345803123747547875106631393,
        ),
        (
            0,
            11529214964345053637,
            65536,
            4722366482869645213696,
            75557863725914323419136,
            68719476736,
            9316252643818844084966904252,
            693901635158753727085349288647,
        ),
    ),
)

# Precomputed I_k = sqrt(-1) mod p_k and order-p_{k-1} trig generators g_k^{I_{k-1}} mod p_k.
CHAIN_IMAGS: Tuple[Tuple[int, ...], ...] = (
    (
        122044226142604292,
        1851496362164626728,
        86971625189646973421,
        19586422741183255259162,
        4266408551098502400706352,
        1621795730852671682910860482,
        14158271833632199837400438883,
        15094425949330136714905389418743,
    ),
    (
        134366593658927594,
        1339977224115053699,
        125736949036408285282,
        2664893159205170533730,
        609779592944445326300102,
        9022976204689245406081824,
        1879895863845017157721324479,
        1663309673142806503956420213759,
    ),
)

TRIG_GENS: Tuple[Tuple[int, ...], ...] = tuple(
    (0,) + tuple(pow(gens[k], imags[k - 1], primes[k]) for k in range(1, len(primes)))
    for (primes, gens), imags in zip(PRIME_CHAINS, CHAIN_IMAGS)
)


def _tonelli_shanks(n: int, p: int) -> Optional[int]:
    """Return canonical square root min(r, p - r) of n mod p, or None if non-residue."""
    n %= p
    if n == 0:
        return 0
    if pow(n, (p - 1) // 2, p) != 1:
        return None
    if p % 4 == 3:
        r = pow(n, (p + 1) // 4, p)
        return min(r, p - r)
    q, s = p - 1, 0
    while q % 2 == 0:
        q //= 2
        s += 1
    z = 2
    while pow(z, (p - 1) // 2, p) != p - 1:
        z += 1
    m, c, t, r = s, pow(z, q, p), pow(n, q, p), pow(n, (q + 1) // 2, p)
    while t != 1:
        i, tmp = 1, (t * t) % p
        while tmp != 1:
            tmp = (tmp * tmp) % p
            i += 1
        b = pow(c, 1 << (m - i - 1), p)
        m, c, t, r = i, (b * b) % p, (t * b * b) % p, (r * b) % p
    return min(r, p - r)


def _var_residue(kind: int, tag: int, chain_idx: int, level: int, p: int, salt: int = 0) -> int:
    # Non-linear SplitMix64 mixing so kind (Var vs LogAtom vs LogExpr), tag, and salt
    # never share linear slopes (prevents x - y == log(x) - log(y) collisions).
    z = (
        ((tag + 1) * 0x9E3779B97F4A7C15)
        ^ ((kind + 1) * 0xBF58476D1CE4E5B9)
        ^ ((chain_idx + 3) * 0x94D049BB133111EB)
        ^ ((level + 7) * 0xD6E8FEB86659FD93)
        ^ (salt * 0xA0761D6478BD642F)
    ) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = z ^ (z >> 31)
    return (z % (p - 5)) + 3


def _name_tag(name: str) -> int:
    return int.from_bytes(hashlib.blake2b(name.encode("utf-8"), digest_size=8).digest(), "little")


def _qrat_mod(q: Fraction, p: int) -> int:
    return q.numerator % p if q.denominator == 1 else (q.numerator * pow(q.denominator, p - 2, p)) % p


# Symbolic IR (port of `ExpRing.SymIR`)
@dataclass(frozen=True)
class Const:
    q: Fraction

@dataclass(frozen=True)
class Var:
    idx: int

@dataclass(frozen=True)
class LogAtom:
    idx: int

@dataclass(frozen=True)
class LogExpr:
    arg: SymIR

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

@dataclass(frozen=True)
class Sin:
    a: SymIR

@dataclass(frozen=True)
class Cos:
    a: SymIR

@dataclass(frozen=True)
class Sqrt:
    a: SymIR


SymIR = Union[Const, Var, LogAtom, LogExpr, Neg, Inv, Add, Sub, Mul, Div, PowNat, Exp, Sin, Cos, Sqrt]


def ir_depth(ir: SymIR) -> int:
    if isinstance(ir, (Const, Var, LogAtom)):
        return 0
    if isinstance(ir, LogExpr):
        return ir_depth(ir.arg)
    if isinstance(ir, (Neg, Inv, PowNat, Sqrt)):
        return ir_depth(ir.a)
    if isinstance(ir, (Add, Sub, Mul, Div)):
        return max(ir_depth(ir.a), ir_depth(ir.b))
    if isinstance(ir, (Exp, Sin, Cos)):
        return ir_depth(ir.a) + 1
    raise TypeError(ir)


def ir_has_log(ir: SymIR) -> bool:
    if isinstance(ir, (Const, Var)):
        return False
    if isinstance(ir, (LogAtom, LogExpr)):
        return True
    if isinstance(ir, (Neg, Inv, PowNat, Exp, Sin, Cos, Sqrt)):
        return ir_has_log(ir.a)
    if isinstance(ir, (Add, Sub, Mul, Div)):
        return ir_has_log(ir.a) or ir_has_log(ir.b)
    raise TypeError(ir)


def _merge_grad(g1: Dict[Tuple[str, object], Fraction], g2: Dict[Tuple[str, object], Fraction]) -> Dict[Tuple[str, object], Fraction]:
    out = dict(g1)
    for k, c in g2.items():
        if (nv := out.get(k, Fraction(0)) + c) == 0:
            out.pop(k, None)
        else:
            out[k] = nv
    return out


def jet_log_grad(ir: SymIR) -> Optional[Tuple[Optional[Fraction], Dict[Tuple[str, object], Fraction]]]:
    """First-order Taylor gradient in log generators (port of `ExpRing.jetLogGrad`)."""
    if isinstance(ir, Const):
        return (ir.q, {})
    if isinstance(ir, Var):
        return (Fraction(0), {})
    if isinstance(ir, LogAtom):
        return (Fraction(0), {("atom", ir.idx): Fraction(1)})
    if isinstance(ir, LogExpr):
        return (Fraction(0), {("expr", ir.arg): Fraction(1)})
    if isinstance(ir, Neg):
        if (r := jet_log_grad(ir.a)) is None:
            return None
        return (None if r[0] is None else -r[0], {k: -c for k, c in r[1].items()})
    if isinstance(ir, (Add, Sub)):
        ra, rb = jet_log_grad(ir.a), jet_log_grad(ir.b)
        if ra is None or rb is None:
            return None
        sign = 1 if isinstance(ir, Add) else -1
        v = (ra[0] + sign * rb[0]) if (ra[0] is not None and rb[0] is not None) else None
        gb = rb[1] if sign == 1 else {k: -c for k, c in rb[1].items()}
        return (v, _merge_grad(ra[1], gb))
    if isinstance(ir, Mul):
        ra, rb = jet_log_grad(ir.a), jet_log_grad(ir.b)
        if ra is None or rb is None:
            return None
        va, ga = ra
        vb, gb = rb
        if not ga and not gb:
            return ((va * vb) if (va is not None and vb is not None) else None, {})
        if va is None or vb is None:
            return None
        g1 = {k: vb * c for k, c in ga.items()} if vb else {}
        g2 = {k: va * c for k, c in gb.items()} if va else {}
        return (va * vb, _merge_grad(g1, g2))
    if isinstance(ir, Div):
        ra, rb = jet_log_grad(ir.a), jet_log_grad(ir.b)
        if ra is None or rb is None or rb[1]:
            return None
        va, ga = ra
        vb = rb[0]
        if vb is None:
            return (None, {}) if not ga else None
        if vb == 0:
            return None
        if va is None and ga:
            return None
        return (None if va is None else va / vb, {k: c / vb for k, c in ga.items() if c})
    if isinstance(ir, Inv):
        return jet_log_grad(Div(Const(Fraction(1)), ir.a))
    if isinstance(ir, PowNat):
        if ir.k == 0:
            return (Fraction(1), {})
        if (ra := jet_log_grad(ir.a)) is None:
            return None
        va, ga = ra
        if not ga:
            return (None if va is None else va ** ir.k, {})
        if va is None:
            return None
        prev = va ** (ir.k - 1)
        fac = Fraction(ir.k) * prev
        return (prev * va, {k: fac * c for k, c in ga.items()} if fac else {})
    if isinstance(ir, Exp):
        if (ra := jet_log_grad(ir.a)) is None or ra[1]:
            return None
        return (Fraction(1) if ra[0] == 0 else None, {})
    return None


def normalize_ir_logs(atoms: Sequence[int], ir: SymIR) -> SymIR:
    """Pull integer log prefactors out of every Exp(...) (port of `ExpRing.normalizeIRLogs`)."""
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
    if isinstance(ir, Sin):
        return Sin(normalize_ir_logs(atoms, ir.a))
    if isinstance(ir, Cos):
        return Cos(normalize_ir_logs(atoms, ir.a))
    if isinstance(ir, Sqrt):
        return Sqrt(normalize_ir_logs(atoms, ir.a))
    if isinstance(ir, LogExpr):
        return LogExpr(normalize_ir_logs(atoms, ir.arg))
    if isinstance(ir, Exp):
        a_norm = normalize_ir_logs(atoms, ir.a)
        jet = jet_log_grad(a_norm) if ir_has_log(a_norm) else None
        if jet is None or not jet[1]:
            return Exp(a_norm)
        pref_rat = Fraction(1)
        pref_exprs: List[Tuple[SymIR, int]] = []
        rem: SymIR = a_norm
        for (kind, payload), coeff in jet[1].items():
            if coeff.denominator != 1:
                continue
            m = coeff.numerator
            if kind == "atom":
                idx = int(payload)  # type: ignore[arg-type]
                pref_rat = pref_rat * Fraction(atoms[idx] ** m) if m > 0 else pref_rat / Fraction(atoms[idx] ** (-m))
                rem = Sub(rem, Mul(Const(Fraction(m)), LogAtom(idx))) if m > 0 else Add(rem, Mul(Const(Fraction(-m)), LogAtom(idx)))
            else:
                inner: SymIR = payload  # type: ignore[assignment]
                pref_exprs.append((inner, m))
                rem = Sub(rem, Mul(Const(Fraction(m)), LogExpr(inner))) if m > 0 else Add(rem, Mul(Const(Fraction(-m)), LogExpr(inner)))
        out: SymIR = Exp(rem)
        for inner, m in pref_exprs:
            out = Mul(PowNat(inner, m) if m > 0 else Inv(PowNat(inner, -m)), out)
        return Mul(Const(pref_rat), out) if pref_rat != 1 else out
    return ir


def unimodular_row_basis(m_mat: Sequence[Sequence[int]], num_cols: int) -> Tuple[List[List[int]], List[List[int]]]:
    """Unimodular Z-lattice row reduction (port of `ExpRing.unimodularRowBasis`)."""
    work = [list(row) for row in m_mat]
    m, piv_row = len(work), 0
    piv_cols: List[int] = []
    for col in range(num_cols):
        if piv_row >= m:
            break
        while (nz := [r for r in range(piv_row, m) if work[r][col] != 0]):
            best = min(nz, key=lambda r: abs(work[r][col]))
            if best != piv_row:
                work[piv_row], work[best] = work[best], work[piv_row]
            if work[piv_row][col] < 0:
                work[piv_row] = [-v for v in work[piv_row]]
            pv = work[piv_row][col]
            any_rem = False
            for r in range(piv_row + 1, m):
                if (v := work[r][col]) != 0:
                    q = v // pv
                    work[r] = [work[r][c] - q * work[piv_row][c] for c in range(num_cols)]
                    any_rem |= work[r][col] != 0
            if not any_rem:
                piv_cols.append(col)
                piv_row += 1
                break
    basis = work[:piv_row]
    coords: List[List[int]] = []
    for r in range(m):
        rem = list(m_mat[r])
        cv: List[int] = []
        for j, pc in enumerate(piv_cols):
            q = rem[pc] // basis[j][pc]
            assert rem[pc] % basis[j][pc] == 0
            cv.append(q)
            rem = [rem[c] - q * basis[j][c] for c in range(num_cols)]
        assert all(v == 0 for v in rem)
        coords.append(cv)
    return basis, coords


def _extract_qrat(node: ast.AST) -> Optional[Fraction]:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            return None
        if isinstance(node.value, int):
            return Fraction(node.value)
        if isinstance(node.value, float):
            if not math.isfinite(node.value):
                raise ValueError(f"Non-finite float literal: {node.value}")
            return Fraction(str(node.value))
    if isinstance(node, ast.UnaryOp) and (v := _extract_qrat(node.operand)) is not None:
        return -v if isinstance(node.op, ast.USub) else (v if isinstance(node.op, ast.UAdd) else None)
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Pow):
            exp_q = _extract_qrat(node.right)
            base = _extract_qrat(node.left)
            if base is not None and exp_q is not None and exp_q.denominator == 1:
                k = exp_q.numerator
                if 0 <= k <= 256:
                    return base ** k
                if -256 <= k < 0 and base != 0:
                    return base ** k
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


def _exact_rat_sqrt(q: Fraction) -> Optional[Fraction]:
    if q < 0:
        return None
    sn = math.isqrt(q.numerator)
    sd = math.isqrt(q.denominator)
    if sn * sn == q.numerator and sd * sd == q.denominator:
        return Fraction(sn, sd)
    return None


class _Lowerer:
    def __init__(self) -> None:
        self.vars: List[str] = []
        self.log_rats: List[Fraction] = []
        self._vmap: Dict[str, int] = {}
        self._rmap: Dict[Fraction, int] = {}

    def _lower_sqrt(self, inner: SymIR) -> SymIR:
        if isinstance(inner, Const):
            if (sq := _exact_rat_sqrt(inner.q)) is not None:
                return Const(sq)
        if isinstance(inner, Mul) and isinstance(inner.a, Const):
            if (sq := _exact_rat_sqrt(inner.a.q)) is not None:
                return Mul(Const(sq), Sqrt(inner.b))
        if isinstance(inner, Mul) and isinstance(inner.b, Const):
            if (sq := _exact_rat_sqrt(inner.b.q)) is not None:
                return Mul(Const(sq), Sqrt(inner.a))
        return Sqrt(inner)

    def lower(self, node: ast.AST) -> SymIR:
        if (q := _extract_qrat(node)) is not None:
            return Const(q)
        if isinstance(node, ast.Name):
            if node.id not in self._vmap:
                self._vmap[node.id] = len(self.vars)
                self.vars.append(node.id)
            return Var(self._vmap[node.id])
        if isinstance(node, ast.UnaryOp):
            return Neg(self.lower(node.operand)) if isinstance(node.op, ast.USub) else self.lower(node.operand)
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Pow):
                exp_q = _extract_qrat(node.right)
                if exp_q is not None and exp_q.denominator == 1:
                    k = exp_q.numerator
                    b = self.lower(node.left)
                    return PowNat(b, k) if k >= 0 else Inv(PowNat(b, -k))
                if exp_q is not None and exp_q.denominator == 2:
                    k = exp_q.numerator
                    b = self.lower(node.left)
                    sq = self._lower_sqrt(b)
                    ak = abs(k)
                    base_pow: SymIR = sq if ak == 1 else Mul(PowNat(b, ak // 2), sq)
                    return base_pow if k >= 0 else Inv(base_pow)
            a, b = self.lower(node.left), self.lower(node.right)
            if isinstance(node.op, ast.Add):
                return Add(a, b)
            if isinstance(node.op, ast.Sub):
                return Sub(a, b)
            if isinstance(node.op, ast.Mult):
                return Mul(a, b)
            if isinstance(node.op, ast.Div):
                return Div(a, b)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and len(node.args) == 2:
            if node.func.id == "eml":
                ex = Exp(self.lower(node.args[0]))
                lg = self._lower_log(node.args[1])
                if isinstance(lg, Const) and lg.q == 0:
                    return ex
                return Sub(ex, lg)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and len(node.args) == 1:
            fn, arg = node.func.id, node.args[0]
            if fn == "exp":
                return Exp(self.lower(arg))
            if fn == "sinh":
                ep = Exp(self.lower(arg))
                return Div(Sub(ep, Inv(ep)), Const(Fraction(2)))
            if fn == "cosh":
                ep = Exp(self.lower(arg))
                return Div(Add(ep, Inv(ep)), Const(Fraction(2)))
            if fn == "tanh":
                ep = Exp(self.lower(arg))
                return Div(Sub(ep, Inv(ep)), Add(ep, Inv(ep)))
            if fn == "sigmoid":
                return Inv(Add(Const(Fraction(1)), Inv(Exp(self.lower(arg)))))
            if fn == "silu":
                u = self.lower(arg)
                return Mul(u, Inv(Add(Const(Fraction(1)), Inv(Exp(u)))))
            if fn == "softplus":
                return LogExpr(Add(Const(Fraction(1)), Exp(self.lower(arg))))
            if fn == "sin":
                return Sin(self.lower(arg))
            if fn == "cos":
                return Cos(self.lower(arg))
            if fn == "tan":
                u = self.lower(arg)
                return Div(Sin(u), Cos(u))
            if fn == "sqrt":
                return self._lower_sqrt(self.lower(arg))
            if fn == "rsqrt":
                return Inv(self._lower_sqrt(self.lower(arg)))
            if fn in ("log", "ln"):
                return self._lower_log(arg)
        raise ValueError(f"Unsupported AST: {ast.dump(node)}")

    def _lower_log(self, arg: ast.AST) -> SymIR:
        if isinstance(arg, ast.Call) and isinstance(arg.func, ast.Name) and arg.func.id == "exp" and len(arg.args) == 1:
            return self.lower(arg.args[0])
        if isinstance(arg, ast.Call) and isinstance(arg.func, ast.Name) and arg.func.id == "eml" and len(arg.args) == 2:
            if (q1 := _extract_qrat(arg.args[1])) is not None and q1 == 1:
                return self.lower(arg.args[0])
        if (q := _extract_qrat(arg)) is not None:
            if q <= 0:
                raise ValueError(f"log requires positive rational, got {q}")
            if q == 1:
                return Const(Fraction(0))
            if q not in self._rmap:
                self._rmap[q] = len(self.log_rats)
                self.log_rats.append(q)
            return LogAtom(-1 - self._rmap[q])
        if isinstance(arg, ast.BinOp):
            if isinstance(arg.op, ast.Mult):
                return Add(self._lower_log(arg.left), self._lower_log(arg.right))
            if isinstance(arg.op, ast.Div):
                return Sub(self._lower_log(arg.left), self._lower_log(arg.right))
            if isinstance(arg.op, ast.Pow) and isinstance(arg.right, ast.Constant) and isinstance(arg.right.value, int):
                return Mul(Const(Fraction(arg.right.value)), self._lower_log(arg.left))
        return LogExpr(self.lower(arg))


def _bind_logs(matrix: Sequence[Sequence[int]], ir: SymIR) -> SymIR:
    if isinstance(ir, LogAtom) and ir.idx < 0:
        acc: Optional[SymIR] = None
        for j, mult in enumerate(matrix[-1 - ir.idx]):
            if mult:
                term: SymIR = Mul(Const(Fraction(mult)), LogAtom(j))
                acc = term if acc is None else Add(acc, term)
        return Const(Fraction(0)) if acc is None else acc
    if isinstance(ir, Neg):
        return Neg(_bind_logs(matrix, ir.a))
    if isinstance(ir, Inv):
        return Inv(_bind_logs(matrix, ir.a))
    if isinstance(ir, PowNat):
        return PowNat(_bind_logs(matrix, ir.a), ir.k)
    if isinstance(ir, Exp):
        return Exp(_bind_logs(matrix, ir.a))
    if isinstance(ir, Sin):
        return Sin(_bind_logs(matrix, ir.a))
    if isinstance(ir, Cos):
        return Cos(_bind_logs(matrix, ir.a))
    if isinstance(ir, Sqrt):
        return Sqrt(_bind_logs(matrix, ir.a))
    if isinstance(ir, LogExpr):
        return LogExpr(_bind_logs(matrix, ir.arg))
    if isinstance(ir, Add):
        return Add(_bind_logs(matrix, ir.a), _bind_logs(matrix, ir.b))
    if isinstance(ir, Sub):
        return Sub(_bind_logs(matrix, ir.a), _bind_logs(matrix, ir.b))
    if isinstance(ir, Mul):
        return Mul(_bind_logs(matrix, ir.a), _bind_logs(matrix, ir.b))
    if isinstance(ir, Div):
        return Div(_bind_logs(matrix, ir.a), _bind_logs(matrix, ir.b))
    return ir


def _inv_mod(v: int, p: int) -> int:
    if v % p == 0:
        raise DomainSampleError("division by zero mod p")
    return pow(v, p - 2, p)


def _sin_cos_mod(chain_idx: int, level: int, arg: SymIR, var_tags: Optional[Sequence[int]], salt: int) -> Tuple[int, int]:
    p = PRIME_CHAINS[chain_idx][0][level]
    tg = TRIG_GENS[chain_idx][level]
    I_k = CHAIN_IMAGS[chain_idx][level]
    u = eval_mod(chain_idx, level - 1, arg, var_tags, salt)
    c = pow(tg, u, p)
    cinv = pow(c, p - 2, p)
    inv2 = (p + 1) // 2
    cos_v = ((c + cinv) * inv2) % p
    sin_v = (((c - cinv) * inv2) % p) * (p - I_k) % p
    return sin_v, cos_v


def eval_mod(
    chain_idx: int,
    level: int,
    ir: SymIR,
    var_tags: Optional[Sequence[int]] = None,
    salt: int = 0,
) -> int:
    primes, gens = PRIME_CHAINS[chain_idx]
    p = primes[level]
    if isinstance(ir, Const):
        return _qrat_mod(ir.q, p)
    if isinstance(ir, Var):
        tag = var_tags[ir.idx] if var_tags is not None else ir.idx
        return _var_residue(1, tag, chain_idx, level, p, salt)
    if isinstance(ir, LogAtom):
        return _var_residue(2, ir.idx, chain_idx, level, p, salt)
    if isinstance(ir, LogExpr):
        if isinstance(ir.arg, Var):
            tag = var_tags[ir.arg.idx] if var_tags is not None else ir.arg.idx
            return _var_residue(3, tag, chain_idx, level, p, salt)
        raise DiscreteLogBoundaryError("log(A + B) hits F_p discrete-log barrier")
    if isinstance(ir, Neg):
        return (-eval_mod(chain_idx, level, ir.a, var_tags, salt)) % p
    if isinstance(ir, Inv):
        return _inv_mod(eval_mod(chain_idx, level, ir.a, var_tags, salt), p)
    if isinstance(ir, Add):
        return (eval_mod(chain_idx, level, ir.a, var_tags, salt) + eval_mod(chain_idx, level, ir.b, var_tags, salt)) % p
    if isinstance(ir, Sub):
        return (eval_mod(chain_idx, level, ir.a, var_tags, salt) - eval_mod(chain_idx, level, ir.b, var_tags, salt)) % p
    if isinstance(ir, Mul):
        return (eval_mod(chain_idx, level, ir.a, var_tags, salt) * eval_mod(chain_idx, level, ir.b, var_tags, salt)) % p
    if isinstance(ir, Div):
        return (eval_mod(chain_idx, level, ir.a, var_tags, salt) * _inv_mod(eval_mod(chain_idx, level, ir.b, var_tags, salt), p)) % p
    if isinstance(ir, PowNat):
        return pow(eval_mod(chain_idx, level, ir.a, var_tags, salt), ir.k, p)
    if isinstance(ir, Exp):
        return pow(gens[level], eval_mod(chain_idx, level - 1, ir.a, var_tags, salt), p)
    if isinstance(ir, Sin):
        return _sin_cos_mod(chain_idx, level, ir.a, var_tags, salt)[0]
    if isinstance(ir, Cos):
        return _sin_cos_mod(chain_idx, level, ir.a, var_tags, salt)[1]
    if isinstance(ir, Sqrt):
        va = eval_mod(chain_idx, level, ir.a, var_tags, salt)
        r = _tonelli_shanks(va, p)
        if r is None:
            raise DomainSampleError("quadratic non-residue under sqrt mod p")
        return r
    raise TypeError(ir)


def eval_dual(
    chain_idx: int,
    level: int,
    ir: SymIR,
    diff_var: int,
    var_tags: Optional[Sequence[int]] = None,
    salt: int = 0,
) -> Tuple[Optional[int], int]:
    """Forward-mode AD mod p_level: d/dx log(A + B) = (A' + B') / (A + B) without discrete log."""
    primes, gens = PRIME_CHAINS[chain_idx]
    p = primes[level]
    if isinstance(ir, Const):
        return (_qrat_mod(ir.q, p), 0)
    if isinstance(ir, Var):
        tag = var_tags[ir.idx] if var_tags is not None else ir.idx
        return (_var_residue(1, tag, chain_idx, level, p, salt), int(ir.idx == diff_var))
    if isinstance(ir, LogAtom):
        return (_var_residue(2, ir.idx, chain_idx, level, p, salt), 0)
    if isinstance(ir, LogExpr):
        va, da = eval_dual(chain_idx, level, ir.arg, diff_var, var_tags, salt)
        if va is None:
            raise DiscreteLogBoundaryError("nested log(A + log(B + C))")
        if isinstance(ir.arg, Var):
            tag = var_tags[ir.arg.idx] if var_tags is not None else ir.arg.idx
            v_log = _var_residue(3, tag, chain_idx, level, p, salt)
        else:
            v_log = None
        return (v_log, (da * _inv_mod(va, p)) % p)
    if isinstance(ir, Neg):
        va, da = eval_dual(chain_idx, level, ir.a, diff_var, var_tags, salt)
        return (None if va is None else (-va) % p, (-da) % p)
    if isinstance(ir, Inv):
        va, da = eval_dual(chain_idx, level, ir.a, diff_var, var_tags, salt)
        if va is None:
            raise DiscreteLogBoundaryError("inverse of log(A + B)")
        inv = _inv_mod(va, p)
        return (inv, (-da * inv % p) * inv % p)
    if isinstance(ir, (Add, Sub)):
        va, da = eval_dual(chain_idx, level, ir.a, diff_var, var_tags, salt)
        vb, db = eval_dual(chain_idx, level, ir.b, diff_var, var_tags, salt)
        if isinstance(ir, Add):
            return (None if (va is None or vb is None) else (va + vb) % p, (da + db) % p)
        return (None if (va is None or vb is None) else (va - vb) % p, (da - db) % p)
    if isinstance(ir, Mul):
        va, da = eval_dual(chain_idx, level, ir.a, diff_var, var_tags, salt)
        vb, db = eval_dual(chain_idx, level, ir.b, diff_var, var_tags, salt)
        if va is not None and vb is not None:
            return ((va * vb) % p, (da * vb + va * db) % p)
        if va is not None and da == 0:
            return (None, (va * db) % p)
        if vb is not None and db == 0:
            return (None, (da * vb) % p)
        raise DiscreteLogBoundaryError("non-linear product with log(A + B)")
    if isinstance(ir, Div):
        va, da = eval_dual(chain_idx, level, ir.a, diff_var, var_tags, salt)
        vb, db = eval_dual(chain_idx, level, ir.b, diff_var, var_tags, salt)
        if vb is None:
            raise DiscreteLogBoundaryError("division by log(A + B)")
        inv_b = _inv_mod(vb, p)
        if va is not None:
            return ((va * inv_b) % p, ((da * vb - va * db) * inv_b % p) * inv_b % p)
        if db == 0:
            return (None, (da * inv_b) % p)
        raise DiscreteLogBoundaryError("division of log(A + B) by variable term")
    if isinstance(ir, PowNat):
        va, da = eval_dual(chain_idx, level, ir.a, diff_var, var_tags, salt)
        if ir.k == 0:
            return (1, 0)
        if ir.k == 1:
            return (va, da)
        if va is None:
            raise DiscreteLogBoundaryError("power of log(A + B)")
        return (pow(va, ir.k, p), (ir.k * pow(va, ir.k - 1, p) * da) % p)
    if isinstance(ir, Exp):
        ep = pow(gens[level], eval_mod(chain_idx, level - 1, ir.a, var_tags, salt), p)
        _, du = eval_dual(chain_idx, level, ir.a, diff_var, var_tags, salt)
        return (ep, (ep * du) % p)
    if isinstance(ir, Sin):
        sin_v, cos_v = _sin_cos_mod(chain_idx, level, ir.a, var_tags, salt)
        _, du = eval_dual(chain_idx, level, ir.a, diff_var, var_tags, salt)
        return (sin_v, (cos_v * du) % p)
    if isinstance(ir, Cos):
        sin_v, cos_v = _sin_cos_mod(chain_idx, level, ir.a, var_tags, salt)
        _, du = eval_dual(chain_idx, level, ir.a, diff_var, var_tags, salt)
        return (cos_v, (-sin_v * du) % p)
    if isinstance(ir, Sqrt):
        va, da = eval_dual(chain_idx, level, ir.a, diff_var, var_tags, salt)
        if va is None:
            raise DiscreteLogBoundaryError("sqrt of log(A + B)")
        r = _tonelli_shanks(va, p)
        if r is None or r == 0:
            raise DomainSampleError("non-residue or zero under sqrt derivative mod p")
        return (r, (da * _inv_mod((2 * r) % p, p)) % p)
    raise TypeError(ir)


def _dec_sin_cos(x: Decimal) -> Tuple[Decimal, Decimal]:
    """High-precision Decimal sin(x), cos(x) via Taylor series (stdlib only)."""
    x2 = x * x
    sin_term, sin_sum = x, x
    cos_term, cos_sum = Decimal(1), Decimal(1)
    for k in range(1, 60):
        cos_term = -cos_term * x2 / Decimal((2 * k - 1) * (2 * k))
        sin_term = -sin_term * x2 / Decimal((2 * k) * (2 * k + 1))
        cos_sum += cos_term
        sin_sum += sin_term
        if abs(cos_term) < Decimal("1e-58") and abs(sin_term) < Decimal("1e-58"):
            break
    return sin_sum, cos_sum


def _eval_decimal(ir: SymIR, env: Sequence[Decimal], atoms: Sequence[int]) -> Decimal:
    if isinstance(ir, Const):
        return Decimal(ir.q.numerator) / Decimal(ir.q.denominator)
    if isinstance(ir, Var):
        return env[ir.idx]
    if isinstance(ir, LogAtom):
        return Decimal(atoms[ir.idx]).ln()
    if isinstance(ir, LogExpr):
        v = _eval_decimal(ir.arg, env, atoms)
        if v <= 0:
            raise ValueError("log domain")
        return v.ln()
    if isinstance(ir, Neg):
        return -_eval_decimal(ir.a, env, atoms)
    if isinstance(ir, Inv):
        return Decimal(1) / _eval_decimal(ir.a, env, atoms)
    if isinstance(ir, Add):
        return _eval_decimal(ir.a, env, atoms) + _eval_decimal(ir.b, env, atoms)
    if isinstance(ir, Sub):
        return _eval_decimal(ir.a, env, atoms) - _eval_decimal(ir.b, env, atoms)
    if isinstance(ir, Mul):
        return _eval_decimal(ir.a, env, atoms) * _eval_decimal(ir.b, env, atoms)
    if isinstance(ir, Div):
        return _eval_decimal(ir.a, env, atoms) / _eval_decimal(ir.b, env, atoms)
    if isinstance(ir, PowNat):
        return _eval_decimal(ir.a, env, atoms) ** ir.k
    if isinstance(ir, Exp):
        return _eval_decimal(ir.a, env, atoms).exp()
    if isinstance(ir, Sin):
        return _dec_sin_cos(_eval_decimal(ir.a, env, atoms))[0]
    if isinstance(ir, Cos):
        return _dec_sin_cos(_eval_decimal(ir.a, env, atoms))[1]
    if isinstance(ir, Sqrt):
        v = _eval_decimal(ir.a, env, atoms)
        if v < 0:
            raise ValueError("sqrt domain")
        return v.sqrt()
    raise TypeError(ir)


def _same_anchor(ir_a: SymIR, ir_b: SymIR, n_vars: int, atoms: Sequence[int]) -> bool:
    rng = random.Random(20261213)
    with localcontext() as ctx:
        ctx.prec = 60
        tol = Decimal("1e-45")
        for attempt in range(32):
            env = (
                [Decimal(0)] * n_vars if attempt == 0
                else [Decimal(2)] * n_vars if attempt == 1
                else [Decimal(rng.randint(2, 20)) / Decimal(rng.randint(1, 5)) for _ in range(n_vars)]
            )
            try:
                va, vb = _eval_decimal(ir_a, env, atoms), _eval_decimal(ir_b, env, atoms)
            except (ValueError, ZeroDivisionError, InvalidOperation, OverflowError):
                continue
            return abs(va - vb) <= tol * max(Decimal(1), abs(va), abs(vb))
    raise ValueError("no real anchor point found")


def _compile(exprs: Sequence[str]) -> Tuple[List[SymIR], List[int], List[str], int]:
    low = _Lowerer()
    raws = [low.lower(ast.parse(e, mode="eval").body) for e in exprs]
    atoms, matrix = coprime_log_basis(low.log_rats) if low.log_rats else ([], [])
    syms = [normalize_ir_logs(atoms, _bind_logs(matrix, r)) for r in raws]
    depth = max((ir_depth(s) for s in syms), default=0)
    if depth >= len(PRIME_CHAINS[0][0]):
        raise ValueError(f"exp depth {depth} exceeds chain limit {len(PRIME_CHAINS[0][0]) - 1}")
    return syms, atoms, low.vars, depth


def fingerprint(expr: str, level: int = 4) -> Tuple[int, ...]:
    """Dual Cunningham-chain modular fingerprint in O(|AST|)."""
    syms, _, var_names, depth = _compile([expr])
    if depth > level:
        raise ValueError(f"exp depth {depth} exceeds level {level}")
    vtags = [_name_tag(v) for v in var_names]
    return tuple(eval_mod(ci, level, syms[0], vtags) for ci in range(len(PRIME_CHAINS)))


def grad_fingerprint(expr: str, level: int = 4) -> Tuple[Tuple[int, ...], ...]:
    """Exact mod-p gradient fingerprint (handles linear log(A + B) without discrete log)."""
    syms, _, var_names, depth = _compile([expr])
    if depth > level:
        raise ValueError(f"exp depth {depth} exceeds level {level}")
    vtags = [_name_tag(v) for v in var_names]
    order = sorted(range(len(var_names)), key=var_names.__getitem__)
    return tuple(
        tuple(eval_dual(ci, level, syms[0], vi, vtags)[1] for vi in order)
        for ci in range(len(PRIME_CHAINS))
    )


def equivalent(expr_a: str, expr_b: str) -> bool:
    """Check algebraic equivalence of two exp/log/trig/sqrt expressions modulo Cunningham prime chains."""
    syms, atoms, var_names, top = _compile([expr_a, expr_b])
    ir_a, ir_b = syms
    for salt in range(64):
        try:
            return all(eval_mod(ci, top, ir_a, salt=salt) == eval_mod(ci, top, ir_b, salt=salt) for ci in range(len(PRIME_CHAINS)))
        except DomainSampleError:
            continue
        except DiscreteLogBoundaryError:
            for d_salt in range(64):
                try:
                    for ci in range(len(PRIME_CHAINS)):
                        for vi in range(len(var_names)):
                            if eval_dual(ci, top, ir_a, vi, salt=d_salt)[1] != eval_dual(ci, top, ir_b, vi, salt=d_salt)[1]:
                                return False
                    return _same_anchor(ir_a, ir_b, len(var_names), atoms)
                except DomainSampleError:
                    continue
            raise DomainSampleError("could not find valid sample point for dual evaluation")
    raise DomainSampleError("could not find valid sample point for modular evaluation")


def deduplicate(expressions: Iterable[str], level: int = 4) -> List[str]:
    """Deduplicate formulas in O(1) hash-table time per formula using a shared basis."""
    expr_list = list(expressions)
    if not expr_list:
        return []
    syms, _, var_names, depth = _compile(expr_list)
    if depth > level:
        raise ValueError(f"exp depth {depth} exceeds level {level}")
    vtags = [_name_tag(v) for v in var_names]
    seen, unique = set(), []
    for expr, sym in zip(expr_list, syms):
        fp = tuple(eval_mod(ci, level, sym, vtags) for ci in range(len(PRIME_CHAINS)))
        if fp not in seen:
            seen.add(fp)
            unique.append(expr)
    return unique


if __name__ == "__main__":
    # Mirror of all 12 VerificationTests in lean/ExpRing.lean
    assert equivalent("exp(2*x + y) * exp(-x)", "exp(x) * exp(y)")
    assert equivalent("exp(x / 2)**2", "exp(x)")
    assert equivalent("tanh(60000 * x)", "(exp(120000 * x) - 1) / (exp(120000 * x) + 1)")
    assert equivalent("cosh(80 * x)**2 - sinh(80 * x)**2", "1")
    assert equivalent("log(12)", "2 * log(2) + log(3)")
    assert equivalent("log(8) / log(2)", "3")
    assert equivalent("exp(2 * log(3) + x)", "9 * exp(x)")
    assert equivalent("tanh(log(2) + x)", "(4 * exp(2 * x) - 1) / (4 * exp(2 * x) + 1)")
    assert equivalent("exp((exp(2 * x) + exp(x)) / (exp(x) + 1))", "exp(exp(x))")
    assert equivalent("exp(exp(log(2) + x))", "exp(2 * exp(x))")
    assert equivalent("exp(exp(tanh(50 * x)))", "exp(exp((exp(100 * x) - 1) / (exp(100 * x) + 1)))")
    assert not equivalent("exp(x + y)", "exp(x) + exp(y)")

    # 1024-bit unfactored log, exp(log), and AD log(A + B)
    N = ((1 << 511) + 111) * ((1 << 513) + 75)
    assert equivalent(f"log({N * N})", f"2 * log({N})")
    assert equivalent("exp(log(x))", "x")
    assert equivalent("exp(log(2))", "2")
    assert equivalent("exp(exp(x)) - exp(exp(x))", "0")
    assert equivalent("log(1 + exp(x))", "x + log(1 + exp(-x))")
    assert not equivalent("log(1 + exp(x))", "x + log(1 + exp(-x)) + 1")
    assert equivalent("log(exp(x) + exp(y))", "x + log(1 + exp(y - x))")
    assert equivalent("log(exp(x) / (exp(x) + exp(y)))", "x - log(exp(x) + exp(y))")
    assert equivalent("-log(sigmoid(x))", "log(1 + exp(-x))")
    assert equivalent("log(x**2 - 1)", "log(x - 1) + log(x + 1)")
    assert unimodular_row_basis([[60000], [120000]], 1) == ([[60000]], [[1], [2]])

    # Order-invariant variable hashing and shared-basis batch deduplication
    assert fingerprint("x - y") == fingerprint("-y + x")
    assert fingerprint("x - y") != fingerprint("y - x")
    assert fingerprint("x + 1") != fingerprint("y + 1")
    assert grad_fingerprint("log(1 + exp(x + 2*y))") == grad_fingerprint("log(1 + exp(2*y + x))")
    assert deduplicate(["log(12)", "2 * log(2) + log(3)", "x - y", "-y + x", "y - x"]) == [
        "log(12)",
        "x - y",
        "y - x",
    ]
    print("exp_ring.py: ok")
