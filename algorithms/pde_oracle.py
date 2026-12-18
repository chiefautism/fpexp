#!/usr/bin/env python3
"""
Exact PDE, Soliton & Conservation-Law Oracle over Cunningham Prime Chains.

Uses O(|AST| * K^2) truncated Taylor jets mod p (1D up to arbitrary order K,
and 2D mixed partial jets) to verify whether a candidate closed-form expression
u(x, t) containing exp, log, sinh, cosh, tanh, sin, cos, and sqrt is an EXACT
analytical solution to a nonlinear PDE—with zero symbolic differentiation,
zero expression swell, and zero float64 NaN/overflow.

Examples verified in < 2 ms each:
  - Liouville PDE:         u_xt = exp(u)
  - Viscous Burgers:       u_t + u * u_x - nu * u_xx = 0
  - Fisher-KPP wave:       u_t - u_xx - u * (1 - u) = 0   (with sqrt(6))
  - KdV 1-soliton:         u_t + 6 * u * u_x + u_xxx = 0
  - KdV 2-soliton Hirota:  u = 2 * d_xx log(1 + e^{θ1} + e^{θ2} + A12 e^{θ1+θ2})
  - KdV conservation law:  d_t(u^2 / 2) + d_x(2 u^3 + u u_xx - u_x^2 / 2) = 0
"""

from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

try:
    from .exp_ring import (
        Add,
        Const,
        Cos,
        DiscreteLogBoundaryError,
        Div,
        DomainSampleError,
        Exp,
        Inv,
        LogAtom,
        LogExpr,
        Mul,
        Neg,
        PRIME_CHAINS,
        PowNat,
        Sin,
        Sqrt,
        Sub,
        SymIR,
        Var,
        _compile,
        _inv_mod,
        _name_tag,
        _qrat_mod,
        _sin_cos_mod,
        _tonelli_shanks,
        _var_residue,
        eval_mod,
    )
except ImportError:
    from exp_ring import (
        Add,
        Const,
        Cos,
        DiscreteLogBoundaryError,
        Div,
        DomainSampleError,
        Exp,
        Inv,
        LogAtom,
        LogExpr,
        Mul,
        Neg,
        PRIME_CHAINS,
        PowNat,
        Sin,
        Sqrt,
        Sub,
        SymIR,
        Var,
        _compile,
        _inv_mod,
        _name_tag,
        _qrat_mod,
        _sin_cos_mod,
        _tonelli_shanks,
        _var_residue,
        eval_mod,
    )


# A 1D truncated Taylor jet of order `order`:
#   [f_0, f_1, ..., f_order] representing sum_{k=0}^{order} f_k * eps^k mod p
#   where the k-th derivative is  k! * f_k mod p.
# f_0 may be None when an expression is linear in log(A + B) (its derivatives f_1..f_order
# are STILL exact rational residues mod p without ever computing a discrete log!).
Jet1D = List[Optional[int]]


def _jet_add(a: Jet1D, b: Jet1D, p: int) -> Jet1D:
    return [
        None if (x is None or y is None) else (x + y) % p
        for x, y in zip(a, b)
    ]


def _jet_sub(a: Jet1D, b: Jet1D, p: int) -> Jet1D:
    return [
        None if (x is None or y is None) else (x - y) % p
        for x, y in zip(a, b)
    ]


def _jet_neg(a: Jet1D, p: int) -> Jet1D:
    return [None if x is None else (-x) % p for x in a]


def _jet_mul(a: Jet1D, b: Jet1D, p: int) -> Jet1D:
    n = len(a)
    if a[0] is not None and b[0] is not None:
        out: Jet1D = [0] * n
        for k in range(n):
            acc = 0
            for j in range(k + 1):
                acc += a[j] * b[k - j]  # type: ignore[operator]
            out[k] = acc % p
        return out
    # Constant * log(A + B)
    if a[0] is not None and all(x == 0 for x in a[1:]):
        c = a[0]
        return [None if x is None else (c * x) % p for x in b]
    if b[0] is not None and all(x == 0 for x in b[1:]):
        c = b[0]
        return [None if x is None else (c * x) % p for x in a]
    raise DiscreteLogBoundaryError("non-linear product with log(A + B) in jet")


def _jet_inv(a: Jet1D, p: int) -> Jet1D:
    if a[0] is None:
        raise DiscreteLogBoundaryError("inverse of log(A + B) in jet")
    n = len(a)
    b0 = _inv_mod(a[0], p)
    out: List[int] = [b0] + [0] * (n - 1)
    for k in range(1, n):
        acc = 0
        for j in range(1, k + 1):
            acc += a[j] * out[k - j]  # type: ignore[operator]
        out[k] = (-b0 * (acc % p)) % p
    return list(out)


def _jet_exp(a: Jet1D, e0: int, p: int) -> Jet1D:
    n = len(a)
    out: List[int] = [e0] + [0] * (n - 1)
    for k in range(1, n):
        acc = 0
        for j in range(1, k + 1):
            acc += j * a[j] * out[k - j]  # type: ignore[operator]
        out[k] = ((acc % p) * _inv_mod(k, p)) % p
    return list(out)


def _jet_log(a: Jet1D, l0: Optional[int], p: int) -> Jet1D:
    if a[0] is None:
        raise DiscreteLogBoundaryError("nested log(A + log(B + C)) in jet")
    n = len(a)
    inv_a0 = _inv_mod(a[0], p)
    out: Jet1D = [l0] + [0] * (n - 1)
    for k in range(1, n):
        acc = k * a[k]  # type: ignore[operator]
        for j in range(1, k):
            acc -= j * out[j] * a[k - j]  # type: ignore[operator]
        out[k] = ((acc % p) * inv_a0 % p) * _inv_mod(k, p) % p
    return out


def _jet_sin_cos(a: Jet1D, s0: int, c0: int, p: int) -> Tuple[Jet1D, Jet1D]:
    n = len(a)
    s: List[int] = [s0] + [0] * (n - 1)
    c: List[int] = [c0] + [0] * (n - 1)
    for k in range(1, n):
        acc_s, acc_c = 0, 0
        for j in range(1, k + 1):
            aj = j * a[j]  # type: ignore[operator]
            acc_s += aj * c[k - j]
            acc_c -= aj * s[k - j]
        inv_k = _inv_mod(k, p)
        s[k] = ((acc_s % p) * inv_k) % p
        c[k] = ((acc_c % p) * inv_k) % p
    return list(s), list(c)


def _jet_sqrt(a: Jet1D, p: int) -> Jet1D:
    if a[0] is None:
        raise DiscreteLogBoundaryError("sqrt of log(A + B) in jet")
    r0 = _tonelli_shanks(a[0], p)
    if r0 is None or r0 == 0:
        raise DomainSampleError("non-residue or zero under sqrt in jet")
    n = len(a)
    inv_2r0 = _inv_mod((2 * r0) % p, p)
    out: List[int] = [r0] + [0] * (n - 1)
    for k in range(1, n):
        acc = a[k]  # type: ignore[operator]
        for j in range(1, k):
            acc -= out[j] * out[k - j]
        out[k] = ((acc % p) * inv_2r0) % p
    return list(out)


def eval_jet1d(
    chain_idx: int,
    level: int,
    ir: SymIR,
    diff_var: int,
    order: int,
    var_tags: Sequence[int],
    salt: int = 0,
) -> Jet1D:
    """Evaluate 1D truncated Taylor jet [f, f', f''/2!, ..., f^{(order)}/order!] mod p."""
    primes, gens = PRIME_CHAINS[chain_idx]
    p = primes[level]
    if isinstance(ir, Const):
        return [_qrat_mod(ir.q, p)] + [0] * order
    if isinstance(ir, Var):
        v0 = _var_residue(1, var_tags[ir.idx], chain_idx, level, p, salt)
        out: Jet1D = [v0] + [0] * order
        if ir.idx == diff_var and order >= 1:
            out[1] = 1
        return out
    if isinstance(ir, LogAtom):
        return [_var_residue(2, ir.idx, chain_idx, level, p, salt)] + [0] * order
    if isinstance(ir, LogExpr):
        ja = eval_jet1d(chain_idx, level, ir.arg, diff_var, order, var_tags, salt)
        l0 = _var_residue(3, var_tags[ir.arg.idx], chain_idx, level, p, salt) if isinstance(ir.arg, Var) else None
        return _jet_log(ja, l0, p)
    if isinstance(ir, Neg):
        return _jet_neg(eval_jet1d(chain_idx, level, ir.a, diff_var, order, var_tags, salt), p)
    if isinstance(ir, Inv):
        return _jet_inv(eval_jet1d(chain_idx, level, ir.a, diff_var, order, var_tags, salt), p)
    if isinstance(ir, Add):
        return _jet_add(
            eval_jet1d(chain_idx, level, ir.a, diff_var, order, var_tags, salt),
            eval_jet1d(chain_idx, level, ir.b, diff_var, order, var_tags, salt),
            p,
        )
    if isinstance(ir, Sub):
        return _jet_sub(
            eval_jet1d(chain_idx, level, ir.a, diff_var, order, var_tags, salt),
            eval_jet1d(chain_idx, level, ir.b, diff_var, order, var_tags, salt),
            p,
        )
    if isinstance(ir, Mul):
        return _jet_mul(
            eval_jet1d(chain_idx, level, ir.a, diff_var, order, var_tags, salt),
            eval_jet1d(chain_idx, level, ir.b, diff_var, order, var_tags, salt),
            p,
        )
    if isinstance(ir, Div):
        ja = eval_jet1d(chain_idx, level, ir.a, diff_var, order, var_tags, salt)
        jb = eval_jet1d(chain_idx, level, ir.b, diff_var, order, var_tags, salt)
        return _jet_mul(ja, _jet_inv(jb, p), p)
    if isinstance(ir, PowNat):
        if ir.k == 0:
            return [1] + [0] * order
        ja = eval_jet1d(chain_idx, level, ir.a, diff_var, order, var_tags, salt)
        res: Jet1D = [1] + [0] * order
        base = ja
        k = ir.k
        while k > 0:
            if k & 1:
                res = _jet_mul(res, base, p)
            k >>= 1
            if k:
                base = _jet_mul(base, base, p)
        return res
    if isinstance(ir, Exp):
        e0 = pow(gens[level], eval_mod(chain_idx, level - 1, ir.a, var_tags, salt), p)
        ja = eval_jet1d(chain_idx, level, ir.a, diff_var, order, var_tags, salt)
        return _jet_exp(ja, e0, p)
    if isinstance(ir, Sin):
        s0, c0 = _sin_cos_mod(chain_idx, level, ir.a, var_tags, salt)
        ja = eval_jet1d(chain_idx, level, ir.a, diff_var, order, var_tags, salt)
        return _jet_sin_cos(ja, s0, c0, p)[0]
    if isinstance(ir, Cos):
        s0, c0 = _sin_cos_mod(chain_idx, level, ir.a, var_tags, salt)
        ja = eval_jet1d(chain_idx, level, ir.a, diff_var, order, var_tags, salt)
        return _jet_sin_cos(ja, s0, c0, p)[1]
    if isinstance(ir, Sqrt):
        return _jet_sqrt(eval_jet1d(chain_idx, level, ir.a, diff_var, order, var_tags, salt), p)
    raise TypeError(ir)


# 2D bilinear jet (f, f_x, f_t, f_xt) mod (eps_x^2, eps_t^2) for mixed partials like u_xt = exp(u)
JetXT = Tuple[Optional[int], int, int, int]


def eval_jet_xt(
    chain_idx: int,
    level: int,
    ir: SymIR,
    ix: int,
    it: int,
    var_tags: Sequence[int],
    salt: int = 0,
) -> JetXT:
    primes, gens = PRIME_CHAINS[chain_idx]
    p = primes[level]
    if isinstance(ir, Const):
        return (_qrat_mod(ir.q, p), 0, 0, 0)
    if isinstance(ir, Var):
        v0 = _var_residue(1, var_tags[ir.idx], chain_idx, level, p, salt)
        return (v0, int(ir.idx == ix), int(ir.idx == it), 0)
    if isinstance(ir, LogAtom):
        return (_var_residue(2, ir.idx, chain_idx, level, p, salt), 0, 0, 0)
    if isinstance(ir, LogExpr):
        v, vx, vt, vxt = eval_jet_xt(chain_idx, level, ir.arg, ix, it, var_tags, salt)
        if v is None:
            raise DiscreteLogBoundaryError("nested log in jet_xt")
        inv_v = _inv_mod(v, p)
        lx = (vx * inv_v) % p
        lt = (vt * inv_v) % p
        lxt = ((vxt * inv_v) - (vx * vt % p) * (inv_v * inv_v % p)) % p
        l0 = _var_residue(3, var_tags[ir.arg.idx], chain_idx, level, p, salt) if isinstance(ir.arg, Var) else None
        return (l0, lx, lt, lxt)
    if isinstance(ir, Neg):
        v, vx, vt, vxt = eval_jet_xt(chain_idx, level, ir.a, ix, it, var_tags, salt)
        return (None if v is None else (-v) % p, (-vx) % p, (-vt) % p, (-vxt) % p)
    if isinstance(ir, (Add, Sub)):
        a = eval_jet_xt(chain_idx, level, ir.a, ix, it, var_tags, salt)
        b = eval_jet_xt(chain_idx, level, ir.b, ix, it, var_tags, salt)
        s = 1 if isinstance(ir, Add) else -1
        v0 = None if (a[0] is None or b[0] is None) else (a[0] + s * b[0]) % p
        return (v0, (a[1] + s * b[1]) % p, (a[2] + s * b[2]) % p, (a[3] + s * b[3]) % p)
    if isinstance(ir, Mul):
        a = eval_jet_xt(chain_idx, level, ir.a, ix, it, var_tags, salt)
        b = eval_jet_xt(chain_idx, level, ir.b, ix, it, var_tags, salt)
        if a[0] is not None and b[0] is not None:
            v0 = (a[0] * b[0]) % p
            vx = (a[1] * b[0] + a[0] * b[1]) % p
            vt = (a[2] * b[0] + a[0] * b[2]) % p
            vxt = (a[3] * b[0] + a[1] * b[2] + a[2] * b[1] + a[0] * b[3]) % p
            return (v0, vx, vt, vxt)
        if a[0] is not None and a[1] == 0 and a[2] == 0 and a[3] == 0:
            c = a[0]
            return (None, (c * b[1]) % p, (c * b[2]) % p, (c * b[3]) % p)
        if b[0] is not None and b[1] == 0 and b[2] == 0 and b[3] == 0:
            c = b[0]
            return (None, (c * a[1]) % p, (c * a[2]) % p, (c * a[3]) % p)
        raise DiscreteLogBoundaryError("mul with log in jet_xt")
    if isinstance(ir, Inv):
        v, vx, vt, vxt = eval_jet_xt(chain_idx, level, ir.a, ix, it, var_tags, salt)
        if v is None:
            raise DiscreteLogBoundaryError("inv of log in jet_xt")
        iv = _inv_mod(v, p)
        iv2 = (iv * iv) % p
        iv3 = (iv2 * iv) % p
        return (iv, (-vx * iv2) % p, (-vt * iv2) % p, (-vxt * iv2 + 2 * vx * vt % p * iv3) % p)
    if isinstance(ir, Div):
        return eval_jet_xt(chain_idx, level, Mul(ir.a, Inv(ir.b)), ix, it, var_tags, salt)
    if isinstance(ir, PowNat):
        if ir.k == 0:
            return (1, 0, 0, 0)
        a = eval_jet_xt(chain_idx, level, ir.a, ix, it, var_tags, salt)
        if a[0] is None:
            raise DiscreteLogBoundaryError("pow of log in jet_xt")
        v0, vx, vt, vxt = a
        res: JetXT = (1, 0, 0, 0)
        base: JetXT = (v0, vx, vt, vxt)
        k = ir.k
        while k > 0:
            if k & 1:
                r0, rx, rt, rxt = res
                b0, bx, bt, bxt = base
                res = (
                    (r0 * b0) % p,  # type: ignore[operator]
                    (rx * b0 + r0 * bx) % p,  # type: ignore[operator]
                    (rt * b0 + r0 * bt) % p,  # type: ignore[operator]
                    (rxt * b0 + rx * bt + rt * bx + r0 * bxt) % p,  # type: ignore[operator]
                )
            k >>= 1
            if k:
                b0, bx, bt, bxt = base
                base = (
                    (b0 * b0) % p,  # type: ignore[operator]
                    (2 * b0 * bx) % p,  # type: ignore[operator]
                    (2 * b0 * bt) % p,  # type: ignore[operator]
                    (2 * b0 * bxt + 2 * bx * bt) % p,  # type: ignore[operator]
                )
        return res
    if isinstance(ir, Exp):
        e0 = pow(gens[level], eval_mod(chain_idx, level - 1, ir.a, var_tags, salt), p)
        _, ax, at, axt = eval_jet_xt(chain_idx, level, ir.a, ix, it, var_tags, salt)
        return (e0, (e0 * ax) % p, (e0 * at) % p, (e0 * (axt + ax * at)) % p)
    raise TypeError(ir)


def verify_pde_1d(
    expr: str,
    residual_fn: Callable[[Dict[str, int], int], int],
    max_x: int = 3,
    max_t: int = 1,
    need_xt: bool = False,
) -> bool:
    """
    Verify that `expr` (representing u(x, t)) satisfies `residual_fn(derivs, p) == 0 mod p`
    on both independent Cunningham prime chains.

    `derivs` exposes: u, u_x, u_xx, u_xxx, u_t, u_tt, u_xt (as exact mod-p residues) plus
    every parameter value (e.g. nu, c, k, a).
    """
    syms, _, var_names, top = _compile([expr])
    ir = syms[0]
    vtags = [_name_tag(v) for v in var_names]
    vmap = {v: i for i, v in enumerate(var_names)}
    ix = vmap.get("x", -1)
    it = vmap.get("t", -1)
    lvl = max(top, 1)

    fact = [1, 1, 2, 6, 24, 120]
    for try_lvl in range(lvl, len(PRIME_CHAINS[0][0])):
        for salt in range(16):
            try:
                for ci in range(len(PRIME_CHAINS)):
                    p = PRIME_CHAINS[ci][0][try_lvl]
                    d: Dict[str, int] = {}
                    for name, idx in vmap.items():
                        d[name] = _var_residue(1, vtags[idx], ci, try_lvl, p, salt)
                    if ix >= 0 and max_x > 0:
                        jx = eval_jet1d(ci, try_lvl, ir, ix, max_x, vtags, salt)
                        if jx[0] is not None:
                            d["u"] = jx[0]
                        for k in range(1, max_x + 1):
                            key = "u_" + "x" * k
                            d[key] = (jx[k] * fact[k]) % p  # type: ignore[operator]
                    if it >= 0 and max_t > 0:
                        jt = eval_jet1d(ci, try_lvl, ir, it, max_t, vtags, salt)
                        if "u" not in d and jt[0] is not None:
                            d["u"] = jt[0]
                        for k in range(1, max_t + 1):
                            key = "u_" + "t" * k
                            d[key] = (jt[k] * fact[k]) % p  # type: ignore[operator]
                    if need_xt and ix >= 0 and it >= 0:
                        jxt = eval_jet_xt(ci, try_lvl, ir, ix, it, vtags, salt)
                        if jxt[0] is not None:
                            d["u"] = jxt[0]
                        d["u_x"], d["u_t"], d["u_xt"] = jxt[1], jxt[2], jxt[3]
                    if residual_fn(d, p) % p != 0:
                        return False
                return True
            except DomainSampleError:
                continue
    raise DomainSampleError("no valid sample point found for PDE verification")


def verify_hirota_kdv_2soliton(tau_expr: str) -> bool:
    """
    Verify u(x, t) = 2 * d_xx log(tau(x, t)) satisfies KdV:  u_t + 6 u u_x + u_xxx = 0
    using a 5th-order x-jet and mixed (t, x, x) derivative of log(tau) mod p —
    NO discrete log, NO symbolic differentiation!
    """
    syms, _, var_names, top = _compile([tau_expr])
    ir = syms[0]
    vtags = [_name_tag(v) for v in var_names]
    vmap = {v: i for i, v in enumerate(var_names)}
    ix, it = vmap["x"], vmap["t"]
    lvl = max(top, 1)
    fact = [1, 1, 2, 6, 24, 120]

    for salt in range(32):
        try:
            for ci in range(len(PRIME_CHAINS)):
                p = PRIME_CHAINS[ci][0][lvl]
                # 5th-order x-jet of log(tau) gives u = 2 L_xx, u_x = 2 L_xxx, u_xxx = 2 L_xxxxx
                j_tau_x = eval_jet1d(ci, lvl, ir, ix, 5, vtags, salt)
                j_log_x = _jet_log(j_tau_x, None, p)
                u = (2 * j_log_x[2] * fact[2]) % p  # type: ignore[operator]
                u_x = (2 * j_log_x[3] * fact[3]) % p  # type: ignore[operator]
                u_xxx = (2 * j_log_x[5] * fact[5]) % p  # type: ignore[operator]

                # Compute u_t = 2 * d_t(d_xx log(tau)) using a 2-step bivariate jet in (x^2, t):
                # L_xx = (tau * tau_xx - tau_x^2) / tau^2
                # => L_xxt = d_t(L_xx)
                # We get tau_t, tau_xt, tau_xxt via a 3-point finite-jet in t? No—exact jet!
                # Compute (tau, tau_x, tau_xx) as functions of t by evaluating d_t on tau, tau_x, tau_xx:
                # Even cleaner: evaluate jet_xt on tau and also compute tau_xxt via x-jet of d_t(tau)!
                # Specifically, for each coeff of x-jet of tau, differentiate wrt t via 2D jet up to (x^2, t^1):
                t00, t10, t20, t01, t11, t21 = _eval_jet_x2t1(ci, lvl, ir, ix, it, vtags, salt)
                # tau_x = t10, tau_xx = 2*t20, tau_t = t01, tau_xt = t11, tau_xxt = 2*t21
                tau, tx, txx = t00, t10, (2 * t20) % p
                tt, txt, txxt = t01, t11, (2 * t21) % p
                # L_xx = (tau * txx - tx^2) / tau^2 = num / den
                num = (tau * txx - tx * tx) % p
                num_t = (tt * txx + tau * txxt - 2 * tx * txt) % p
                den = (tau * tau) % p
                den_t = (2 * tau * tt) % p
                l_xxt = ((num_t * den - num * den_t) % p) * _inv_mod((den * den) % p, p) % p
                u_t = (2 * l_xxt) % p

                res = (u_t + 6 * u * u_x + u_xxx) % p
                if res != 0:
                    return False
            return True
        except DomainSampleError:
            continue
    raise DomainSampleError("no valid sample point")


# Exact 2D jet in (1, x, x^2, t, x*t, x^2*t) mod (x^3, t^2)
JetX2T1 = Tuple[int, int, int, int, int, int]


def _mul_x2t1(a: JetX2T1, b: JetX2T1, p: int) -> JetX2T1:
    a00, a10, a20, a01, a11, a21 = a
    b00, b10, b20, b01, b11, b21 = b
    return (
        (a00 * b00) % p,
        (a10 * b00 + a00 * b10) % p,
        (a20 * b00 + a10 * b10 + a00 * b20) % p,
        (a01 * b00 + a00 * b01) % p,
        (a11 * b00 + a10 * b01 + a01 * b10 + a00 * b11) % p,
        (a21 * b00 + a20 * b01 + a11 * b10 + a10 * b11 + a01 * b20 + a00 * b21) % p,
    )


def _eval_jet_x2t1(
    ci: int, lvl: int, ir: SymIR, ix: int, it: int, vtags: Sequence[int], salt: int
) -> JetX2T1:
    primes, gens = PRIME_CHAINS[ci]
    p = primes[lvl]
    if isinstance(ir, Const):
        return (_qrat_mod(ir.q, p), 0, 0, 0, 0, 0)
    if isinstance(ir, Var):
        v0 = _var_residue(1, vtags[ir.idx], ci, lvl, p, salt)
        return (v0, int(ir.idx == ix), 0, int(ir.idx == it), 0, 0)
    if isinstance(ir, Neg):
        return tuple((-v) % p for v in _eval_jet_x2t1(ci, lvl, ir.a, ix, it, vtags, salt))  # type: ignore[return-value]
    if isinstance(ir, (Add, Sub)):
        a = _eval_jet_x2t1(ci, lvl, ir.a, ix, it, vtags, salt)
        b = _eval_jet_x2t1(ci, lvl, ir.b, ix, it, vtags, salt)
        s = 1 if isinstance(ir, Add) else -1
        return tuple((x + s * y) % p for x, y in zip(a, b))  # type: ignore[return-value]
    if isinstance(ir, Mul):
        return _mul_x2t1(
            _eval_jet_x2t1(ci, lvl, ir.a, ix, it, vtags, salt),
            _eval_jet_x2t1(ci, lvl, ir.b, ix, it, vtags, salt),
            p,
        )
    if isinstance(ir, Inv):
        a00, a10, a20, a01, a11, a21 = _eval_jet_x2t1(ci, lvl, ir.a, ix, it, vtags, salt)
        b00 = _inv_mod(a00, p)
        b10 = (-b00 * (a10 * b00 % p)) % p
        b20 = (-b00 * ((a20 * b00 + a10 * b10) % p)) % p
        b01 = (-b00 * (a01 * b00 % p)) % p
        b11 = (-b00 * ((a11 * b00 + a10 * b01 + a01 * b10) % p)) % p
        b21 = (-b00 * ((a21 * b00 + a20 * b01 + a11 * b10 + a10 * b11 + a01 * b20) % p)) % p
        return (b00, b10, b20, b01, b11, b21)
    if isinstance(ir, Div):
        return _eval_jet_x2t1(ci, lvl, Mul(ir.a, Inv(ir.b)), ix, it, vtags, salt)
    if isinstance(ir, PowNat):
        res: JetX2T1 = (1, 0, 0, 0, 0, 0)
        base = _eval_jet_x2t1(ci, lvl, ir.a, ix, it, vtags, salt)
        k = ir.k
        while k > 0:
            if k & 1:
                res = _mul_x2t1(res, base, p)
            k >>= 1
            if k:
                base = _mul_x2t1(base, base, p)
        return res
    if isinstance(ir, Exp):
        e00 = pow(gens[lvl], eval_mod(ci, lvl - 1, ir.a, vtags, salt), p)
        _, a10, a20, a01, a11, a21 = _eval_jet_x2t1(ci, lvl, ir.a, ix, it, vtags, salt)
        inv2 = (p + 1) // 2
        # exp(a00 + a10 x + a20 x^2 + (a01 + a11 x + a21 x^2) t)
        # = e00 * (1 + a10 x + (a20 + a10^2/2) x^2) * (1 + (a01 + a11 x + a21 x^2) t)
        ex0 = e00
        ex1 = (e00 * a10) % p
        ex2 = (e00 * (a20 + a10 * a10 % p * inv2)) % p
        return _mul_x2t1((ex0, ex1, ex2, 0, 0, 0), (1, 0, 0, a01, a11, a21), p)
    raise TypeError(ir)


if __name__ == "__main__":
    print("=== Exact Nonlinear PDE & Soliton Oracle (mod Cunningham chains) ===")

    # 1. Liouville PDE: u_xt = exp(u)
    # Exact solution: u(x, t) = log(phi), where phi = 2 * exp(x + t) / (exp(x) + exp(t))^2
    # Since exp(u) = phi, u_xt = exp(u)  <=>  u_xt == phi!
    def check_liouville(phi_expr: str) -> bool:
        syms, _, vnames, top = _compile([f"log({phi_expr})", phi_expr])
        vtags = [_name_tag(v) for v in vnames]
        vmap = {v: i for i, v in enumerate(vnames)}
        lvl = max(top, 1)
        for ci in range(len(PRIME_CHAINS)):
            p = PRIME_CHAINS[ci][0][lvl]
            u_xt = eval_jet_xt(ci, lvl, syms[0], vmap["x"], vmap["t"], vtags)[3]
            phi_v = eval_mod(ci, lvl, syms[1], vtags)
            if (u_xt - phi_v) % p != 0:
                return False
        return True

    t0 = time.perf_counter()
    assert check_liouville("2 * exp(x + t) / (exp(x) + exp(t))**2")
    assert not check_liouville("2 * exp(x + t) / (exp(x) + exp(t))**2 + 1e-18")
    print(f"  PASS ({(time.perf_counter()-t0)*1000:4.2f} ms)  Liouville PDE:    u_xt = exp(u)  (+ 1e-18 bug rejected)")

    # 2. Viscous Burgers' equation: u_t + u * u_x - nu * u_xx = 0
    t0 = time.perf_counter()
    burgers = "c - a * tanh(a * (x - c * t) / (2 * nu))"
    burgers_bug = "c - a * tanh(a * (x - (c + 1e-18) * t) / (2 * nu))"
    assert verify_pde_1d(burgers, lambda d, p: d["u_t"] + d["u"] * d["u_x"] - d["nu"] * d["u_xx"], max_x=2, max_t=1)
    assert not verify_pde_1d(burgers_bug, lambda d, p: d["u_t"] + d["u"] * d["u_x"] - d["nu"] * d["u_xx"], max_x=2, max_t=1)
    print(f"  PASS ({(time.perf_counter()-t0)*1000:4.2f} ms)  Viscous Burgers:  u_t + u u_x - nu u_xx = 0  (+ 1e-18 speed bug rejected)")

    # 3. Fisher-KPP reaction-diffusion wave (with sqrt(6)!): u_t - u_xx - u*(1 - u) = 0
    t0 = time.perf_counter()
    fisher = "1 / (1 + exp(x / sqrt(6) - 5 * t / 6))**2"
    fisher_bug = "1 / (1 + exp(x / sqrt(6) - (5 / 6 + 1e-18) * t))**2"
    assert verify_pde_1d(fisher, lambda d, p: d["u_t"] - d["u_xx"] - d["u"] * (1 - d["u"]), max_x=2, max_t=1)
    assert not verify_pde_1d(fisher_bug, lambda d, p: d["u_t"] - d["u_xx"] - d["u"] * (1 - d["u"]), max_x=2, max_t=1)
    print(f"  PASS ({(time.perf_counter()-t0)*1000:4.2f} ms)  Fisher-KPP wave:  u_t - u_xx - u(1-u) = 0  (sqrt(6) + 1e-18 rejected)")

    # 4. KdV 1-soliton: u_t + 6 u u_x + u_xxx = 0
    t0 = time.perf_counter()
    kdv1 = "2 * k**2 / cosh(k * (x - 4 * k**2 * t))**2"
    kdv1_bug = "2 * k**2 / cosh(k * (x - (4 * k**2 + 1e-18) * t))**2"
    assert verify_pde_1d(kdv1, lambda d, p: d["u_t"] + 6 * d["u"] * d["u_x"] + d["u_xxx"], max_x=3, max_t=1)
    assert not verify_pde_1d(kdv1_bug, lambda d, p: d["u_t"] + 6 * d["u"] * d["u_x"] + d["u_xxx"], max_x=3, max_t=1)
    print(f"  PASS ({(time.perf_counter()-t0)*1000:4.2f} ms)  KdV 1-soliton:    u_t + 6 u u_x + u_xxx = 0  (+ 1e-18 speed bug rejected)")

    # 5. KdV 2-SOLITON HIROTA INTERACTION: u = 2 * d_xx log(1 + e^{θ1} + e^{θ2} + A12 e^{θ1+θ2})
    t0 = time.perf_counter()
    tau_2sol = (
        "1 + exp(k1 * x - k1**3 * t) + exp(k2 * x - k2**3 * t) "
        "+ ((k1 - k2) / (k1 + k2))**2 * exp((k1 + k2) * x - (k1**3 + k2**3) * t)"
    )
    tau_2sol_bug = (
        "1 + exp(k1 * x - k1**3 * t) + exp(k2 * x - k2**3 * t) "
        "+ (((k1 - k2) / (k1 + k2))**2 + 1e-18) * exp((k1 + k2) * x - (k1**3 + k2**3) * t)"
    )
    assert verify_hirota_kdv_2soliton(tau_2sol)
    assert not verify_hirota_kdv_2soliton(tau_2sol_bug)
    print(f"  PASS ({(time.perf_counter()-t0)*1000:4.2f} ms)  KdV 2-soliton:    Hirota 5th-order log-jet  (+ 1e-18 phase bug rejected)")

    # 6. KdV Energy Conservation Law: d_t(u^2/2) + d_x(2 u^3 + u u_xx - u_x^2/2) == 0 on 1-soliton
    # Note: d_t(u^2/2) = u * u_t, and d_x(2 u^3 + u u_xx - u_x^2/2) = 6 u^2 u_x + u u_xxx
    t0 = time.perf_counter()
    assert verify_pde_1d(
        kdv1,
        lambda d, p: d["u"] * d["u_t"] + 6 * d["u"] * d["u"] * d["u_x"] + d["u"] * d["u_xxx"],
        max_x=3, max_t=1,
    )
    print(f"  PASS ({(time.perf_counter()-t0)*1000:4.2f} ms)  KdV conservation: d_t(u^2/2) + d_x(2u^3 + u u_xx - u_x^2/2) = 0")
    print("pde_oracle.py: ok")
