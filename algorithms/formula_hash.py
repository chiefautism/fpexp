#!/usr/bin/env python3
"""
formula_hash.py — O(1) modular algebraic fingerprinting for exp/log expressions.

Uses a Cunningham-style prime chain p_0 | (p_1 - 1) | ... | (p_d - 1) with
generators g_l in (F_{p_l})^* of exact multiplicative order p_{l-1}, turning
exp(...) across nested layers into exact modular homomorphisms, and prime-factor
hashing for log(...) on products/quotients/powers.

Zero external dependencies (pure Python standard library).
"""

from __future__ import annotations

import ast
from decimal import Decimal, InvalidOperation, localcontext
import random
from typing import Dict, Iterable, List, Optional, Set, Tuple


class DiscreteLogBoundaryError(ValueError):
    """Raised on log(A + B), where O(1) F_p hashing hits the discrete-log barrier."""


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


def build_prime_chain(depth: int = 2, base_bits: int = 64, seed: int = 20261213) -> Tuple[List[int], List[int]]:
    """
    Constructs primes [p_0, p_1, ..., p_depth] with p_{l-1} | (p_l - 1)
    and generators [g_1, ..., g_depth] where g_l has order p_{l-1} in F_{p_l}^*.
    """
    rng = random.Random(seed)
    p0 = rng.randrange(1 << (base_bits - 1), 1 << base_bits) | 1
    while not _is_probable_prime(p0):
        p0 += 2

    primes = [p0]
    generators: List[int] = []
    for _ in range(depth):
        p_prev = primes[-1]
        k = 2
        while True:
            cand = k * p_prev + 1
            if _is_probable_prime(cand):
                p_next = cand
                break
            k += 2
        while True:
            h = rng.randrange(2, p_next - 1)
            g = pow(h, (p_next - 1) // p_prev, p_next)
            if g != 1:
                assert pow(g, p_prev, p_next) == 1
                break
        primes.append(p_next)
        generators.append(g)
    return primes, generators


class FormulaHasher:
    """
    O(|AST|) modular algebraic fingerprinter for symbolic formulas containing
    variables, rational operations (+, -, *, /, integer **), exp (nested up to
    `max_exp_depth`), sinh, cosh, tanh, sigmoid, and log on monomials/exponentials.
    """

    def __init__(self, max_exp_depth: int = 3, base_bits: int = 64, seed: int = 20261213):
        self.max_exp_depth = max_exp_depth
        self.primes, self.generators = build_prime_chain(max_exp_depth, base_bits, seed)
        self._seed = seed
        self._var_cache: Dict[Tuple[str, int], int] = {}
        self._log_var_cache: Dict[Tuple[str, int], int] = {}
        self._prime_log_cache: Dict[Tuple[int, int], int] = {}

    def _var_residue(self, name: str, level: int) -> int:
        key = (name, level)
        if key not in self._var_cache:
            h = random.Random(f"var:{self._seed}:{level}:{name}").randrange(2, self.primes[level] - 1)
            self._var_cache[key] = h
        return self._var_cache[key]

    def _var_log_residue(self, name: str, level: int) -> int:
        key = (name, level)
        if key not in self._log_var_cache:
            h = random.Random(f"logvar:{self._seed}:{level}:{name}").randrange(2, self.primes[level] - 1)
            self._log_var_cache[key] = h
        return self._log_var_cache[key]

    def _prime_log(self, q: int, level: int) -> int:
        key = (q, level)
        if key not in self._prime_log_cache:
            self._prime_log_cache[key] = random.Random(f"plog:{self._seed}:{level}:{q}").randrange(
                1, self.primes[level]
            )
        return self._prime_log_cache[key]

    def _int_log(self, n: int, level: int) -> int:
        if n <= 0:
            raise ValueError("log requires positive integer constant")
        mod_p = self.primes[level]
        acc, d = 0, 2
        while d * d <= n:
            while n % d == 0:
                acc = (acc + self._prime_log(d, level)) % mod_p
                n //= d
            d += 1 if d == 2 else 2
        if n > 1:
            acc = (acc + self._prime_log(n, level)) % mod_p
        return acc

    def _eval_log(self, node: ast.AST, level: int) -> int:
        mod_p = self.primes[level]
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return self._int_log(node.value, level)
        if isinstance(node, ast.Name):
            return self._var_log_residue(node.id, level)
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Mult):
                return (self._eval_log(node.left, level) + self._eval_log(node.right, level)) % mod_p
            if isinstance(node.op, ast.Div):
                return (self._eval_log(node.left, level) - self._eval_log(node.right, level)) % mod_p
            if isinstance(node.op, ast.Pow) and isinstance(node.right, ast.Constant) and isinstance(node.right.value, int):
                return (node.right.value * self._eval_log(node.left, level)) % mod_p
            if isinstance(node.op, (ast.Add, ast.Sub)):
                raise DiscreteLogBoundaryError("log(A +/- B) requires polynomial factoring before O(1) modular hashing")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "exp":
                return self._eval(node.args[0], level)
            if node.func.id in ("sinh", "cosh", "tanh", "sigmoid"):
                raise DiscreteLogBoundaryError(f"log({node.func.id}(...)) requires AD or factoring")
        raise ValueError(f"Unsupported AST inside log(): {ast.dump(node)}")

    def _extract_linear_logs(self, node: ast.AST) -> Tuple[List[Tuple[ast.AST, int]], Optional[ast.AST]]:
        """
        Splits an exponent AST into `(log_factors, remainder)` such that
            node == sum(k * log(expr) for expr, k in log_factors) + (remainder or 0)
        with integer multiplicities `k`. Allows exact evaluation of
        `exp(x + 2*log(y) - log(3)) == (y**2 / 3) * exp(x)` and `exp(log(x)) == x`.
        """
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.UAdd):
                return self._extract_linear_logs(node.operand)
            if isinstance(node.op, ast.USub):
                logs, rem = self._extract_linear_logs(node.operand)
                neg_logs = [(e, -k) for e, k in logs]
                neg_rem = ast.UnaryOp(op=ast.USub(), operand=rem) if rem is not None else None
                return neg_logs, neg_rem

        if isinstance(node, ast.BinOp):
            if isinstance(node.op, (ast.Add, ast.Sub)):
                l_logs, l_rem = self._extract_linear_logs(node.left)
                r_logs, r_rem = self._extract_linear_logs(node.right)
                if isinstance(node.op, ast.Sub):
                    r_logs = [(e, -k) for e, k in r_logs]
                    r_rem = ast.UnaryOp(op=ast.USub(), operand=r_rem) if r_rem is not None else None
                if l_rem is None:
                    rem = r_rem
                elif r_rem is None:
                    rem = l_rem
                else:
                    rem = ast.BinOp(left=l_rem, op=ast.Add(), right=r_rem)
                return l_logs + r_logs, rem

            if isinstance(node.op, ast.Mult):
                if isinstance(node.left, ast.Constant) and isinstance(node.left.value, int):
                    k = node.left.value
                    logs, rem = self._extract_linear_logs(node.right)
                    if logs:
                        scaled_logs = [(e, c * k) for e, c in logs]
                        scaled_rem = (
                            ast.BinOp(left=node.left, op=ast.Mult(), right=rem) if rem is not None else None
                        )
                        return scaled_logs, scaled_rem
                if isinstance(node.right, ast.Constant) and isinstance(node.right.value, int):
                    k = node.right.value
                    logs, rem = self._extract_linear_logs(node.left)
                    if logs:
                        scaled_logs = [(e, c * k) for e, c in logs]
                        scaled_rem = (
                            ast.BinOp(left=rem, op=ast.Mult(), right=node.right) if rem is not None else None
                        )
                        return scaled_logs, scaled_rem

        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and len(node.args) == 1:
            if node.func.id in ("log", "ln"):
                return [(node.args[0], 1)], None

        return [], node

    def _eval_exp(self, arg: ast.AST, level: int) -> int:
        if level == 0:
            raise ValueError(f"Expression exceeds max_exp_depth={self.max_exp_depth}")
        mod_p = self.primes[level]
        log_factors, rem = self._extract_linear_logs(arg)
        pref = 1
        for expr_node, mult in log_factors:
            if mult == 0:
                continue
            val = self._eval(expr_node, level)
            if mult > 0:
                pref = (pref * pow(val, mult, mod_p)) % mod_p
            else:
                pref = (pref * pow(pow(val, mod_p - 2, mod_p), -mult, mod_p)) % mod_p
        if rem is None:
            return pref
        u = self._eval(rem, level - 1)
        g = self.generators[level - 1]
        return (pref * pow(g, u, mod_p)) % mod_p

    def _eval(self, node: ast.AST, level: int) -> int:
        mod_p = self.primes[level]
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return node.value % mod_p
        if isinstance(node, ast.Name):
            return self._var_residue(node.id, level)
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.USub):
                return (-self._eval(node.operand, level)) % mod_p
            if isinstance(node.op, ast.UAdd):
                return self._eval(node.operand, level)
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Pow) and isinstance(node.right, ast.Constant) and isinstance(node.right.value, int):
                base = self._eval(node.left, level)
                k = node.right.value
                if k >= 0:
                    return pow(base, k, mod_p)
                return pow(pow(base, mod_p - 2, mod_p), -k, mod_p)
            lv = self._eval(node.left, level)
            rv = self._eval(node.right, level)
            if isinstance(node.op, ast.Add):
                return (lv + rv) % mod_p
            if isinstance(node.op, ast.Sub):
                return (lv - rv) % mod_p
            if isinstance(node.op, ast.Mult):
                return (lv * rv) % mod_p
            if isinstance(node.op, ast.Div):
                return (lv * pow(rv, mod_p - 2, mod_p)) % mod_p

        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and len(node.args) == 1:
            fn = node.func.id
            arg = node.args[0]
            if fn in ("exp", "sinh", "cosh", "tanh", "sigmoid"):
                ep = self._eval_exp(arg, level)
                if fn == "exp":
                    return ep
                em = pow(ep, mod_p - 2, mod_p)
                if fn == "sigmoid":
                    return pow((1 + em) % mod_p, mod_p - 2, mod_p)
                inv2 = pow(2, mod_p - 2, mod_p)
                if fn == "cosh":
                    return ((ep + em) * inv2) % mod_p
                if fn == "sinh":
                    return ((ep - em) * inv2) % mod_p
                if fn == "tanh":
                    return ((ep - em) * pow((ep + em) % mod_p, mod_p - 2, mod_p)) % mod_p
            if fn in ("log", "ln"):
                return self._eval_log(arg, level)
        raise ValueError(f"Unsupported AST construct: {ast.dump(node)}")

    def _exp_depth(self, node: ast.AST) -> int:
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and len(node.args) == 1:
            fn = node.func.id
            if fn in ("exp", "sinh", "cosh", "tanh", "sigmoid"):
                _, rem = self._extract_linear_logs(node.args[0])
                log_depth = max(
                    (self._exp_depth(e) for e, _ in self._extract_linear_logs(node.args[0])[0]),
                    default=0,
                )
                rem_depth = (1 + self._exp_depth(rem)) if rem is not None else 0
                return max(log_depth, rem_depth)
            if fn in ("log", "ln") and isinstance(node.args[0], ast.Call):
                inner_fn = getattr(node.args[0].func, "id", "")
                if inner_fn == "exp":
                    return self._exp_depth(node.args[0].args[0])
        return max((self._exp_depth(ch) for ch in ast.iter_child_nodes(node)), default=0)

    def _collect_vars(self, node: ast.AST) -> Set[str]:
        out: Set[str] = set()
        for n in ast.walk(node):
            if isinstance(n, ast.Name):
                out.add(n.id)
        # Exclude function call names (exp, log, sinh, ...)
        for n in ast.walk(node):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
                out.discard(n.func.id)
        return out

    def _eval_exp_dual(self, arg: ast.AST, diff_var: str, level: int) -> Tuple[int, int]:
        """Exact forward-mode AD of exp(arg) at `level`: returns (val mod p_l, dval mod p_l)."""
        if level == 0:
            raise ValueError(f"Expression exceeds max_exp_depth={self.max_exp_depth}")
        mod_p = self.primes[level]
        log_factors, rem = self._extract_linear_logs(arg)
        val = 1
        dval = 0
        for expr_node, mult in log_factors:
            if mult == 0:
                continue
            fv, dfv = self._eval_dual(expr_node, diff_var, level)
            if fv is None:
                raise DiscreteLogBoundaryError("Cannot differentiate non-linear log(A +/- B) inside exp()")
            if mult > 0:
                p_val = pow(fv, mult, mod_p)
                dp_val = (mult * pow(fv, mult - 1, mod_p) * dfv) % mod_p
            else:
                inv_fv = pow(fv, mod_p - 2, mod_p)
                p_val = pow(inv_fv, -mult, mod_p)
                dp_val = ((mult % mod_p) * pow(inv_fv, -mult + 1, mod_p) * dfv) % mod_p
            dval = (dval * p_val + val * dp_val) % mod_p
            val = (val * p_val) % mod_p
        if rem is None:
            return val, dval
        u = self._eval(rem, level - 1)
        g = self.generators[level - 1]
        e_rem = pow(g, u, mod_p)
        _, du = self._eval_dual(rem, diff_var, level)
        de_rem = (e_rem * du) % mod_p
        new_dval = (dval * e_rem + val * de_rem) % mod_p
        new_val = (val * e_rem) % mod_p
        return new_val, new_dval

    def _eval_dual(self, node: ast.AST, diff_var: str, level: int) -> Tuple[Optional[int], int]:
        """
        Forward-mode automatic differentiation modulo `primes[level]`.
        Returns `(val_or_None, dval_mod_p)`.
        For `log(A + B)`, `d/dx log(A + B) = (A' + B') / (A + B)` needs NO discrete log,
        so `val` may be `None` while `dval` is exact in F_{p_level}.
        """
        mod_p = self.primes[level]
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return node.value % mod_p, 0
        if isinstance(node, ast.Name):
            return self._var_residue(node.id, level), (1 if node.id == diff_var else 0)
        if isinstance(node, ast.UnaryOp):
            va, da = self._eval_dual(node.operand, diff_var, level)
            if isinstance(node.op, ast.UAdd):
                return va, da
            if isinstance(node.op, ast.USub):
                return (None if va is None else (-va) % mod_p), (-da) % mod_p
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Pow) and isinstance(node.right, ast.Constant) and isinstance(node.right.value, int):
                va, da = self._eval_dual(node.left, diff_var, level)
                k = node.right.value
                if k == 0:
                    return 1, 0
                if k == 1:
                    return va, da
                if va is None:
                    raise DiscreteLogBoundaryError("Cannot raise log(A +/- B) to power != 0, 1 without factoring")
                if k > 0:
                    return pow(va, k, mod_p), (k * pow(va, k - 1, mod_p) * da) % mod_p
                inv_a = pow(va, mod_p - 2, mod_p)
                return pow(inv_a, -k, mod_p), ((k % mod_p) * pow(inv_a, -k + 1, mod_p) * da) % mod_p
            va, da = self._eval_dual(node.left, diff_var, level)
            vb, db = self._eval_dual(node.right, diff_var, level)
            if isinstance(node.op, ast.Add):
                v = None if (va is None or vb is None) else (va + vb) % mod_p
                return v, (da + db) % mod_p
            if isinstance(node.op, ast.Sub):
                v = None if (va is None or vb is None) else (va - vb) % mod_p
                return v, (da - db) % mod_p
            if isinstance(node.op, ast.Mult):
                if va is not None and vb is not None:
                    return (va * vb) % mod_p, (da * vb + va * db) % mod_p
                if va is not None and da == 0:
                    return None, (va * db) % mod_p
                if vb is not None and db == 0:
                    return None, (da * vb) % mod_p
                raise DiscreteLogBoundaryError("Cannot multiply variable-dependent term with log(A +/- B)")
            if isinstance(node.op, ast.Div):
                if vb is None:
                    raise DiscreteLogBoundaryError("Cannot divide by log(A +/- B)")
                inv_b = pow(vb, mod_p - 2, mod_p)
                if va is not None:
                    v = (va * inv_b) % mod_p
                    dv = ((da * vb - va * db) * inv_b % mod_p) * inv_b % mod_p
                    return v, dv
                if db == 0:
                    return None, (da * inv_b) % mod_p
                raise DiscreteLogBoundaryError("Cannot divide log(A +/- B) by variable-dependent term")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and len(node.args) == 1:
            fn = node.func.id
            arg = node.args[0]
            if fn in ("exp", "sinh", "cosh", "tanh", "sigmoid"):
                ep, dep = self._eval_exp_dual(arg, diff_var, level)
                if fn == "exp":
                    return ep, dep
                inv_ep = pow(ep, mod_p - 2, mod_p)
                # d(ep^-1) = -ep^-2 * dep
                em = inv_ep
                dem = (-dep * inv_ep % mod_p) * inv_ep % mod_p
                if fn == "sigmoid":
                    denom = (1 + em) % mod_p
                    inv_d = pow(denom, mod_p - 2, mod_p)
                    return inv_d, (-dem * inv_d % mod_p) * inv_d % mod_p
                inv2 = pow(2, mod_p - 2, mod_p)
                if fn == "cosh":
                    return ((ep + em) * inv2) % mod_p, ((dep + dem) * inv2) % mod_p
                if fn == "sinh":
                    return ((ep - em) * inv2) % mod_p, ((dep - dem) * inv2) % mod_p
                if fn == "tanh":
                    num = (ep - em) % mod_p
                    den = (ep + em) % mod_p
                    dnum = (dep - dem) % mod_p
                    dden = (dep + dem) % mod_p
                    inv_den = pow(den, mod_p - 2, mod_p)
                    return (num * inv_den) % mod_p, ((dnum * den - num * dden) * inv_den % mod_p) * inv_den % mod_p
            if fn in ("log", "ln"):
                va, da = self._eval_dual(arg, diff_var, level)
                if va is None:
                    raise DiscreteLogBoundaryError("Cannot differentiate nested log(A + log(B + C))")
                d_log = (da * pow(va, mod_p - 2, mod_p)) % mod_p
                try:
                    v_log: Optional[int] = self._eval_log(arg, level)
                except DiscreteLogBoundaryError:
                    v_log = None
                return v_log, d_log
        raise ValueError(f"Unsupported AST construct: {ast.dump(node)}")

    def _eval_decimal(self, node: ast.AST, env: Dict[str, Decimal]) -> Decimal:
        """High-precision Decimal evaluator used solely to pin the constant of integration."""
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return Decimal(node.value)
        if isinstance(node, ast.Name):
            return env[node.id]
        if isinstance(node, ast.UnaryOp):
            v = self._eval_decimal(node.operand, env)
            if isinstance(node.op, ast.USub):
                return -v
            if isinstance(node.op, ast.UAdd):
                return v
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Pow) and isinstance(node.right, ast.Constant) and isinstance(node.right.value, int):
                return self._eval_decimal(node.left, env) ** node.right.value
            lv = self._eval_decimal(node.left, env)
            rv = self._eval_decimal(node.right, env)
            if isinstance(node.op, ast.Add):
                return lv + rv
            if isinstance(node.op, ast.Sub):
                return lv - rv
            if isinstance(node.op, ast.Mult):
                return lv * rv
            if isinstance(node.op, ast.Div):
                return lv / rv
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and len(node.args) == 1:
            fn = node.func.id
            v = self._eval_decimal(node.args[0], env)
            if fn == "exp":
                return v.exp()
            if fn in ("log", "ln"):
                if v <= 0:
                    raise ValueError("log domain")
                return v.ln()
            if fn == "sigmoid":
                return Decimal(1) / (Decimal(1) + (-v).exp())
            if fn == "sinh":
                return (v.exp() - (-v).exp()) / Decimal(2)
            if fn == "cosh":
                return (v.exp() + (-v).exp()) / Decimal(2)
            if fn == "tanh":
                ep, em = v.exp(), (-v).exp()
                return (ep - em) / (ep + em)
        raise ValueError(f"Unsupported AST construct: {ast.dump(node)}")

    def _same_constant_anchor(self, tree_a: ast.AST, tree_b: ast.AST, var_names: List[str]) -> bool:
        """Checks tree_a(x0) == tree_b(x0) at 60-digit Decimal precision on a valid domain point."""
        rng = random.Random(self._seed ^ 0x5A5A)
        with localcontext() as ctx:
            ctx.prec = 60
            tol = Decimal("1e-45")
            for attempt in range(32):
                if attempt == 0:
                    env = {v: Decimal(0) for v in var_names}
                elif attempt == 1:
                    env = {v: Decimal(2) for v in var_names}
                else:
                    env = {v: Decimal(rng.randint(2, 20)) / Decimal(rng.randint(1, 5)) for v in var_names}
                try:
                    va = self._eval_decimal(tree_a, env)
                    vb = self._eval_decimal(tree_b, env)
                except (ValueError, ZeroDivisionError, InvalidOperation, OverflowError):
                    continue
                return abs(va - vb) <= tol * max(Decimal(1), abs(va), abs(vb))
        raise ValueError("Could not find a real domain anchor point to verify integration constant")

    def grad_fingerprint(self, expr: str, var_names: Optional[List[str]] = None) -> Tuple[int, ...]:
        """Exact O(|AST|) mod-p gradient fingerprint (handles linear log(A + B) without discrete log)."""
        tree = ast.parse(expr, mode="eval").body
        lvl = self._exp_depth(tree)
        if lvl > self.max_exp_depth:
            raise ValueError(f"Formula exp depth {lvl} exceeds max_exp_depth={self.max_exp_depth}")
        names = sorted(self._collect_vars(tree)) if var_names is None else var_names
        return tuple(self._eval_dual(tree, v, self.max_exp_depth)[1] for v in names)

    def fingerprint(self, expr: str) -> Tuple[int, int]:
        """Returns (exp_level, modular_residue) in O(|AST|) evaluated at `max_exp_depth`."""
        tree = ast.parse(expr, mode="eval").body
        lvl = self._exp_depth(tree)
        if lvl > self.max_exp_depth:
            raise ValueError(f"Formula exp depth {lvl} exceeds max_exp_depth={self.max_exp_depth}")
        return (self.max_exp_depth, self._eval(tree, self.max_exp_depth))

    def equivalent(self, expr_a: str, expr_b: str) -> bool:
        """
        Checks algebraic equivalence of two symbolic expressions.
        Uses O(|AST|) modular evaluation directly, and automatically falls back to
        exact mod-p forward-mode AD (dual numbers) + 60-digit anchor constant check
        whenever `log(A +/- B)` hits the discrete-log barrier.
        """
        try:
            return self.fingerprint(expr_a) == self.fingerprint(expr_b)
        except DiscreteLogBoundaryError:
            tree_a = ast.parse(expr_a, mode="eval").body
            tree_b = ast.parse(expr_b, mode="eval").body
            lvl = max(self._exp_depth(tree_a), self._exp_depth(tree_b))
            if lvl > self.max_exp_depth:
                raise ValueError(f"Formula exp depth {lvl} exceeds max_exp_depth={self.max_exp_depth}")
            var_names = sorted(self._collect_vars(tree_a) | self._collect_vars(tree_b))
            for v in var_names:
                _, da = self._eval_dual(tree_a, v, self.max_exp_depth)
                _, db = self._eval_dual(tree_b, v, self.max_exp_depth)
                if da != db:
                    return False
            return self._same_constant_anchor(tree_a, tree_b, var_names)

    def deduplicate(self, expressions: Iterable[str]) -> List[str]:
        """Deduplicates an iterable of formulas in O(1) hash-table time per formula."""
        seen = set()
        unique: List[str] = []
        for expr in expressions:
            fp = self.fingerprint(expr)
            if fp not in seen:
                seen.add(fp)
                unique.append(expr)
        return unique


if __name__ == "__main__":
    h = FormulaHasher(max_exp_depth=3)
    assert h.equivalent(
        "log(6 * x**2 / y) + sigmoid(x - y) + cosh(3*x)**2 - sinh(3*x)**2",
        "log(2) + log(3) + 2*log(x) - log(y) + exp(x + 5)/(exp(x + 5) + exp(y + 5)) + 1",
    )
    assert h.equivalent("exp((exp(2*x) - 1) / (exp(x) - 1))", "exp(exp(x) + 1)")
    assert h.equivalent("exp(exp((exp(2*x) - 1)/(exp(x) - 1)) - 1)", "exp(exp(exp(x) + 1) - 1)")
    assert h.equivalent("exp(log(x))", "x")
    assert h.equivalent("exp(log(2))", "2")
    assert h.equivalent("exp(x + log(2))", "2 * exp(x)")
    assert h.equivalent("exp(2*(x + log(3)) - log(y))", "9 * exp(2*x) / y")
    assert h.equivalent("exp(log(1 + exp(x)))", "1 + exp(x)")
    assert h.equivalent("sigmoid(x + log(2))", "2*exp(x) / (2*exp(x) + 1)")
    assert h.equivalent("exp(exp(x)) - exp(exp(x))", "0")
    assert h.equivalent("log(1 + exp(x))", "x + log(1 + exp(-x))")
    assert not h.equivalent("log(1 + exp(x))", "x + log(1 + exp(-x)) + 1")
    assert h.equivalent("log(exp(x) + exp(y))", "x + log(1 + exp(y - x))")
    assert h.equivalent("log(exp(x) / (exp(x) + exp(y)))", "x - log(exp(x) + exp(y))")
    assert h.equivalent("log(x**2 - 1)", "log(x - 1) + log(x + 1)")
    assert h.equivalent("-log(sigmoid(x))", "log(1 + exp(-x))")
    assert not h.equivalent("exp(x) + exp(y)", "exp(x + y)")
    assert not h.equivalent("exp(x + log(2))", "3 * exp(x)")
    print("formula_hash.py: all self-tests passed.")
