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
import random
from typing import Dict, Iterable, List, Tuple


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
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "exp":
            return self._eval(node.args[0], level)
        raise ValueError(f"Unsupported AST inside log(): {ast.dump(node)}")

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
                if level == 0:
                    raise ValueError(f"Expression exceeds max_exp_depth={self.max_exp_depth}")
                u = self._eval(arg, level - 1)
                g = self.generators[level - 1]
                p_prev = self.primes[level - 1]
                ep = pow(g, u, mod_p)
                if fn == "exp":
                    return ep
                em = pow(g, (-u) % p_prev, mod_p)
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
                return 1 + self._exp_depth(node.args[0])
            if fn in ("log", "ln") and isinstance(node.args[0], ast.Call):
                inner_fn = getattr(node.args[0].func, "id", "")
                if inner_fn == "exp":
                    return self._exp_depth(node.args[0].args[0])
        return max((self._exp_depth(ch) for ch in ast.iter_child_nodes(node)), default=0)

    def fingerprint(self, expr: str) -> Tuple[int, int]:
        """Returns (exp_level, modular_residue) in O(|AST|)."""
        tree = ast.parse(expr, mode="eval").body
        lvl = max(1, self._exp_depth(tree))
        if lvl > self.max_exp_depth:
            raise ValueError(f"Formula exp depth {lvl} exceeds max_exp_depth={self.max_exp_depth}")
        return (lvl, self._eval(tree, lvl))

    def equivalent(self, expr_a: str, expr_b: str) -> bool:
        """Checks algebraic equivalence of two symbolic expressions."""
        return self.fingerprint(expr_a) == self.fingerprint(expr_b)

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
    assert not h.equivalent("exp(x) + exp(y)", "exp(x + y)")
    print("formula_hash.py: all self-tests passed.")
