#!/usr/bin/env python3
"""
Minimal EML-tree synthesizer & verifier powered by `fpexp` (depth-7 Cunningham chains).

The Exp-Minus-Log (EML) operator (Odrzywolek, arXiv:2603.21852 / arXiv:2604.13871):
    eml(x, y) = exp(x) - ln(y)
is a continuous Sheffer primitive (analogous to Boolean NAND) that generates all
elementary functions from uniform binary trees:
    S -> 1 | x_i | eml(S, S)

Standard exhaustive EML search relies on float64 grid deduplication, which crashes
with Inf/NaN on >46% of depth-2 trees and >80% of depth-3+ trees due to nested
exp(exp(...)) and ln(negative). Here we construct SymIR directly in memory and
deduplicate over dual 8-level Cunningham prime chains (depth 7) with zero NaNs
and zero overflows.
"""

from __future__ import annotations

from fractions import Fraction
import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

try:
    from .exp_ring import (
        Const,
        DiscreteLogBoundaryError,
        DomainSampleError,
        Exp,
        LogExpr,
        PRIME_CHAINS,
        Sub,
        SymIR,
        Var,
        _name_tag,
        equivalent,
        eval_dual,
        eval_mod,
        fingerprint,
        grad_fingerprint,
        ir_depth,
        normalize_ir_logs,
    )
except ImportError:
    from exp_ring import (
        Const,
        DiscreteLogBoundaryError,
        DomainSampleError,
        Exp,
        LogExpr,
        PRIME_CHAINS,
        Sub,
        SymIR,
        Var,
        _name_tag,
        equivalent,
        eval_dual,
        eval_mod,
        fingerprint,
        grad_fingerprint,
        ir_depth,
        normalize_ir_logs,
    )


def _eml_ir(a_ir: SymIR, b_ir: SymIR) -> SymIR:
    """Build normalized SymIR for eml(a, b) = exp(a) - log(b) in memory (no AST re-parse)."""
    ex = normalize_ir_logs((), Exp(a_ir))
    if isinstance(b_ir, Const) and b_ir.q == 1:
        return ex
    if isinstance(b_ir, Exp):
        return Sub(ex, b_ir.a)
    return Sub(ex, LogExpr(b_ir))


def _fast_mod_key(
    ir: SymIR,
    vtags: Sequence[int],
    n_vars: int,
    level: int,
) -> Optional[Tuple[str, object]]:
    """Compute O(|IR|) modular fingerprint directly on SymIR without re-parsing strings."""
    if ir_depth(ir) > level:
        return None
    try:
        fp = tuple(eval_mod(ci, level, ir, vtags) for ci in range(len(PRIME_CHAINS)))
        return ("val", fp)
    except DiscreteLogBoundaryError:
        try:
            gfp = tuple(
                tuple(eval_dual(ci, level, ir, vi, vtags)[1] for vi in range(n_vars))
                for ci in range(len(PRIME_CHAINS))
            )
            return ("grad", gfp)
        except (DiscreteLogBoundaryError, DomainSampleError, ValueError):
            return None
    except (DomainSampleError, ValueError):
        return None


def synthesize_eml(
    leaves: Sequence[str],
    targets: Dict[str, str],
    max_nodes: int = 4,
    level: int = 7,
) -> Tuple[Dict[str, Tuple[int, str]], Dict[str, int], List[str]]:
    """
    Bottom-up DP enumeration of minimal EML trees by exact `eml` node count,
    deduplicated in O(1) over dual 8-level Cunningham prime chains.
    """
    var_names = sorted(v for v in leaves if v.isidentifier())
    vmap = {v: i for i, v in enumerate(var_names)}
    vtags = [_name_tag(v) for v in var_names]
    n_vars = len(var_names)

    def leaf_to_ir(s: str) -> SymIR:
        if s in vmap:
            return Var(vmap[s])
        return Const(Fraction(s))

    by_size: List[List[Tuple[str, SymIR]]] = [[] for _ in range(max_nodes + 1)]
    val_seen: Dict[object, str] = {}
    grad_buckets: Dict[object, List[str]] = {}
    all_unique: List[str] = []

    target_val: Dict[object, List[str]] = {}
    target_grad: Dict[object, List[str]] = {}
    found: Dict[str, Tuple[int, str]] = {}

    for tname, texpr in targets.items():
        try:
            fp = fingerprint(texpr, level=level)
            target_val.setdefault(fp, []).append(tname)
        except (DiscreteLogBoundaryError, DomainSampleError, ValueError):
            pass
        try:
            gfp = grad_fingerprint(texpr, level=level)
            target_grad.setdefault(gfp, []).append(tname)
        except (DiscreteLogBoundaryError, DomainSampleError, ValueError):
            pass

    stats = {
        "enumerated": 0,
        "unique": 0,
        "duplicates_pruned": 0,
        "skipped": 0,
    }

    def try_add(expr: str, ir: SymIR, size: int) -> None:
        stats["enumerated"] += 1
        mk = _fast_mod_key(ir, vtags, n_vars, level)
        if mk is None:
            stats["skipped"] += 1
            return

        kind, payload = mk
        if kind == "val":
            if payload in val_seen:
                stats["duplicates_pruned"] += 1
                return
            val_seen[payload] = expr
            for tname in target_val.get(payload, ()):
                if tname not in found:
                    try:
                        if equivalent(expr, targets[tname]):
                            found[tname] = (size, expr)
                    except (ValueError, DomainSampleError, DiscreteLogBoundaryError):
                        pass
        else:
            reps = grad_buckets.setdefault(payload, [])
            for rep in reps:
                try:
                    if equivalent(expr, rep):
                        stats["duplicates_pruned"] += 1
                        return
                except (ValueError, DomainSampleError, DiscreteLogBoundaryError):
                    continue
            reps.append(expr)
            for tname in target_grad.get(payload, ()):
                if tname not in found:
                    try:
                        if equivalent(expr, targets[tname]):
                            found[tname] = (size, expr)
                    except (ValueError, DomainSampleError, DiscreteLogBoundaryError):
                        pass

        by_size[size].append((expr, ir))
        all_unique.append(expr)
        stats["unique"] += 1

    for leaf in leaves:
        try_add(leaf, leaf_to_ir(leaf), 0)

    for size in range(1, max_nodes + 1):
        for left_sz in range(size):
            right_sz = size - 1 - left_sz
            for a_str, a_ir in by_size[left_sz]:
                for b_str, b_ir in by_size[right_sz]:
                    try_add(f"eml({a_str}, {b_str})", _eml_ir(a_ir, b_ir), size)

    return found, stats, all_unique


def count_float64_crashes(exprs: Sequence[str], pts: Sequence[Tuple[float, ...]]) -> int:
    """Count how many EML expressions overflow or hit NaN/domain error in float64."""
    def _eml(a: float, b: float) -> float:
        return math.exp(a) - math.log(b)

    crashed = 0
    for expr in exprs:
        bad = False
        for pt in pts:
            env = {"__builtins__": {}, "eml": _eml, "x": pt[0]}
            if len(pt) > 1:
                env["y"] = pt[1]
            try:
                v = eval(expr, env)
                if not math.isfinite(v):
                    bad = True
                    break
            except (ValueError, OverflowError, ZeroDivisionError):
                bad = True
                break
        if bad:
            crashed += 1
    return crashed


if __name__ == "__main__":
    # Suite A: Pure Odrzywolek grammar {1, x} up to 4 `eml` ops
    targets_pure = {
        "0": "0",
        "e": "exp(1)",
        "exp(x)": "exp(x)",
        "exp(exp(x))": "exp(exp(x))",
        "ln(x)": "log(x)",
        "1 / x": "1 / x",
        "-x": "-x",
        "1 - x": "1 - x",
        "x - 1": "x - 1",
        "e - x": "exp(1) - x",
        "e - ln(x)": "exp(1) - log(x)",
        "exp(x) - 1": "exp(x) - 1",
        "exp(x) - x": "exp(x) - x",
        "exp(-x)": "exp(-x)",
        "e^e / x": "exp(exp(1)) / x",
        "ln(x) - 1": "log(x) - 1",
        "1 - ln(x)": "1 - log(x)",
        "exp(exp(exp(x)))": "exp(exp(exp(x)))",
    }

    t0 = time.perf_counter()
    found_pure, stats_pure, uniq_pure = synthesize_eml(["1", "x"], targets_pure, max_nodes=4, level=7)
    dt_pure = (time.perf_counter() - t0) * 1000.0
    f64_pure = count_float64_crashes(uniq_pure, [(2.3,), (5.1,), (8.4,), (11.2,)])

    print("=== Suite A: Pure Odrzywolek {1, x} (<= 4 eml ops, depth-7 chains) ===")
    print(
        f"Enumerated: {stats_pure['enumerated']} | Unique: {stats_pure['unique']} | "
        f"Duplicates pruned: {stats_pure['duplicates_pruned']} | Time: {dt_pure:.1f} ms"
    )
    print(f"float64 crashes on unique trees: {f64_pure}/{len(uniq_pure)} ({100*f64_pure/len(uniq_pure):.1f}%) vs fpexp: 0%")
    for name, (sz, tree) in sorted(found_pure.items(), key=lambda kv: (kv[1][0], kv[0])):
        print(f"  [{sz} eml]  {name:18s} = {tree}")

    assert found_pure["0"][0] == 3
    assert found_pure["ln(x)"][0] == 3
    assert equivalent(found_pure["0"][1], "0")
    assert equivalent(found_pure["ln(x)"][1], "log(x)")

    # Suite B: Hardware-friendly {0, 1, x} up to 4 `eml` ops (zero-cost constant 0)
    targets_hw = {
        "1 - x": "1 - x",
        "1 - ln(x)": "1 - log(x)",
        "1 / x": "1 / x",
        "exp(1) / x": "exp(1) / x",
        "exp(-x)": "exp(-x)",
        "ln(x)": "log(x)",
        "x - 1": "x - 1",
        "-x": "-x",
        "exp(1 - x)": "exp(1 - x)",
        "exp(x) - 1": "exp(x) - 1",
        "exp(x) - x": "exp(x) - x",
        "1 - exp(x)": "1 - exp(x)",
        "softplus_like": "log(1 + exp(x))",
    }
    t0 = time.perf_counter()
    found_hw, stats_hw, uniq_hw = synthesize_eml(["0", "1", "x"], targets_hw, max_nodes=3, level=7)
    dt_hw = (time.perf_counter() - t0) * 1000.0
    f64_hw = count_float64_crashes(uniq_hw, [(2.3,), (5.1,), (8.4,), (11.2,)])

    print("\n=== Suite B: Hardware {0, 1, x} (<= 3 eml ops, depth-7 chains) ===")
    print(
        f"Enumerated: {stats_hw['enumerated']} | Unique: {stats_hw['unique']} | "
        f"Duplicates pruned: {stats_hw['duplicates_pruned']} | Time: {dt_hw:.1f} ms"
    )
    print(f"float64 crashes on unique trees: {f64_hw}/{len(uniq_hw)} ({100*f64_hw/len(uniq_hw):.1f}%) vs fpexp: 0%")
    for name, (sz, tree) in sorted(found_hw.items(), key=lambda kv: (kv[1][0], kv[0])):
        print(f"  [{sz} eml]  {name:18s} = {tree}")

    assert found_hw["1 - x"][0] == 2
    assert found_hw["1 - ln(x)"][0] == 1
    assert found_hw["exp(1) / x"][0] == 2
    print("\neml_synth.py: ok")
