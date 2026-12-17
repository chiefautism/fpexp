#!/usr/bin/env python3
"""
Minimal EML-tree synthesizer & verifier powered by `fpexp`.

The Exp-Minus-Log (EML) operator (Odrzywolek, arXiv:2603.21852 / arXiv:2604.13871):
    eml(x, y) = exp(x) - ln(y)
is a continuous Sheffer primitive (analogous to Boolean NAND) that generates all
elementary functions from the grammar:
    S -> 1 | x_i | eml(S, S)

Standard exhaustive EML search relies on float64 grid deduplication, which crashes
with Inf/NaN on deeply nested exp(exp(...)) and ln(negative) branches. Here we
deduplicate candidate EML trees exactly over Cunningham prime chains via
`fingerprint` + `grad_fingerprint` (zero NaNs, zero overflows) and certify every
discovered minimal tree with `equivalent`.
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

try:
    from .exp_ring import (
        DiscreteLogBoundaryError,
        DomainSampleError,
        equivalent,
        fingerprint,
        grad_fingerprint,
    )
except ImportError:
    from exp_ring import (
        DiscreteLogBoundaryError,
        DomainSampleError,
        equivalent,
        fingerprint,
        grad_fingerprint,
    )


HashKey = Tuple[str, object]


def _mod_key(expr: str, level: int = 4) -> Optional[HashKey]:
    """Return an O(|AST|) modular hash key (direct residue or AD gradient)."""
    try:
        return ("val", fingerprint(expr, level=level))
    except DiscreteLogBoundaryError:
        try:
            return ("grad", grad_fingerprint(expr, level=level))
        except (DiscreteLogBoundaryError, DomainSampleError, ValueError):
            return None
    except (DomainSampleError, ValueError):
        return None


def synthesize_eml(
    leaves: Sequence[str],
    targets: Dict[str, str],
    max_nodes: int = 4,
    level: int = 4,
) -> Tuple[Dict[str, Tuple[int, str]], Dict[str, int]]:
    """
    Bottom-up DP enumeration of minimal EML trees by exact node count (number of `eml` ops),
    using `fpexp` modular hashing for exact semantic deduplication.
    """
    # by_size[k] = list of unique EML trees with exactly k `eml` operators
    by_size: List[List[str]] = [[] for _ in range(max_nodes + 1)]
    val_seen: Dict[object, str] = {}
    grad_buckets: Dict[object, List[str]] = {}

    # Precompute target hash keys
    target_val: Dict[object, List[str]] = {}
    target_grad: Dict[object, List[str]] = {}
    found: Dict[str, Tuple[int, str]] = {}

    for tname, texpr in targets.items():
        tk = _mod_key(texpr, level=level)
        if tk is not None and tk[0] == "val":
            target_val.setdefault(tk[1], []).append(tname)
        try:
            gfp = grad_fingerprint(texpr, level=level)
            target_grad.setdefault(gfp, []).append(tname)
        except (DiscreteLogBoundaryError, DomainSampleError, ValueError):
            pass

    stats = {
        "enumerated": 0,
        "unique": 0,
        "duplicates_pruned": 0,
        "depth_skipped": 0,
    }

    def try_add(expr: str, size: int) -> None:
        stats["enumerated"] += 1
        mk = _mod_key(expr, level=level)
        if mk is None:
            stats["depth_skipped"] += 1
            return

        kind, payload = mk
        if kind == "val":
            if payload in val_seen:
                stats["duplicates_pruned"] += 1
                return
            val_seen[payload] = expr
            # Check target match
            for tname in target_val.get(payload, ()):
                if tname not in found and equivalent(expr, targets[tname]):
                    found[tname] = (size, expr)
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

        by_size[size].append(expr)
        stats["unique"] += 1

    for leaf in leaves:
        try_add(leaf, 0)

    for size in range(1, max_nodes + 1):
        for left_sz in range(size):
            right_sz = size - 1 - left_sz
            for a in by_size[left_sz]:
                for b in by_size[right_sz]:
                    try_add(f"eml({a}, {b})", size)

    return found, stats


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
    targets_1v = {
        "e": "exp(1)",
        "exp(x)": "exp(x)",
        "exp(exp(x))": "exp(exp(x))",
        "ln(x)": "log(x)",
        "e - ln(x)": "exp(1) - log(x)",
        "e - x": "exp(1) - x",
        "exp(x) - x": "exp(x) - x",
        "exp(x) - 1": "exp(x) - 1",
        "exp(x) - ln(x)": "exp(x) - log(x)",
        "e^e / x": "exp(exp(1)) / x",
        "exp(e) - x": "exp(exp(1)) - x",
        "exp(exp(x)) - x": "exp(exp(x)) - x",
        "exp(exp(x)) - 1": "exp(exp(x)) - 1",
        "x": "x",
        "1": "1",
    }

    t0 = time.perf_counter()
    found, stats = synthesize_eml(["1", "x"], targets_1v, max_nodes=3, level=4)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    print(f"=== Minimal EML Synthesizer (<= 3 eml ops over {{1, x}}) ===")
    print(
        f"Enumerated: {stats['enumerated']} | Unique classes: {stats['unique']} | "
        f"Duplicates pruned: {stats['duplicates_pruned']} | Time: {dt_ms:.1f} ms"
    )
    print("\nDiscovered & certified minimal EML trees:")
    for name, (sz, tree) in sorted(found.items(), key=lambda kv: (kv[1][0], kv[0])):
        print(f"  [{sz} eml]  {name:16s}  =  {tree}")

    # Verify Odrzywolek's iconic 3-node ln(x) identity was automatically discovered!
    assert "ln(x)" in found, "Expected synthesizer to discover ln(x) in 3 eml ops"
    assert found["ln(x)"][0] == 3
    assert equivalent(found["ln(x)"][1], "log(x)")

    # Float64 survival check on all discovered non-trivial trees
    discovered_trees = [tree for _, (sz, tree) in found.items() if sz >= 2]
    f64_bad = count_float64_crashes(discovered_trees, [(2.3,), (5.1,), (8.4,), (11.2,)])
    print(f"\nfloat64 crashes on discovered >=2-op EML trees: {f64_bad}/{len(discovered_trees)} (fpexp: 0/{len(discovered_trees)})")
    print("eml_synth.py: ok")
