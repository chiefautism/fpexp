#!/usr/bin/env python3
"""
Lossless Transformer Architecture Superoptimizer & Weight-Laundering Detector.

Demonstrates three zero-retraining verification workflows powered by `fpexp`:
  1. FlashNorm / Pre-LN -> Pre-RMSNorm Weight Folding:
     Proves exact algebraic equivalence when folding LayerNorm scale/bias into
     downstream linear projections (and catches 1e-18 folding bugs).
  2. Weight-Laundering Detector (Gauge-Invariant Model Fingerprinting):
     Launders a 2-layer causal Softmax Transformer via random GL(d) Q/K gauge
     transforms and V/O re-factorization. Raw weight cosine similarity and SHA-256
     break completely, while `fpexp` certifies exact functional equivalence in ~25 ms
     and still catches a 2^-60 tampering perturbation.
  3. Candidate Rewrite Superoptimizer:
     Filters candidate architecture/activation rewrites by exact mod-p equivalence
     and selects the lowest-FLOPs provably lossless implementation.
"""

from __future__ import annotations

from fractions import Fraction
import hashlib
import math
import time
from typing import Callable, List, Sequence, Tuple

try:
    from .exp_ring import equivalent
    from .fx_verifier import SymScalar, SymTensor, verify_callable
    from .softmax_verifier import AttentionLayer, verify_multilayer_softmax
except ImportError:
    from exp_ring import equivalent
    from fx_verifier import SymScalar, SymTensor, verify_callable
    from softmax_verifier import AttentionLayer, verify_multilayer_softmax


def _mat_mul_q(A: Sequence[Sequence[Fraction]], B: Sequence[Sequence[Fraction]]) -> List[List[Fraction]]:
    m, k, n = len(A), len(A[0]), len(B[0])
    return [[sum(A[i][t] * B[t][j] for t in range(k)) for j in range(n)] for i in range(m)]


def _mat_T(A: Sequence[Sequence[Fraction]]) -> List[List[Fraction]]:
    return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]


def _flat_cosine(mats_a: Sequence[Sequence[Sequence[Fraction]]], mats_b: Sequence[Sequence[Sequence[Fraction]]]) -> float:
    va = [float(x) for M in mats_a for row in M for x in row]
    vb = [float(x) for M in mats_b for row in M for x in row]
    dot = sum(a * b for a, b in zip(va, vb))
    na = math.sqrt(sum(a * a for a in va))
    nb = math.sqrt(sum(b * b for b in vb))
    return dot / (na * nb) if na and nb else 0.0


def _weight_sha256(mats: Sequence[Sequence[Sequence[Fraction]]]) -> str:
    h = hashlib.sha256()
    for M in mats:
        for row in M:
            for x in row:
                h.update(f"{x.numerator}/{x.denominator},".encode())
    return h.hexdigest()[:12]


def demo_flashnorm_folding() -> None:
    """1. Prove lossless Pre-LN -> Pre-RMSNorm + folded Linear projection."""
    # Fixed concrete linear projection W (4x2), scale w (4,), bias b (4,), out bias c (2,)
    w = [Fraction(3, 2), Fraction(1, 2), Fraction(5, 4), Fraction(3, 4)]
    b = [Fraction(1, 4), Fraction(-1, 2), Fraction(3, 8), Fraction(1, 8)]
    W = [
        [Fraction(1, 2), Fraction(-1, 4)],
        [Fraction(3, 4), Fraction(1, 2)],
        [Fraction(-1, 2), Fraction(1, 1)],
        [Fraction(1, 4), Fraction(-3, 4)],
    ]
    c = [Fraction(1, 5), Fraction(-2, 5)]

    # Reference: y = LayerNorm(x; w, b) @ W + c
    def pre_ln_block(x: SymTensor) -> SymTensor:
        mu = x.mean()
        xc = x - mu
        var = (xc ** 2).mean()
        ln_out = (xc / (var + 1e-5).sqrt()) * SymTensor(w) + SymTensor(b)
        # 1x4 @ 4x2
        out = [
            sum((ln_out[i] * W[i][j] for i in range(4)), SymScalar("0")) + c[j]
            for j in range(2)
        ]
        return SymTensor(out)

    # Folded: absorb `w` into W_folded[i][j] = w[i] * W[i][j] and `b @ W` into c_folded!
    # Now normalization is pure RMSNorm on zero-mean `xc` (zero elementwise mul/add after rsqrt!).
    W_folded = [[w[i] * W[i][j] for j in range(2)] for i in range(4)]
    c_folded = [c[j] + sum(b[i] * W[i][j] for i in range(4)) for j in range(2)]

    def folded_rmsnorm_block(x: SymTensor) -> SymTensor:
        xc = x - x.mean()
        rms_out = xc * ((xc ** 2).mean() + 1e-5).rsqrt()
        out = [
            sum((rms_out[i] * W_folded[i][j] for i in range(4)), SymScalar("0")) + c_folded[j]
            for j in range(2)
        ]
        return SymTensor(out)

    def buggy_folded_block(x: SymTensor) -> SymTensor:
        xc = x - x.mean()
        rms_out = xc * ((xc ** 2).mean() + 1e-5).rsqrt()
        out = [
            sum((rms_out[i] * W_folded[i][j] for i in range(4)), SymScalar("0")) + c_folded[j] + 1e-18
            for j in range(2)
        ]
        return SymTensor(out)

    rep_ok = verify_callable(pre_ln_block, folded_rmsnorm_block, {"x": (4,)})
    rep_bug = verify_callable(pre_ln_block, buggy_folded_block, {"x": (4,)})
    assert rep_ok.equivalent and not rep_bug.equivalent
    print(
        f"  PASS ({rep_ok.elapsed_ms:4.1f} ms)  FlashNorm folding: Pre-LN -> Pre-RMSNorm exact={rep_ok.equivalent} "
        f"| 1e-18 bias bug caught={not rep_bug.equivalent}"
    )


def demo_weight_laundering_detector() -> None:
    """2. Detect laundered Transformer weights under GL(d) Q/K gauge + V/O re-factorization."""
    Q = [[Fraction(1, 2), Fraction(1, 3)], [Fraction(-1, 4), Fraction(2, 3)]]
    K = [[Fraction(2, 5), Fraction(-1, 2)], [Fraction(1, 3), Fraction(1, 4)]]
    V = [[Fraction(1, 2), Fraction(-1, 5)], [Fraction(3, 4), Fraction(1, 2)]]
    O = [[Fraction(1, 3), Fraction(1, 2)], [Fraction(-1, 4), Fraction(3, 5)]]
    orig_layer = AttentionLayer(Q, K, V, O)

    # Invertible gauge matrix G in GL(2, Q) with det(G) = 1:
    # G = [[5, 3], [3, 2]],  G^{-1} = [[2, -3], [-3, 5]],  G^{-T} = [[2, -3], [-3, 5]]^T = [[2, -3], [-3, 5]]
    G = [[Fraction(5), Fraction(3)], [Fraction(3), Fraction(2)]]
    G_inv_T = [[Fraction(2), Fraction(-3)], [Fraction(-3), Fraction(5)]]
    # Invertible V/O matrix H = [[3, 2], [4, 3]], det = 1, H^{-1} = [[3, -2], [-4, 3]]
    H = [[Fraction(3), Fraction(2)], [Fraction(4), Fraction(3)]]
    H_inv = [[Fraction(3), Fraction(-2)], [Fraction(-4), Fraction(3)]]

    laundered_layer = AttentionLayer(
        _mat_mul_q(Q, G),
        _mat_mul_q(K, G_inv_T),
        _mat_mul_q(V, H),
        _mat_mul_q(H_inv, O),
    )

    # Tampered model: laundered + 2^-60 perturbation in W_Q[0][0]
    Q_tamp = [list(row) for row in laundered_layer.W_Q]
    Q_tamp[0][0] += Fraction(1, 1 << 60)
    tampered_layer = AttentionLayer(Q_tamp, laundered_layer.W_K, laundered_layer.W_V, laundered_layer.W_O)

    X = [
        [Fraction(1, 2), Fraction(-1, 3)],
        [Fraction(3, 4), Fraction(1, 5)],
        [Fraction(-2, 5), Fraction(2, 3)],
    ]

    orig_mats = [orig_layer.W_Q, orig_layer.W_K, orig_layer.W_V, orig_layer.W_O]
    laun_mats = [laundered_layer.W_Q, laundered_layer.W_K, laundered_layer.W_V, laundered_layer.W_O]
    cos_raw = _flat_cosine(orig_mats, laun_mats)
    sha_orig, sha_laun = _weight_sha256(orig_mats), _weight_sha256(laun_mats)

    t0 = time.perf_counter()
    same_clone = verify_multilayer_softmax([orig_layer, orig_layer], [laundered_layer, laundered_layer], X)["equivalent"]
    dt_clone = (time.perf_counter() - t0) * 1000.0
    same_tamp = verify_multilayer_softmax([orig_layer, orig_layer], [laundered_layer, tampered_layer], X)["equivalent"]

    assert same_clone and not same_tamp
    print(
        f"  PASS ({dt_clone:4.1f} ms)  Weight laundering: SHA {sha_orig} != {sha_laun}, "
        f"weight cosine={cos_raw:.3f} -> fpexp CLONE CAUGHT={same_clone} | 2^-60 tamper rejected={not same_tamp}"
    )


def demo_rewrite_superoptimizer() -> None:
    """3. Rank candidate ML formula rewrites by ops count, accepting ONLY mod-p exact ones."""
    ref = "log(exp(x) / (exp(x) + exp(y)))"
    candidates: List[Tuple[str, int, str]] = [
        ("naive_ref", 6, "log(exp(x) / (exp(x) + exp(y)))"),
        ("lse_shift_exact", 5, "x - log(exp(x) + exp(y))"),
        ("softplus_fused_exact", 4, "-log(1 + exp(y - x))"),
        ("buggy_fast_sign", 3, "-log(1 + exp(x - y))"),
        ("buggy_sub_ulp_bias", 4, "-log(1 + exp(y - x)) + 1e-18"),
    ]
    t0 = time.perf_counter()
    valid: List[Tuple[int, str, str]] = []
    rejected: List[str] = []
    for name, cost, expr in candidates:
        if equivalent(ref, expr):
            valid.append((cost, name, expr))
        else:
            rejected.append(name)
    valid.sort()
    dt = (time.perf_counter() - t0) * 1000.0
    best_cost, best_name, best_expr = valid[0]
    assert best_name == "softplus_fused_exact"
    assert set(rejected) == {"buggy_fast_sign", "buggy_sub_ulp_bias"}
    print(
        f"  PASS ({dt:4.2f} ms)  Superoptimizer:    selected `{best_name}` (cost {best_cost}: {best_expr}) "
        f"| rejected {rejected}"
    )


if __name__ == "__main__":
    print("=== Lossless Transformer Superoptimizer & Weight-Laundering Detector ===")
    demo_flashnorm_folding()
    demo_weight_laundering_detector()
    demo_rewrite_superoptimizer()
    print("arch_superopt.py: ok")
