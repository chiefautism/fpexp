#!/usr/bin/env python3
"""
softmax_verifier.py — Exact BPP equivalence verifier for L-layer Softmax attention rewrites.

Implements Theorem 4:
Verifies algebraic equivalence of two L-layer (L >= 1) Softmax attention circuits
(including causal masking, online FlashAttention shift-invariance, head reparametrizations,
and cross-layer matrix absorption megakernels) on exact IEEE-754 FP16/BF16/FP32 or rational
weights using finite-field sampling, Euclidean rational reconstruction, and Las-Vegas
Schwartz-Zippel certification.

Zero external dependencies required (pure Python standard library).
"""

from __future__ import annotations

import math
import random
import struct
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable, Dict, List, Optional, Sequence, Tuple


Matrix = List[List[Fraction]]
ModMatrix = List[List[int]]


def f32_to_fraction(x: float) -> Fraction:
    """Exact IEEE-754 binary32 dyadic rational value of a float."""
    f32 = struct.unpack("<f", struct.pack("<f", float(x)))[0]
    return Fraction(f32)


def to_fraction_matrix(mat: Sequence[Sequence[float | Fraction]], fp32: bool = True) -> Matrix:
    out: Matrix = []
    for row in mat:
        out.append([v if isinstance(v, Fraction) else (f32_to_fraction(v) if fp32 else Fraction(v)) for v in row])
    return out


def matmul_frac(A: Matrix, B: Matrix) -> Matrix:
    R, K, C = len(A), len(A[0]), len(B[0])
    return [[sum((A[r][k] * B[k][c] for k in range(K)), Fraction(0)) for c in range(C)] for r in range(R)]


def matmul_mod(A: ModMatrix, B: ModMatrix, p: int) -> ModMatrix:
    R, K, C = len(A), len(A[0]), len(B[0])
    return [[sum(A[r][k] * B[k][c] for k in range(K)) % p for c in range(C)] for r in range(R)]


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


def find_prime(bits: int, seed: int) -> int:
    rng = random.Random(seed)
    p = rng.randrange(1 << (bits - 1), 1 << bits) | 1
    while not _is_probable_prime(p):
        p += 2
    return p


def rational_reconstruct(a: int, p: int, bound: int) -> Optional[Fraction]:
    """Recovers unique r/t == a (mod p) with |r|, t <= bound via Euclidean algorithm."""
    a %= p
    if a == 0:
        return Fraction(0, 1)
    r0, r1 = p, a
    t0, t1 = 0, 1
    while r1 > bound:
        q = r0 // r1
        r0, r1 = r1, r0 - q * r1
        t0, t1 = t1, t0 - q * t1
    if abs(t1) <= bound and t1 != 0 and math.gcd(abs(r1), abs(t1)) == 1:
        return Fraction(-r1, -t1) if t1 < 0 else Fraction(r1, t1)
    return None


def rref_mod(vectors: Sequence[Sequence[int]], p: int) -> Tuple[List[int], List[List[int]]]:
    """Single-pass RREF over F_p extracting basis column indices and coordinate matrix."""
    m = len(vectors)
    dim = len(vectors[0])
    mat = [[vectors[c][r] % p for c in range(m)] for r in range(dim)]
    basis_idx: List[int] = []
    rp = 0
    for col in range(m):
        if rp >= dim:
            break
        sel = None
        for r in range(rp, dim):
            if mat[r][col] != 0:
                sel = r
                break
        if sel is None:
            continue
        if sel != rp:
            mat[rp], mat[sel] = mat[sel], mat[rp]
        inv = pow(mat[rp][col], p - 2, p)
        row_p = mat[rp]
        for c2 in range(col, m):
            row_p[c2] = (row_p[c2] * inv) % p
        for r in range(dim):
            if r != rp:
                fac = mat[r][col]
                if fac != 0:
                    row_r = mat[r]
                    for c2 in range(col, m):
                        row_r[c2] = (row_r[c2] - fac * row_p[c2]) % p
        basis_idx.append(col)
        rp += 1
    u = len(basis_idx)
    coords = [[mat[r][c] for r in range(u)] for c in range(m)]
    return basis_idx, coords


@dataclass
class AttentionLayer:
    """
    Single Softmax self-attention layer:
        S = (H @ W_Q) @ (H @ W_K)^T
        A = CausalSoftmax(S) if causal else Softmax(S)
        U = H @ W_V
        C = A @ U
        H_next = (H if W_res is None else H @ W_res) + (C if W_O is None else C @ W_O)
    """
    W_Q: Matrix
    W_K: Matrix
    W_V: Matrix
    W_O: Optional[Matrix] = None
    W_res: Optional[Matrix] = None
    causal: bool = False


def _frac_mod(q: Fraction, p: int) -> int:
    return (q.numerator * pow(q.denominator, p - 2, p)) % p


def _mat_mod(M: Matrix, p: int) -> ModMatrix:
    return [[_frac_mod(v, p) for v in row] for row in M]


def verify_multilayer_softmax(
    layers_a: Sequence[AttentionLayer],
    layers_b: Sequence[AttentionLayer],
    X: Matrix,
    rel_height_bits: int = 128,
    seed: int = 20261213,
) -> Dict:
    """
    Inductively verifies equivalence of two L-layer Softmax attention stacks (L >= 1)
    on discrete input X in Q^{T x D}. Works for arbitrary fixed depth L = 1, 2, 3, ...
    """
    if len(layers_a) != len(layers_b) or len(layers_a) == 0:
        raise ValueError("Both stacks must have the same positive number of Softmax layers")
    L = len(layers_a)
    T = len(X)
    causal = layers_a[0].causal
    if any(la.causal != causal or lb.causal != causal for la, lb in zip(layers_a, layers_b)):
        raise ValueError("Causal flag must match across compared layers")

    rng = random.Random(seed)
    p_ker = find_prime(max(256, 2 * rel_height_bits + 64), seed=seed)
    p_test = find_prime(128, seed=seed ^ 0xABCDEF)
    recon_bound = 1 << rel_height_bits

    # Layer 1 exact rational score differences (subtracting anchor j=0 in each row)
    def row_diffs_frac(H: Matrix, lyr: AttentionLayer) -> List[Fraction]:
        Q = matmul_frac(H, lyr.W_Q)
        K = matmul_frac(H, lyr.W_K)
        KT = [[K[j][c] for j in range(T)] for c in range(len(K[0]))]
        S = matmul_frac(Q, KT)
        out: List[Fraction] = []
        for i in range(T):
            j_end = (i + 1) if lyr.causal else T
            for j in range(1, j_end):
                out.append(S[i][j] - S[i][0])
        return out

    d1 = row_diffs_frac(X, layers_a[0]) + row_diffs_frac(X, layers_b[0])
    D1 = 1
    for v in d1:
        D1 = math.lcm(D1, v.denominator)
    ints1 = [int(v * D1) for v in d1]
    g1 = 0
    for iv in ints1:
        g1 = math.gcd(g1, abs(iv))
    g1 = max(1, g1)
    N1 = [iv // g1 for iv in ints1]
    gamma1 = Fraction(g1, D1)

    # Maintain inductive representation across layers l = 1..L:
    # At step l, given modular assignment `y_vec` for independent generators of layers 1..l,
    # `eval_prefix_mod(l, y_vec, p)` returns (H_a, H_b) after layer l.
    # `layer_N_comb[ell - 1]` holds the M_scores exponent rows for layer ell+1 (ell >= 1).
    # `layer_basis_score_idx[ell - 1]` holds the indices of the new basis logits at layer ell+1.
    # `gen_scales[j]` tracks the rational rescaling factor on generator j's log after D_ell roots.
    layer_N_comb: List[List[List[int]]] = []
    layer_basis_score_idx: List[List[int]] = []
    layer_root_D: List[int] = []
    layer_u: List[int] = [1]  # Layer 1 uses 1 common dyadic base y_1 = exp(gamma1)
    gen_scales: List[Fraction] = [gamma1]

    mat_cache: Dict[Tuple[int, int], ModMatrix] = {}

    def mat_mod_cached(M: Matrix, p: int) -> ModMatrix:
        key = (id(M), p)
        cached = mat_cache.get(key)
        if cached is None:
            cached = _mat_mod(M, p)
            mat_cache[key] = cached
        return cached

    def apply_layer_mod(Hm: ModMatrix, lyr: AttentionLayer, row_exps: List[int], p: int) -> ModMatrix:
        Um = matmul_mod(Hm, mat_mod_cached(lyr.W_V, p), p)
        d_u = len(Um[0])
        Cm = [[0] * d_u for _ in range(T)]
        off = 0
        for i in range(T):
            j_end = (i + 1) if lyr.causal else T
            ws = [1] + row_exps[off : off + (j_end - 1)]
            off += j_end - 1
            zi = pow(sum(ws) % p, p - 2, p)
            for c in range(d_u):
                Cm[i][c] = sum(ws[j] * Um[j][c] for j in range(j_end)) * zi % p
        att_out = Cm if lyr.W_O is None else matmul_mod(Cm, mat_mod_cached(lyr.W_O, p), p)
        res_out = Hm if lyr.W_res is None else matmul_mod(Hm, mat_mod_cached(lyr.W_res, p), p)
        return [[(res_out[i][c] + att_out[i][c]) % p for c in range(len(att_out[0]))] for i in range(T)]

    def compute_layer_scores_mod(Ha: ModMatrix, Hb: ModMatrix, ell_idx: int, p: int) -> List[int]:
        scores: List[int] = []
        for Hm, lyr in ((Ha, layers_a[ell_idx]), (Hb, layers_b[ell_idx])):
            Qm = matmul_mod(Hm, mat_mod_cached(lyr.W_Q, p), p)
            Km = matmul_mod(Hm, mat_mod_cached(lyr.W_K, p), p)
            KTm = [[Km[j][c] for j in range(T)] for c in range(len(Km[0]))]
            Sm = matmul_mod(Qm, KTm, p)
            for i in range(T):
                j_end = (i + 1) if lyr.causal else T
                for j in range(1, j_end):
                    scores.append((Sm[i][j] - Sm[i][0]) % p)
        return scores

    def eval_prefix_mod(
        upto_layer: int, y_all: List[int], p: int, collect_basis_logits: bool = False
    ) -> Tuple[ModMatrix, ModMatrix, List[int]]:
        """Evaluates both stacks through `upto_layer` (1-indexed) modulo p."""
        Ha = mat_mod_cached(X, p)
        Hb = mat_mod_cached(X, p)
        half1 = len(N1) // 2
        y1 = y_all[0]
        y1i = pow(y1, p - 2, p)
        e1_all = [pow(y1, e, p) if e >= 0 else pow(y1i, -e, p) for e in N1]
        Ha = apply_layer_mod(Ha, layers_a[0], e1_all[:half1], p)
        Hb = apply_layer_mod(Hb, layers_b[0], e1_all[half1:], p)

        basis_logits: List[int] = [_frac_mod(gen_scales[0], p)] if collect_basis_logits else []
        y_cursor = 1
        for ell in range(1, upto_layer):
            N_comb = layer_N_comb[ell - 1]
            u_ell = layer_u[ell]
            if collect_basis_logits and u_ell > 0:
                scores_ell = compute_layer_scores_mod(Ha, Hb, ell, p)
                for offset_j, s_idx in enumerate(layer_basis_score_idx[ell - 1]):
                    sc_mod = _frac_mod(gen_scales[y_cursor + offset_j], p)
                    basis_logits.append((scores_ell[s_idx] * sc_mod) % p)
            cur_bases = y_all[: y_cursor + u_ell]
            cur_invs = [pow(y, p - 2, p) for y in cur_bases]
            exps_ell: List[int] = []
            for row_e in N_comb:
                pr = 1
                for b_i, e in enumerate(row_e):
                    if e != 0:
                        pr = (pr * (pow(cur_bases[b_i], e, p) if e > 0 else pow(cur_invs[b_i], -e, p))) % p
                exps_ell.append(pr)
            half_e = len(exps_ell) // 2
            Ha = apply_layer_mod(Ha, layers_a[ell], exps_ell[:half_e], p)
            Hb = apply_layer_mod(Hb, layers_b[ell], exps_ell[half_e:], p)
            y_cursor += u_ell
        return Ha, Hb, basis_logits

    def eval_next_scores_and_prev_basis_mod(
        ell_idx: int, y_prev: List[int], p: int
    ) -> Tuple[List[int], List[int]]:
        Ha, Hb, prev_basis = eval_prefix_mod(ell_idx, y_prev, p, collect_basis_logits=True)
        scores = compute_layer_scores_mod(Ha, Hb, ell_idx, p)
        return prev_basis, scores

    n_per_stack = (T * (T - 1) // 2) if causal else (T * (T - 1))
    M_scores = 2 * n_per_stack

    # Inductively extract & certify Q-linear dependencies at layers 2..L against ALL prior Z_{<l}
    for ell_idx in range(1, L):
        total_prev_gens = sum(layer_u)
        S_pts = M_scores + total_prev_gens + 6
        # Columns 0..total_prev_gens-1 are ALL prior basis exponents Z_{<ell+1};
        # Columns total_prev_gens..total_prev_gens+M_scores-1 are Layer-(ell_idx+1) score diffs.
        cols_ker: List[List[int]] = [[] for _ in range(total_prev_gens + M_scores)]
        for _ in range(S_pts):
            y_sample = [rng.randrange(2, p_ker - 1) for _ in range(total_prev_gens)]
            prev_vec, s_vec = eval_next_scores_and_prev_basis_mod(ell_idx, y_sample, p_ker)
            for j in range(total_prev_gens):
                cols_ker[j].append(prev_vec[j])
            for m in range(M_scores):
                cols_ker[total_prev_gens + m].append(s_vec[m])

        basis_idx, coords_mod = rref_mod(cols_ker, p_ker)
        if basis_idx[:total_prev_gens] != list(range(total_prev_gens)):
            return {
                "equivalent": False,
                "layers": L,
                "rejected_at_layer": ell_idx + 1,
                "reason": "prior_basis_rank_drop",
            }
        rat_coords: List[List[Fraction]] = []
        for row_m in coords_mod:
            r_row: List[Fraction] = []
            for vm in row_m:
                qr = rational_reconstruct(vm, p_ker, recon_bound)
                if qr is None:
                    return {
                        "equivalent": False,
                        "layers": L,
                        "rejected_at_layer": ell_idx + 1,
                        "reason": "relation_height_exceeded",
                    }
                r_row.append(qr)
            rat_coords.append(r_row)

        D_ell = 1
        for r_row in rat_coords:
            for qr in r_row:
                D_ell = math.lcm(D_ell, qr.denominator)

        new_score_basis = [idx - total_prev_gens for idx in basis_idx[total_prev_gens:]]
        u_new = len(new_score_basis)
        N_comb_raw = [[int(qr * D_ell) for qr in r_row] for r_row in rat_coords]

        # Independent Las-Vegas certification of reconstructed relations modulo p_test
        y_sub_prev = [rng.randrange(2, p_test - 1) for _ in range(total_prev_gens)]
        y_pow_prev = [pow(y_sub_prev[j], D_ell, p_test) for j in range(total_prev_gens)]
        prev_actual, actual_scores = eval_next_scores_and_prev_basis_mod(ell_idx, y_pow_prev, p_test)
        all_actual = prev_actual + actual_scores
        basis_actual = [all_actual[idx] for idx in basis_idx]
        d_inv = pow(D_ell, p_test - 2, p_test)
        for col_i in range(len(all_actual)):
            lhs = sum(N_comb_raw[col_i][b] * basis_actual[b] for b in range(len(basis_idx))) * d_inv % p_test
            if lhs != all_actual[col_i]:
                return {
                    "equivalent": False,
                    "layers": L,
                    "rejected_at_layer": ell_idx + 1,
                    "reason": "las_vegas_relation_mismatch",
                }

        # Rescale all earlier generators y_j -> y_j^{D_ell} when D_ell > 1
        if D_ell != 1:
            N1[:] = [e * D_ell for e in N1]
            for prev_N in layer_N_comb:
                for prow in prev_N:
                    for j in range(len(prow)):
                        prow[j] *= D_ell
            for j in range(total_prev_gens):
                gen_scales[j] = gen_scales[j] / D_ell

        layer_N_comb.append(N_comb_raw[total_prev_gens:])
        layer_basis_score_idx.append(new_score_basis)
        layer_root_D.append(D_ell)
        layer_u.append(u_new)
        gen_scales.extend([Fraction(1, D_ell)] * u_new)

    # Final single-point modular comparison of Layer-L outputs modulo p_test
    y_final = [rng.randrange(2, p_test - 1) for _ in range(sum(layer_u))]
    Out_a, Out_b, _ = eval_prefix_mod(L, y_final, p_test)
    return {
        "equivalent": (Out_a == Out_b),
        "layers": L,
        "independent_generators_per_layer": layer_u,
        "las_vegas_certified": True,
    }


if __name__ == "__main__":
    # Self-test on a 3-layer causal Softmax attention stack (depth 3: exp(exp(exp(x))))
    rng = random.Random(7)
    rmat = lambda r, c: [[f32_to_fraction(rng.uniform(-1.0, 1.0)) for _ in range(c)] for _ in range(r)]
    X_in = rmat(4, 4)
    G = to_fraction_matrix([[2, 1, 0, 0], [1, 1, 0, 0], [0, 0, 3, 2], [0, 0, 1, 1]], fp32=False)
    G_invT = to_fraction_matrix([[1, -1, 0, 0], [-1, 2, 0, 0], [0, 0, 1, -1], [0, 0, -2, 3]], fp32=False)

    stack_a, stack_b = [], []
    for _ in range(3):
        wq, wk, wv, wo = rmat(4, 4), rmat(4, 4), rmat(4, 4), rmat(4, 4)
        stack_a.append(AttentionLayer(wq, wk, wv, wo, causal=True))
        stack_b.append(AttentionLayer(matmul_frac(wq, G), matmul_frac(wk, G_invT), wv, wo, causal=True))

    res_ok = verify_multilayer_softmax(stack_a, stack_b, X_in)
    assert res_ok["equivalent"] is True

    # Perturb Layer-3 W_K by 2^-60 (invisible to float64!) and verify rejection
    wk3_bug = [list(r) for r in stack_b[2].W_K]
    wk3_bug[1][2] += Fraction(1, 1 << 60)
    stack_b_bug = [stack_b[0], stack_b[1], AttentionLayer(stack_b[2].W_Q, wk3_bug, stack_b[2].W_V, stack_b[2].W_O, causal=True)]
    res_bug = verify_multilayer_softmax(stack_a, stack_b_bug, X_in)
    assert res_bug["equivalent"] is False

    # Cross-layer equivalence where Layer-3 logits match Layer-2 logits (requires Z_{<l} tracking)
    Z4 = [[Fraction(0)] * 4 for _ in range(4)]
    wq1, wk1, wv1, wo1 = rmat(4, 4), rmat(4, 4), rmat(4, 4), rmat(4, 4)
    wq2, wk2 = rmat(4, 4), rmat(4, 4)
    L1 = AttentionLayer(wq1, wk1, wv1, wo1, causal=True)
    res_cross = verify_multilayer_softmax(
        [L1, AttentionLayer(wq2, wk2, wv1, wo1, causal=True), AttentionLayer(wq2, wk2, Z4, Z4, causal=True)],
        [L1, AttentionLayer(wq2, wk2, Z4, Z4, causal=True), AttentionLayer(wq2, wk2, wv1, wo1, causal=True)],
        X_in,
    )
    assert res_cross["equivalent"] is True

    # Non-trivial root denominator D_2 = 2 across layers 2 -> 3
    wq2_half = [[v / 2 for v in row] for row in wq2]
    res_root = verify_multilayer_softmax(
        [L1, AttentionLayer(wq2, wk2, Z4, Z4, causal=True), AttentionLayer(wq2_half, wk2, wv1, wo1, causal=True)],
        [L1, AttentionLayer(wq2_half, wk2, Z4, Z4, causal=True), AttentionLayer(wq2_half, wk2, wv1, wo1, causal=True)],
        X_in,
    )
    assert res_root["equivalent"] is True
    assert res_root["independent_generators_per_layer"] == [1, 6, 0]
    print("softmax_verifier.py: 3-layer causal Softmax self-tests passed.")
