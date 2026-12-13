#!/usr/bin/env python3
"""BPP equivalence verifier for L-layer Softmax attention stacks on exact rational/FP32 inputs (Theorem 4)."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
import random
import struct
from typing import Dict, List, Optional, Sequence, Tuple

try:
    from .zero_test import find_prime
except ImportError:
    from zero_test import find_prime

Matrix = List[List[Fraction]]
ModMatrix = List[List[int]]


def f32_to_fraction(x: float) -> Fraction:
    return Fraction(struct.unpack("<f", struct.pack("<f", float(x)))[0])


def to_fraction_matrix(mat: Sequence[Sequence[float | Fraction]], fp32: bool = True) -> Matrix:
    return [
        [v if isinstance(v, Fraction) else (f32_to_fraction(v) if fp32 else Fraction(v)) for v in row]
        for row in mat
    ]


def matmul_frac(A: Matrix, B: Matrix) -> Matrix:
    R, K, C = len(A), len(A[0]), len(B[0])
    return [[sum((A[r][k] * B[k][c] for k in range(K)), Fraction(0)) for c in range(C)] for r in range(R)]


def matmul_mod(A: ModMatrix, B: ModMatrix, p: int) -> ModMatrix:
    R, K, C = len(A), len(A[0]), len(B[0])
    return [[sum(A[r][k] * B[k][c] for k in range(K)) % p for c in range(C)] for r in range(R)]


def rational_reconstruct(a: int, p: int, bound: int) -> Optional[Fraction]:
    """Recover unique r/t == a (mod p) with |r|, t <= bound via Euclid's algorithm."""
    a %= p
    if a == 0:
        return Fraction(0)
    r0, r1, t0, t1 = p, a, 0, 1
    while r1 > bound:
        q = r0 // r1
        r0, r1 = r1, r0 - q * r1
        t0, t1 = t1, t0 - q * t1
    if t1 != 0 and abs(t1) <= bound and math.gcd(abs(r1), abs(t1)) == 1:
        return Fraction(-r1, -t1) if t1 < 0 else Fraction(r1, t1)
    return None


def rref_mod(vectors: Sequence[Sequence[int]], p: int) -> Tuple[List[int], List[List[int]]]:
    """Single-pass RREF over F_p returning (basis_column_indices, coordinate_matrix)."""
    m, dim = len(vectors), len(vectors[0])
    mat = [[vectors[c][r] % p for c in range(m)] for r in range(dim)]
    basis_idx: List[int] = []
    rp = 0
    for col in range(m):
        if rp >= dim:
            break
        sel = next((r for r in range(rp, dim) if mat[r][col] != 0), None)
        if sel is None:
            continue
        if sel != rp:
            mat[rp], mat[sel] = mat[sel], mat[rp]
        inv = pow(mat[rp][col], p - 2, p)
        row_p = mat[rp]
        for c2 in range(col, m):
            row_p[c2] = (row_p[c2] * inv) % p
        for r in range(dim):
            if r != rp and (fac := mat[r][col]) != 0:
                row_r = mat[r]
                for c2 in range(col, m):
                    row_r[c2] = (row_r[c2] - fac * row_p[c2]) % p
        basis_idx.append(col)
        rp += 1
    u = len(basis_idx)
    return basis_idx, [[mat[r][c] for r in range(u)] for c in range(m)]


@dataclass
class AttentionLayer:
    W_Q: Matrix
    W_K: Matrix
    W_V: Matrix
    W_O: Optional[Matrix] = None
    W_res: Optional[Matrix] = None
    causal: bool = False


def _frac_mod(q: Fraction, p: int) -> int:
    return (q.numerator * pow(q.denominator, p - 2, p)) % p


def verify_multilayer_softmax(
    layers_a: Sequence[AttentionLayer],
    layers_b: Sequence[AttentionLayer],
    X: Matrix,
    rel_height_bits: int = 128,
    seed: int = 20261213,
) -> Dict:
    """Verify exact equivalence of two L-layer Softmax attention stacks at input X in Q^{T x d}."""
    if len(layers_a) != len(layers_b) or not layers_a:
        raise ValueError("both stacks must have the same positive number of layers")
    L, T = len(layers_a), len(X)
    causal = layers_a[0].causal
    if any(la.causal != causal or lb.causal != causal for la, lb in zip(layers_a, layers_b)):
        raise ValueError("causal flag must match across layers")

    rng = random.Random(seed)
    p_ker = find_prime(max(256, 2 * rel_height_bits + 64), seed=seed)
    p_test = find_prime(128, seed=seed ^ 0xABCDEF)
    recon_bound = 1 << rel_height_bits

    def row_diffs_frac(H: Matrix, lyr: AttentionLayer) -> List[Fraction]:
        Q, K = matmul_frac(H, lyr.W_Q), matmul_frac(H, lyr.W_K)
        KT = [[K[j][c] for j in range(T)] for c in range(len(K[0]))]
        S = matmul_frac(Q, KT)
        return [
            S[i][j] - S[i][0]
            for i in range(T)
            for j in range(1, (i + 1) if lyr.causal else T)
        ]

    d1 = row_diffs_frac(X, layers_a[0]) + row_diffs_frac(X, layers_b[0])
    D1 = math.lcm(*(v.denominator for v in d1)) if d1 else 1
    ints1 = [int(v * D1) for v in d1]
    g1 = max(1, math.gcd(*ints1)) if ints1 else 1
    N1 = [iv // g1 for iv in ints1]
    gamma1 = Fraction(g1, D1)

    layer_N_comb: List[List[List[int]]] = []
    layer_basis_score_idx: List[List[int]] = []
    layer_u: List[int] = [1]
    gen_scales: List[Fraction] = [gamma1]
    mat_cache: Dict[Tuple[int, int], ModMatrix] = {}

    def mat_mod(M: Matrix, p: int) -> ModMatrix:
        key = (id(M), p)
        if key not in mat_cache:
            mat_cache[key] = [[_frac_mod(v, p) for v in row] for row in M]
        return mat_cache[key]

    def apply_layer_mod(Hm: ModMatrix, lyr: AttentionLayer, row_exps: List[int], p: int) -> ModMatrix:
        Um = matmul_mod(Hm, mat_mod(lyr.W_V, p), p)
        d_u = len(Um[0])
        Cm = [[0] * d_u for _ in range(T)]
        off = 0
        for i in range(T):
            j_end = (i + 1) if lyr.causal else T
            ws = [1] + row_exps[off : off + j_end - 1]
            off += j_end - 1
            zi = pow(sum(ws) % p, p - 2, p)
            for c in range(d_u):
                Cm[i][c] = sum(ws[j] * Um[j][c] for j in range(j_end)) * zi % p
        att = Cm if lyr.W_O is None else matmul_mod(Cm, mat_mod(lyr.W_O, p), p)
        res = Hm if lyr.W_res is None else matmul_mod(Hm, mat_mod(lyr.W_res, p), p)
        return [[(res[i][c] + att[i][c]) % p for c in range(len(att[0]))] for i in range(T)]

    def layer_scores_mod(Ha: ModMatrix, Hb: ModMatrix, ell_idx: int, p: int) -> List[int]:
        out: List[int] = []
        for Hm, lyr in ((Ha, layers_a[ell_idx]), (Hb, layers_b[ell_idx])):
            Qm = matmul_mod(Hm, mat_mod(lyr.W_Q, p), p)
            Km = matmul_mod(Hm, mat_mod(lyr.W_K, p), p)
            KTm = [[Km[j][c] for j in range(T)] for c in range(len(Km[0]))]
            Sm = matmul_mod(Qm, KTm, p)
            for i in range(T):
                for j in range(1, (i + 1) if lyr.causal else T):
                    out.append((Sm[i][j] - Sm[i][0]) % p)
        return out

    def eval_prefix_mod(
        upto: int, y_all: List[int], p: int, collect_basis: bool = False
    ) -> Tuple[ModMatrix, ModMatrix, List[int]]:
        Ha, Hb = mat_mod(X, p), mat_mod(X, p)
        half1 = len(N1) // 2
        y1, y1i = y_all[0], pow(y_all[0], p - 2, p)
        e1 = [pow(y1, e, p) if e >= 0 else pow(y1i, -e, p) for e in N1]
        Ha = apply_layer_mod(Ha, layers_a[0], e1[:half1], p)
        Hb = apply_layer_mod(Hb, layers_b[0], e1[half1:], p)

        basis_logits = [_frac_mod(gen_scales[0], p)] if collect_basis else []
        y_cursor = 1
        for ell in range(1, upto):
            u_ell = layer_u[ell]
            if collect_basis and u_ell > 0:
                sc_ell = layer_scores_mod(Ha, Hb, ell, p)
                for off_j, s_idx in enumerate(layer_basis_score_idx[ell - 1]):
                    basis_logits.append((sc_ell[s_idx] * _frac_mod(gen_scales[y_cursor + off_j], p)) % p)
            bases = y_all[: y_cursor + u_ell]
            invs = [pow(y, p - 2, p) for y in bases]
            exps_ell: List[int] = []
            for row_e in layer_N_comb[ell - 1]:
                pr = 1
                for bi, e in enumerate(row_e):
                    if e:
                        pr = (pr * (pow(bases[bi], e, p) if e > 0 else pow(invs[bi], -e, p))) % p
                exps_ell.append(pr)
            half_e = len(exps_ell) // 2
            Ha = apply_layer_mod(Ha, layers_a[ell], exps_ell[:half_e], p)
            Hb = apply_layer_mod(Hb, layers_b[ell], exps_ell[half_e:], p)
            y_cursor += u_ell
        return Ha, Hb, basis_logits

    n_per_stack = (T * (T - 1) // 2) if causal else (T * (T - 1))
    M_scores = 2 * n_per_stack

    for ell_idx in range(1, L):
        n_prev = sum(layer_u)
        S_pts = M_scores + n_prev + 6
        cols_ker: List[List[int]] = [[] for _ in range(n_prev + M_scores)]
        for _ in range(S_pts):
            y_s = [rng.randrange(2, p_ker - 1) for _ in range(n_prev)]
            Ha, Hb, prev_v = eval_prefix_mod(ell_idx, y_s, p_ker, collect_basis=True)
            s_v = layer_scores_mod(Ha, Hb, ell_idx, p_ker)
            for j, val in enumerate(prev_v):
                cols_ker[j].append(val)
            for m, val in enumerate(s_v):
                cols_ker[n_prev + m].append(val)

        basis_idx, coords_mod = rref_mod(cols_ker, p_ker)
        if basis_idx[:n_prev] != list(range(n_prev)):
            return {"equivalent": False, "layers": L, "rejected_at_layer": ell_idx + 1, "reason": "prior_basis_rank_drop"}

        rat_coords: List[List[Fraction]] = []
        for row_m in coords_mod:
            r_row: List[Fraction] = []
            for vm in row_m:
                qr = rational_reconstruct(vm, p_ker, recon_bound)
                if qr is None:
                    return {"equivalent": False, "layers": L, "rejected_at_layer": ell_idx + 1, "reason": "relation_height_exceeded"}
                r_row.append(qr)
            rat_coords.append(r_row)

        D_ell = math.lcm(*(qr.denominator for r_row in rat_coords for qr in r_row)) if rat_coords else 1
        new_score_basis = [idx - n_prev for idx in basis_idx[n_prev:]]
        u_new = len(new_score_basis)
        N_comb_raw = [[int(qr * D_ell) for qr in r_row] for r_row in rat_coords]

        # Independent Las-Vegas certification mod p_test
        y_sub = [rng.randrange(2, p_test - 1) for _ in range(n_prev)]
        y_pow = [pow(y, D_ell, p_test) for y in y_sub]
        Ha_t, Hb_t, prev_t = eval_prefix_mod(ell_idx, y_pow, p_test, collect_basis=True)
        all_t = prev_t + layer_scores_mod(Ha_t, Hb_t, ell_idx, p_test)
        basis_t = [all_t[idx] for idx in basis_idx]
        d_inv = pow(D_ell, p_test - 2, p_test)
        for ci, expected in enumerate(all_t):
            lhs = sum(N_comb_raw[ci][b] * basis_t[b] for b in range(len(basis_idx))) * d_inv % p_test
            if lhs != expected:
                return {"equivalent": False, "layers": L, "rejected_at_layer": ell_idx + 1, "reason": "las_vegas_relation_mismatch"}

        if D_ell != 1:
            N1[:] = [e * D_ell for e in N1]
            for prev_N in layer_N_comb:
                for prow in prev_N:
                    for j in range(len(prow)):
                        prow[j] *= D_ell
            for j in range(n_prev):
                gen_scales[j] /= D_ell

        layer_N_comb.append(N_comb_raw[n_prev:])
        layer_basis_score_idx.append(new_score_basis)
        layer_u.append(u_new)
        gen_scales.extend([Fraction(1, D_ell)] * u_new)

    y_final = [rng.randrange(2, p_test - 1) for _ in range(sum(layer_u))]
    Out_a, Out_b, _ = eval_prefix_mod(L, y_final, p_test)
    return {
        "equivalent": Out_a == Out_b,
        "layers": L,
        "independent_generators_per_layer": layer_u,
        "las_vegas_certified": True,
    }


if __name__ == "__main__":
    rng = random.Random(7)
    rmat = lambda r, c: [[f32_to_fraction(rng.uniform(-1.0, 1.0)) for _ in range(c)] for _ in range(r)]
    X = rmat(4, 4)
    G = to_fraction_matrix([[2, 1, 0, 0], [1, 1, 0, 0], [0, 0, 3, 2], [0, 0, 1, 1]], fp32=False)
    GiT = to_fraction_matrix([[1, -1, 0, 0], [-1, 2, 0, 0], [0, 0, 1, -1], [0, 0, -2, 3]], fp32=False)

    sa, sb = [], []
    for _ in range(3):
        wq, wk, wv, wo = rmat(4, 4), rmat(4, 4), rmat(4, 4), rmat(4, 4)
        sa.append(AttentionLayer(wq, wk, wv, wo, causal=True))
        sb.append(AttentionLayer(matmul_frac(wq, G), matmul_frac(wk, GiT), wv, wo, causal=True))
    assert verify_multilayer_softmax(sa, sb, X)["equivalent"] is True

    wk3_bug = [list(r) for r in sb[2].W_K]
    wk3_bug[1][2] += Fraction(1, 1 << 60)
    sb_bug = [sb[0], sb[1], AttentionLayer(sb[2].W_Q, wk3_bug, sb[2].W_V, sb[2].W_O, causal=True)]
    assert verify_multilayer_softmax(sa, sb_bug, X)["equivalent"] is False

    Z4 = [[Fraction(0)] * 4 for _ in range(4)]
    wq1, wk1, wv1, wo1 = rmat(4, 4), rmat(4, 4), rmat(4, 4), rmat(4, 4)
    wq2, wk2 = rmat(4, 4), rmat(4, 4)
    wq2_half = [[v / 2 for v in row] for row in wq2]
    L1 = AttentionLayer(wq1, wk1, wv1, wo1, causal=True)
    assert verify_multilayer_softmax(
        [L1, AttentionLayer(wq2, wk2, wv1, wo1, causal=True), AttentionLayer(wq2, wk2, Z4, Z4, causal=True)],
        [L1, AttentionLayer(wq2, wk2, Z4, Z4, causal=True), AttentionLayer(wq2, wk2, wv1, wo1, causal=True)],
        X,
    )["equivalent"] is True
    res_d2 = verify_multilayer_softmax(
        [L1, AttentionLayer(wq2, wk2, Z4, Z4, causal=True), AttentionLayer(wq2_half, wk2, wv1, wo1, causal=True)],
        [L1, AttentionLayer(wq2_half, wk2, Z4, Z4, causal=True), AttentionLayer(wq2_half, wk2, wv1, wo1, causal=True)],
        X,
    )
    assert res_d2["equivalent"] is True and res_d2["independent_generators_per_layer"] == [1, 6, 0]
    print("softmax_verifier.py: ok")
