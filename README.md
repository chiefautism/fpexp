# fpexp

identity testing for expressions with `exp`, `log`, and multi-layer `softmax` via modular evaluation over finite fields

- paper: [`paper/fpexp.pdf`](paper/fpexp.pdf)
- lean 4 proofs: [`lean/SchanuelPIT.lean`](lean/SchanuelPIT.lean), [`lean/OAIBridge.lean`](lean/OAIBridge.lean)
- lean 4 tactic: [`lean/ExpRing.lean`](lean/ExpRing.lean)

### algorithms (pure python, zero dependencies)

- [`algorithms/exp_ring.py`](algorithms/exp_ring.py) — python port of `ExpRing.lean`: O(|AST|) fingerprinting and equivalence for nested `exp`/`log`/`sinh`/`cosh`/`tanh`/`sigmoid`/`silu`/`softplus`, exact float literals, `sin`/`cos`/`tan` (via native $\sqrt{-1} \in \mathbb{F}_{p_k}$ since every chain prime satisfies $p_k \equiv 1 \pmod 4$), `sqrt`/`rsqrt`/half-integer powers (Tonelli–Shanks mod $p$), and forward-mode AD mod $p$ for `log(A + B)`
- [`algorithms/fx_verifier.py`](algorithms/fx_verifier.py) — zero-dependency symbolic tensor tracer (`verify_callable`) and PyTorch FX frontend (`verify_fx`) for verifying RMSNorm, LayerNorm, RoPE, SwiGLU, Online Softmax, and DPO kernels directly from Python / `torch.nn.Module` functions
- [`algorithms/eml_synth.py`](algorithms/eml_synth.py) — minimal Exp-Minus-Log (`eml(x, y) = exp(x) - ln(y)`, arXiv:2603.21852 / arXiv:2604.13871) tree synthesizer & verifier using `fpexp` modular deduplication + $O(N)$ Meet-in-the-Middle (`B == exp(exp(A) - T) mod p`)
- [`algorithms/eml_synth_fast.rs`](algorithms/eml_synth_fast.rs) — zero-dependency native Rust `u64` Meet-in-the-Middle EML synthesizer over dual 8-level Cunningham prime chains (`DP <= 6`, `MITM <= 15`, ~37,000 trees/sec, 0% NaN/Inf)
- [`algorithms/pde_oracle.py`](algorithms/pde_oracle.py) — exact nonlinear PDE, soliton & conservation-law oracle via higher-order truncated Taylor jets mod $p$ (verifies Liouville, Burgers, Fisher–KPP with $\sqrt{6}$, KdV 1-soliton, and 5th-order Hirota KdV 2-soliton interaction in 0.4–6 ms, catching `1e-18` perturbations)
- [`algorithms/risch_oracle.py`](algorithms/risch_oracle.py) — Risch Structure Theorem algebraic independence oracle mod $p$ (discovers exact $\mathbb{Q}$-linear dependencies in `exp`/`log` differential towers via RREF + Euclidean rational reconstruction + Las-Vegas certification in 0.1–0.5 ms)
- [`algorithms/arch_superopt.py`](algorithms/arch_superopt.py) — lossless Transformer superoptimizer & weight-laundering detector (FlashNorm Pre-LN → Pre-RMSNorm folding, $GL(d)$ $Q/K$ gauge-invariant clone detection, and candidate rewrite ranking)
- [`algorithms/zero_test.py`](algorithms/zero_test.py) — factorization-free coprime log basis (Bernstein `ppio`), deterministic $\mathsf{P}$ zero-test for log polynomials, and $\mathsf{coRP}$ zero-test for mixed log-exp circuits (Theorem 2)
- [`algorithms/softmax_verifier.py`](algorithms/softmax_verifier.py) — $\mathsf{BPP}$ equivalence verifier for $L$-layer causal/full Softmax attention stacks on exact rational / FP32 weights and input $X$ (Theorem 4)
- [`algorithms/shannon_dispersion.py`](algorithms/shannon_dispersion.py) — exact algebraicity and equality tests for natural/binary varentropy and $\mathrm{BSC}(q)$ capacity–dispersion transcendence degree (Theorem 5.2)

```bash
python3 algorithms/zero_test.py
python3 algorithms/exp_ring.py
python3 algorithms/fx_verifier.py
python3 algorithms/eml_synth.py
python3 algorithms/pde_oracle.py
python3 algorithms/risch_oracle.py
python3 algorithms/arch_superopt.py
python3 algorithms/softmax_verifier.py
python3 algorithms/shannon_dispersion.py
```
