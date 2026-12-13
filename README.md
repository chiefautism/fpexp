# fpexp

identity testing for expressions with `exp`, `log`, and multi-layer `softmax` via modular evaluation over finite fields

- paper: [`paper/fpexp.pdf`](paper/fpexp.pdf)
- lean 4 proofs: [`lean/SchanuelPIT.lean`](lean/SchanuelPIT.lean), [`lean/OAIBridge.lean`](lean/OAIBridge.lean)
- lean 4 tactic: [`lean/ExpRing.lean`](lean/ExpRing.lean)

### algorithms (pure python, zero dependencies)

- [`algorithms/exp_ring.py`](algorithms/exp_ring.py) — python port of `ExpRing.lean`: O(|AST|) fingerprinting and equivalence for nested `exp`/`log`/`sinh`/`cosh`/`tanh`/`sigmoid` via dual Cunningham prime chains + forward-mode AD mod $p$ for `log(A + B)` (`softplus`, `logsumexp`, `log-softmax`)
- [`algorithms/zero_test.py`](algorithms/zero_test.py) — factorization-free coprime log basis (Bernstein `ppio`), deterministic $\mathsf{P}$ zero-test for log polynomials, and $\mathsf{coRP}$ zero-test for mixed log-exp circuits (Theorem 2)
- [`algorithms/softmax_verifier.py`](algorithms/softmax_verifier.py) — $\mathsf{BPP}$ equivalence verifier for $L$-layer causal/full Softmax attention stacks on exact rational / FP32 weights and input $X$ (Theorem 4)
- [`algorithms/shannon_dispersion.py`](algorithms/shannon_dispersion.py) — exact algebraicity and equality tests for natural/binary varentropy and $\mathrm{BSC}(q)$ capacity–dispersion transcendence degree (Theorem 5.2)

```bash
python3 algorithms/zero_test.py
python3 algorithms/exp_ring.py
python3 algorithms/softmax_verifier.py
python3 algorithms/shannon_dispersion.py
```
