# fpexp

check if two expressions with `exp`, `log`, and `softmax` are mathematically equal by evaluating them modulo a prime number

normally you either run symbolic simplification (`sympy`, which hangs on nested `exp`/`log`) or test random floats (which breaks from rounding error). with schanuel's theorem proved (`openai/math`, dec 2026), reducing exponents to independent terms guarantees there are no hidden cancellations, so a plain integer check `mod p` gives an exact answer

paper: [`paper/fpexp.pdf`](paper/fpexp.pdf)  
lean 4 proof: [`lean/SchanuelPIT.lean`](lean/SchanuelPIT.lean)  
openai/math bridge: [`lean/OAIBridge.lean`](lean/OAIBridge.lean)  
lean 4 tactic: [`lean/ExpRing.lean`](lean/ExpRing.lean)

- [`algorithms/formula_hash.py`](algorithms/formula_hash.py): hashes any formula with `exp`, `log`, `tanh`, `sigmoid` into one integer to deduplicate equivalent formulas in constant time
- [`algorithms/zero_test.py`](algorithms/zero_test.py): checks if a constant expression built from `exp`, `log`, `pi`, and powers is equal to zero
- [`algorithms/softmax_verifier.py`](algorithms/softmax_verifier.py): checks if two multi-layer `softmax` attention blocks (`fp16`/`fp32`) compute the exact same function (previous gpu kernel verifiers stopped at 1 layer)
- [`algorithms/shannon_dispersion.py`](algorithms/shannon_dispersion.py): checks when shannon channel dispersion (varentropy) simplifies to an exact fraction or algebraic number
- [`lean/OAIBridge.lean`](lean/OAIBridge.lean): plugs `OAI.NumberTheory.Transcendence.schanuel` from `openai/math` straight into `SchanuelPIT.lean` with zero adapter glue
- [`lean/ExpRing.lean`](lean/ExpRing.lean): `exp_ring` tactic for lean 4 that closes nested `Real.exp`, `Real.log`, `sinh`, `cosh`, and `tanh` goals where `ring` fails, with instant `mod p` refutation on false goals

pure python, zero dependencies

```bash
python3 algorithms/formula_hash.py
python3 algorithms/zero_test.py
python3 algorithms/softmax_verifier.py
python3 algorithms/shannon_dispersion.py
```
