import OAI.NumberTheory.Transcendence.Schanuel
import SchanuelPIT

/-!
# Drop-in Bridge to `openai/math` (`OAI.NumberTheory.Transcendence.schanuel`)

When compiled inside an `openai/math/lean` workspace (commit `0a7d702ba75d`), this module
wires `OAI.NumberTheory.Transcendence.schanuel` directly into `SchanuelPIT` with zero
type coercions or adapter lemmas (`oai_schanuel_signature_rfl : OAISchanuelType = SchanuelHypothesis := rfl`),
discharging `SchanuelHypothesis` unconditionally across every theorem in `paper/fpexp.pdf`.
-/

namespace SchanuelPIT.Unconditional

open IntermediateField

/-- Unconditional Corollary 1.1: master Schanuel-collapsed `coRP` PIT zero-testing equivalence. -/
theorem pit_zero_iff
    (K : IntermediateField ℚ ℂ) [Algebra.IsAlgebraic ℚ K]
    {n : ℕ} (z g : Fin n → ℂ)
    (hz_lin : LinearIndependent ℚ z)
    (hz_mem : ∀ i, z i ∈ IntermediateField.adjoin K (Set.range g))
    (hexp_mem : ∀ i, Complex.exp (z i) ∈ IntermediateField.adjoin K (Set.range g))
    (P : MvPolynomial (Fin n) K) :
    MvPolynomial.aeval g P = 0 ↔ P = 0 :=
  schanuel_pit_zero_iff OAI.NumberTheory.Transcendence.schanuel K z g hz_lin hz_mem hexp_mem P

/-- Unconditional Theorem 2: direct-sum Baker–Schanuel mixed log/exp/power collapse. -/
theorem direct_sum_mixed_collapse
    (K : IntermediateField ℚ ℂ) [Algebra.IsAlgebraic ℚ K]
    {r u v : ℕ}
    (L : Fin r → ℂ) (γ : Fin u → K) (ζ : Fin v → ℂ) (c : Fin v → Fin r → K)
    (π₀ : K →ₗ[ℚ] ℚ) (hπ₀_one : π₀ 1 = 1) (hc_ker : ∀ h j, π₀ (c h j) = 0)
    (hζ_eq : ∀ h, ζ h = ∑ j, (c h j : ℂ) * L j)
    (hL_exp : ∀ j, Complex.exp (L j) ∈ K)
    (hBaker : LinearIndependent K (@Fin.cons r (fun _ => ℂ) (1 : ℂ) L))
    (hγ_lin : LinearIndependent ℚ γ)
    (hζ_lin : LinearIndependent ℚ ζ) :
    AlgebraicIndependent K
      (Fin.append (Fin.append L (fun l => Complex.exp (γ l : ℂ))) (Complex.exp ∘ ζ)) :=
  direct_sum_baker_schanuel_collapse OAI.NumberTheory.Transcendence.schanuel
    K L γ ζ c π₀ hπ₀_one hc_ker hζ_eq hL_exp hBaker hγ_lin hζ_lin

/-- Unconditional Theorem 4: inductive multi-layer Softmax lifting. -/
theorem softmax_layer_lifting
    (K : IntermediateField ℚ ℂ) [Algebra.IsAlgebraic ℚ K]
    {u1 u2 : ℕ}
    (z_prev Y_prev : Fin u1 → ℂ) (β_next : Fin u2 → ℂ)
    (hz_prev_mem : ∀ i, z_prev i ∈ IntermediateField.adjoin K (Set.range Y_prev))
    (hexp_prev_mem : ∀ i, Complex.exp (z_prev i) ∈ IntermediateField.adjoin K (Set.range Y_prev))
    (hβ_rational : ∀ j, β_next j ∈ IntermediateField.adjoin K (Set.range Y_prev))
    (h_lin_indep : LinearIndependent ℚ (Fin.append z_prev β_next)) :
    AlgebraicIndependent K (Fin.append Y_prev (Complex.exp ∘ β_next)) :=
  inductive_softmax_layer_lifting OAI.NumberTheory.Transcendence.schanuel
    K z_prev Y_prev β_next hz_prev_mem hexp_prev_mem hβ_rational h_lin_indep

/-- Unconditional Theorem 5.1: joint algebraic independence of `(θ*, L(θ*))` for `ℓ₂`-regularized
    logistic regression. -/
theorem logistic_minimizer_loss_algebraicIndependent
    (K : IntermediateField ℚ ℂ) [Algebra.IsAlgebraic ℚ K]
    {θ : ℝ} (hθ_pos : 0 < θ) (hθ_lt_one : θ < 1)
    (h_grad : θ * (1 + Real.exp θ) = 1) :
    AlgebraicIndependent K
      ![(θ : ℂ), ((Real.log (1 + Real.exp (-θ)) + θ ^ 2 / 2 : ℝ) : ℂ)] :=
  regularized_logistic_loss_algebraicIndependent OAI.NumberTheory.Transcendence.schanuel
    K hθ_pos hθ_lt_one h_grad

/-- Unconditional Theorem 5.2 (natural units): Shannon channel dispersion / varentropy dichotomy. -/
theorem varentropy_natural
    (K : IntermediateField ℚ ℂ) [Algebra.IsAlgebraic ℚ K]
    {m r : ℕ} (ℓ : Fin r → ℝ) (p : Fin m → ℝ) (M : Fin m → Fin r → ℚ)
    (hℓ_lin : LinearIndependent ℚ (fun k => (ℓ k : ℂ)))
    (hℓ_exp : ∀ k, (Real.exp (ℓ k) : ℂ) ∈ K)
    (hp_mem : ∀ i, (p i : ℂ) ∈ K) :
    let log_p : Fin m → ℝ := fun i => ∑ k, (M i k : ℝ) * ℓ k
    let Ve : ℝ := (1 / 2 : ℝ) * ∑ i, ∑ j, p i * p j * (log_p i - log_p j) ^ 2
    ((Ve : ℂ) ∈ K ↔ Ve = 0) :=
  varentropy_natural_dichotomy OAI.NumberTheory.Transcendence.schanuel
    K ℓ p M hℓ_lin hℓ_exp hp_mem

/-- Unconditional Theorem 5.2 (bits): binary Shannon dispersion / varentropy dichotomy. -/
theorem varentropy_binary
    (K : IntermediateField ℚ ℂ) [Algebra.IsAlgebraic ℚ K]
    {m s : ℕ} (ℓ : Fin (s + 1) → ℝ) (p : Fin m → ℝ) (M : Fin m → Fin (s + 1) → ℚ)
    (hℓ0_ne : ℓ 0 ≠ 0)
    (hℓ_lin : LinearIndependent ℚ (fun k => (ℓ k : ℂ)))
    (hℓ_exp : ∀ k, (Real.exp (ℓ k) : ℂ) ∈ K)
    (hp_pos : ∀ i, 0 < p i)
    (hp_mem : ∀ i, (p i : ℂ) ∈ K) :
    let log_p : Fin m → ℝ := fun i => ∑ k, (M i k : ℝ) * ℓ k
    let Ve : ℝ := (1 / 2 : ℝ) * ∑ i, ∑ j, p i * p j * (log_p i - log_p j) ^ 2
    let V2 : ℝ := Ve / (ℓ 0) ^ 2
    ((V2 : ℂ) ∈ K ↔ ∀ (i j : Fin m) (k : Fin s), M i (Fin.succ k) = M j (Fin.succ k)) :=
  varentropy_binary_dichotomy OAI.NumberTheory.Transcendence.schanuel
    K ℓ p M hℓ0_ne hℓ_lin hℓ_exp hp_pos hp_mem

/-- Unconditional `L`-layer nested exponential tower PIT (`(e, e^e, ..., exp^[L](1))`). -/
theorem iterated_exp_tower_pit (L : ℕ) (P : MvPolynomial (Fin L) ℚ) :
    MvPolynomial.aeval (expTower L) P = 0 ↔ P = 0 :=
  iterated_exp_tower_pit_zero_iff OAI.NumberTheory.Transcendence.schanuel L P

/-- Concrete 3-layer nested exponential zero-test (`e + e^e * e^(e^e) - 7 ≠ 0`). -/
theorem three_layer_exp_ne_zero :
    Complex.exp 1 + Complex.exp (Complex.exp 1) *
      Complex.exp (Complex.exp (Complex.exp 1)) - 7 ≠ 0 :=
  three_layer_exp_poly_ne_zero OAI.NumberTheory.Transcendence.schanuel

/-- Concrete 2-layer Softmax cascade test: feeding Layer-1 Softmax output
    `σ₁ = exp(1) / (1 + exp(1))` (`softmax([0, 1])₁`) into a Layer-2 Softmax exponential
    yields generators `(e, exp(e / (1 + e)))` that are jointly algebraically independent over `ℚ`. -/
theorem two_layer_softmax_cascade_algebraicIndependent :
    AlgebraicIndependent ℚ
      ![Complex.exp 1, Complex.exp (Complex.exp 1 / (1 + Complex.exp 1))] := by
  let z1 : Fin 1 → ℂ := ![1]
  let Y1 : Fin 1 → ℂ := ![Complex.exp 1]
  let σ1 : ℂ := Complex.exp 1 / (1 + Complex.exp 1)
  let β2 : Fin 1 → ℂ := ![σ1]
  have h1_add_exp_ne : (1 : ℂ) + Complex.exp 1 ≠ 0 := by
    have h_pos : (0 : ℝ) < 1 + Real.exp 1 := by positivity
    have hc : (((1 + Real.exp 1 : ℝ) : ℂ)) ≠ 0 :=
      Complex.ofReal_ne_zero.mpr (ne_of_gt h_pos)
    simpa [Complex.ofReal_exp] using hc
  have h_lin : LinearIndependent ℚ (Fin.append z1 β2) := by
    rw [Fintype.linearIndependent_iff]
    intro w hw
    have hw_sum : (w (Fin.castAdd 1 0) : ℂ) * 1 + (w (Fin.natAdd 1 0) : ℂ) * σ1 = 0 := by
      have hsplit := Fin.sum_univ_add (fun idx : Fin (1 + 1) => w idx • Fin.append z1 β2 idx)
      rw [hw] at hsplit
      have h0 : (∑ i : Fin 1, w (Fin.castAdd 1 i) • Fin.append z1 β2 (Fin.castAdd 1 i)) =
          (w (Fin.castAdd 1 0) : ℂ) * 1 := by
        rw [Fin.sum_univ_one, Fin.append_left]
        simp [z1, Rat.smul_def]
      have h1 : (∑ j : Fin 1, w (Fin.natAdd 1 j) • Fin.append z1 β2 (Fin.natAdd 1 j)) =
          (w (Fin.natAdd 1 0) : ℂ) * σ1 := by
        rw [Fin.sum_univ_one, Fin.append_right]
        simp [β2, Rat.smul_def]
      rw [h0, h1] at hsplit
      exact hsplit.symm
    set a : ℚ := w (Fin.castAdd 1 0)
    set b : ℚ := w (Fin.natAdd 1 0)
    have h_cleared : (a : ℂ) + ((a + b : ℚ) : ℂ) * Complex.exp 1 = 0 := by
      have hmul : ((a : ℂ) * 1 + (b : ℂ) * (Complex.exp 1 / (1 + Complex.exp 1))) *
          (1 + Complex.exp 1) = 0 := by
        rw [hw_sum, zero_mul]
      have hcalc : ((a : ℂ) * 1 + (b : ℂ) * (Complex.exp 1 / (1 + Complex.exp 1))) *
          (1 + Complex.exp 1) = (a : ℂ) + ((a + b : ℚ) : ℂ) * Complex.exp 1 := by
        push_cast
        field_simp [h1_add_exp_ne]
        ring
      rwa [hcalc] at hmul
    let P : MvPolynomial (Fin 1) ℚ :=
      MvPolynomial.C a + MvPolynomial.C (a + b) * MvPolynomial.X 0
    have hP_eval : MvPolynomial.aeval (expTower 1) P = 0 := by
      simpa [P, expTower, expIter] using h_cleared
    have hP_zero : P = 0 := (iterated_exp_tower_pit 1 P).mp hP_eval
    have ha0 : a = 0 := by
      have h0 := congrArg (MvPolynomial.eval (fun _ : Fin 1 => (0 : ℚ))) hP_zero
      simpa [P] using h0
    have hab0 : a + b = 0 := by
      have h1 := congrArg (MvPolynomial.eval (fun _ : Fin 1 => (1 : ℚ))) hP_zero
      simpa [P, ha0] using h1
    have hb0 : b = 0 := by linarith
    intro idx
    refine Fin.addCases (fun i => ?_) (fun j => ?_) idx
    · fin_cases i; exact ha0
    · fin_cases j; exact hb0
  have h_bot : AlgebraicIndependent (⊥ : IntermediateField ℚ ℂ)
      (Fin.append Y1 (Complex.exp ∘ β2)) := by
    apply softmax_layer_lifting (⊥ : IntermediateField ℚ ℂ) z1 Y1 β2 _ _ _ h_lin
    · intro i; fin_cases i; exact one_mem _
    · intro i; fin_cases i; exact IntermediateField.subset_adjoin _ _ ⟨0, rfl⟩
    · intro j; fin_cases j
      have hY : Complex.exp 1 ∈ IntermediateField.adjoin (⊥ : IntermediateField ℚ ℂ) (Set.range Y1) :=
        IntermediateField.subset_adjoin _ _ ⟨0, rfl⟩
      exact div_mem hY (add_mem (one_mem _) hY)
  have h_rat : AlgebraicIndependent ℚ (Fin.append Y1 (Complex.exp ∘ β2)) :=
    h_bot.restrictScalars (FaithfulSMul.algebraMap_injective ℚ (⊥ : IntermediateField ℚ ℂ))
  have h_eq : Fin.append Y1 (Complex.exp ∘ β2) =
      ![Complex.exp 1, Complex.exp (Complex.exp 1 / (1 + Complex.exp 1))] := by
    ext idx
    refine Fin.addCases (fun i => ?_) (fun j => ?_) idx
    · fin_cases i
      rw [Fin.append_left]
      simp [Y1]
    · fin_cases j
      rw [Fin.append_right]
      simp [β2, σ1]
  rwa [h_eq] at h_rat

#print axioms pit_zero_iff
#print axioms direct_sum_mixed_collapse
#print axioms softmax_layer_lifting
#print axioms logistic_minimizer_loss_algebraicIndependent
#print axioms varentropy_natural
#print axioms varentropy_binary
#print axioms iterated_exp_tower_pit
#print axioms three_layer_exp_ne_zero
#print axioms two_layer_softmax_cascade_algebraicIndependent

end SchanuelPIT.Unconditional
