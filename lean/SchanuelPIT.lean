import Mathlib.RingTheory.AlgebraicIndependent.TranscendenceBasis
import Mathlib.RingTheory.AlgebraicIndependent.Transcendental
import Mathlib.RingTheory.AlgebraicIndependent.AlgebraicClosure
import Mathlib.FieldTheory.IntermediateField.Adjoin.Basic
import Mathlib.FieldTheory.IntermediateField.Adjoin.Algebra
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Fin.Tuple.Basic

/-!
# Identity Testing via Schanuel's Theorem (Lean 4 Formalization)

Formalization of the algebraic reductions in `paper/fpexp.pdf` on top of Mathlib,
from `SchanuelHypothesis` (`OAI.NumberTheory.Transcendence.schanuel`), with zero `sorry`s
and standard Lean 4 axioms (`propext`, `Classical.choice`, `Quot.sound`):

- `schanuel_master_collapse` & `schanuel_pit_zero_iff` (Lemma 1)
- `direct_sum_baker_schanuel_collapse` (Theorem 2: direct-sum decomposition)
- `inductive_softmax_layer_lifting` (Theorem 4: multi-layer Softmax lifting)
- `regularized_logistic_loss_algebraicIndependent` (Theorem 5.1)
- `varentropy_natural_dichotomy` & `varentropy_binary_dichotomy` (Theorem 5.2)
-/

open scoped Real Complex
open IntermediateField Cardinal AlgebraicIndependent

namespace SchanuelPIT

/-- Verbatim statement of `OAI.NumberTheory.Transcendence.schanuel` (`ComparatorChallenges/Schanuel.lean`). -/
def SchanuelHypothesis : Prop :=
  ∀ (n : ℕ) (z : Fin n → ℂ), LinearIndependent ℚ z →
    (n : Cardinal) ≤ Algebra.trdeg ℚ
      (IntermediateField.adjoin ℚ (Set.range z ∪ Set.range (Complex.exp ∘ z)))

/-! ## 1. Master Transcendence-Degree Collapse & Schwartz–Zippel `coRP` PIT Soundness -/

/-- Opaque-carrier transcendence-basis pigeonhole lemma (avoids `Subalgebra` `let`-unfolding). -/
lemma algebraicIndependent_of_surjective_adjoin
    (F : Type) [Field F] (A : Type) [CommRing A] [IsDomain A] [Algebra F A]
    {n : ℕ} (gA : Fin n → A)
    (h_top : ∀ y : A, y ∈ Algebra.adjoin F (Set.range gA))
    (h_trdeg : (n : Cardinal) ≤ Algebra.trdeg F A) :
    AlgebraicIndependent F gA := by
  have h_alg : Algebra.IsAlgebraic (Algebra.adjoin F (Set.range gA)) A := by
    refine ⟨fun y => ⟨Polynomial.X - Polynomial.C ⟨y, h_top y⟩, Polynomial.X_sub_C_ne_zero _, ?_⟩⟩
    simp
  have h_tb : IsTranscendenceBasis F gA :=
    @Algebra.IsAlgebraic.isTranscendenceBasis_of_le_trdeg_of_finite
      F A _ _ _ _ _ (Fin n) _ gA h_alg (by simpa [Cardinal.mk_fin] using h_trdeg)
  exact h_tb.1

/-- Abstract finite transcendence-degree pigeonhole lemma for `Algebra.adjoin`. -/
lemma algebraicIndependent_of_le_trdeg_algebra_adjoin
    (F : Type) [Field F] {L : Type} [Field L] [Algebra F L]
    {n : ℕ} (g : Fin n → L)
    (h_trdeg : (n : Cardinal) ≤ Algebra.trdeg F (Algebra.adjoin F (Set.range g))) :
    AlgebraicIndependent F g := by
  let gA : Fin n → Algebra.adjoin F (Set.range g) := fun i => ⟨g i, Algebra.subset_adjoin ⟨i, rfl⟩⟩
  have h_le : Algebra.adjoin F (Set.range g) ≤
      (Algebra.adjoin F (Set.range gA)).map (Algebra.adjoin F (Set.range g)).val := by
    rw [Algebra.adjoin_le_iff]
    rintro _ ⟨i, rfl⟩
    exact ⟨gA i, Algebra.subset_adjoin ⟨i, rfl⟩, rfl⟩
  have h_top : ∀ z : Algebra.adjoin F (Set.range g), z ∈ Algebra.adjoin F (Set.range gA) := by
    intro z
    rcases h_le z.2 with ⟨w, hw, hwz⟩
    have : w = z := Subtype.ext hwz
    rwa [← this]
  have h_indA :=
    algebraicIndependent_of_surjective_adjoin F (Algebra.adjoin F (Set.range g)) gA h_top h_trdeg
  exact h_indA.map' (f := (Algebra.adjoin F (Set.range g)).val) Subtype.val_injective

/-- Transcendence degree of `Algebra.adjoin` equals that of `IntermediateField.adjoin`. -/
lemma trdeg_algebra_adjoin_eq (F : Type) [Field F] {L : Type} [Field L] [Algebra F L]
    (s : Set L) :
    Algebra.trdeg F (Algebra.adjoin F s) = Algebra.trdeg F (IntermediateField.adjoin F s) := by
  open scoped IntermediateField.algebraAdjoinAdjoin in
  have h_tower :
      Algebra.trdeg F (Algebra.adjoin F s) +
        Algebra.trdeg (Algebra.adjoin F s) (IntermediateField.adjoin F s) =
      Algebra.trdeg F (IntermediateField.adjoin F s) :=
    trdeg_add_eq F (Algebra.adjoin F s) (A := IntermediateField.adjoin F s)
  open scoped IntermediateField.algebraAdjoinAdjoin in
  have h_zero : Algebra.trdeg (Algebra.adjoin F s) (IntermediateField.adjoin F s) = 0 :=
    trdeg_eq_zero
  rw [h_zero, add_zero] at h_tower
  exact h_tower

/--
**Theorem 1 (`schanuel_master_collapse`):**
Let `K` be any intermediate field of `ℂ / ℚ` that is algebraic over `ℚ`. If `z : Fin n → ℂ` is
`ℚ`-linearly independent and `g : Fin n → ℂ` is an `n`-tuple such that every `z i` and `exp (z i)`
lies in `K(g_1, ..., g_n)`, then `g` is jointly algebraically independent over `K`.
-/
theorem schanuel_master_collapse
    (hSchanuel : SchanuelHypothesis)
    (K : IntermediateField ℚ ℂ) [Algebra.IsAlgebraic ℚ K]
    {n : ℕ} (z g : Fin n → ℂ)
    (hz_lin : LinearIndependent ℚ z)
    (hz_mem : ∀ i, z i ∈ IntermediateField.adjoin K (Set.range g))
    (hexp_mem : ∀ i, Complex.exp (z i) ∈ IntermediateField.adjoin K (Set.range g)) :
    AlgebraicIndependent K g := by
  let Fz := IntermediateField.adjoin ℚ (Set.range z ∪ Set.range (Complex.exp ∘ z))
  let E := IntermediateField.adjoin K (Set.range g)
  have hFz_sub : (Fz : Set ℂ) ⊆ (E : Set ℂ) := by
    change Fz ≤ E.restrictScalars ℚ
    rw [IntermediateField.adjoin_le_iff]
    rintro x (⟨i, rfl⟩ | ⟨i, rfl⟩)
    · exact hz_mem i
    · exact hexp_mem i
  have h_schan : (n : Cardinal) ≤ Algebra.trdeg ℚ Fz := hSchanuel n z hz_lin
  let incl : Fz →ₐ[ℚ] E :=
    { toFun := fun x => ⟨x.1, hFz_sub x.2⟩
      map_one' := rfl
      map_mul' := fun _ _ => rfl
      map_zero' := rfl
      map_add' := fun _ _ => rfl
      commutes' := fun _ => rfl }
  have h_incl_inj : Function.Injective incl := fun _ _ h =>
    Subtype.ext (congrArg (Subtype.val : E → ℂ) h)
  have h_trdeg_E_rat : (n : Cardinal) ≤ Algebra.trdeg ℚ E :=
    h_schan.trans (trdeg_le_of_injective incl h_incl_inj)
  have h_tower : Algebra.trdeg ℚ K + Algebra.trdeg K E = Algebra.trdeg ℚ E :=
    trdeg_add_eq ℚ K (A := E)
  have h_K_zero : Algebra.trdeg ℚ K = 0 := trdeg_eq_zero
  rw [h_K_zero, zero_add] at h_tower
  have h_trdeg_KE : (n : Cardinal) ≤ Algebra.trdeg K E := by
    rwa [h_tower]
  have h_trdeg_KA : (n : Cardinal) ≤ Algebra.trdeg K (Algebra.adjoin K (Set.range g)) := by
    rwa [trdeg_algebra_adjoin_eq K (Set.range g)]
  exact algebraicIndependent_of_le_trdeg_algebra_adjoin K g h_trdeg_KA

/--
**Corollary 1.1 (`schanuel_pit_zero_iff`):**
Exact soundness of `coRP` Schwartz–Zippel zero-testing on Schanuel-collapsed generators:
a polynomial `P ∈ K[X_1, ..., X_n]` vanishes at `g` iff `P = 0` formally.
-/
theorem schanuel_pit_zero_iff
    (hSchanuel : SchanuelHypothesis)
    (K : IntermediateField ℚ ℂ) [Algebra.IsAlgebraic ℚ K]
    {n : ℕ} (z g : Fin n → ℂ)
    (hz_lin : LinearIndependent ℚ z)
    (hz_mem : ∀ i, z i ∈ IntermediateField.adjoin K (Set.range g))
    (hexp_mem : ∀ i, Complex.exp (z i) ∈ IntermediateField.adjoin K (Set.range g))
    (P : MvPolynomial (Fin n) K) :
    MvPolynomial.aeval g P = 0 ↔ P = 0 := by
  have h_ind := schanuel_master_collapse hSchanuel K z g hz_lin hz_mem hexp_mem
  rw [algebraicIndependent_iff] at h_ind
  exact ⟨h_ind P, fun h => by simp [h]⟩

/-- Immediate corollary: `ℚ`-linearly independent logarithms of elements of `Kˣ` are algebraically independent over `K`. -/
theorem logarithms_algebraicIndependent_over_K
    (hSchanuel : SchanuelHypothesis)
    (K : IntermediateField ℚ ℂ) [Algebra.IsAlgebraic ℚ K]
    {r : ℕ} (L : Fin r → ℂ)
    (hL_lin : LinearIndependent ℚ L)
    (hL_exp : ∀ j, Complex.exp (L j) ∈ K) :
    AlgebraicIndependent K L := by
  apply schanuel_master_collapse hSchanuel K L L hL_lin
  · intro j
    exact IntermediateField.subset_adjoin K (Set.range L) ⟨j, rfl⟩
  · intro j
    exact (IntermediateField.adjoin K (Set.range L)).algebraMap_mem ⟨Complex.exp (L j), hL_exp j⟩

/-! ## 2. Inductive Schanuel Lifting for Multi-Layer Softmax Self-Attention (Theorem II.1) -/

theorem inductive_softmax_layer_lifting
    (hSchanuel : SchanuelHypothesis)
    (K : IntermediateField ℚ ℂ) [Algebra.IsAlgebraic ℚ K]
    {u1 u2 : ℕ} (z_prev Y_prev : Fin u1 → ℂ) (β_next : Fin u2 → ℂ)
    (hz_prev_mem : ∀ i, z_prev i ∈ IntermediateField.adjoin K (Set.range Y_prev))
    (hexp_prev_mem : ∀ i, Complex.exp (z_prev i) ∈ IntermediateField.adjoin K (Set.range Y_prev))
    (hβ_rational : ∀ j, β_next j ∈ IntermediateField.adjoin K (Set.range Y_prev))
    (h_lin_indep : LinearIndependent ℚ (Fin.append z_prev β_next)) :
    AlgebraicIndependent K (Fin.append Y_prev (Complex.exp ∘ β_next)) := by
  set g := Fin.append Y_prev (Complex.exp ∘ β_next)
  set z := Fin.append z_prev β_next
  have h_sub : IntermediateField.adjoin K (Set.range Y_prev) ≤
      IntermediateField.adjoin K (Set.range g) := by
    rw [IntermediateField.adjoin_le_iff]
    rintro _ ⟨i, rfl⟩
    apply IntermediateField.subset_adjoin
    exact ⟨Fin.castAdd u2 i, by simp [g, Fin.append_left]⟩
  apply schanuel_master_collapse hSchanuel K z g h_lin_indep
  · intro idx
    refine Fin.addCases (fun i => ?_) (fun j => ?_) idx
    · simpa [z, Fin.append_left] using h_sub (hz_prev_mem i)
    · simpa [z, Fin.append_right] using h_sub (hβ_rational j)
  · intro idx
    refine Fin.addCases (fun i => ?_) (fun j => ?_) idx
    · simpa [z, Fin.append_left] using h_sub (hexp_prev_mem i)
    · apply IntermediateField.subset_adjoin
      refine ⟨Fin.natAdd u1 j, ?_⟩
      simp [g, z, Fin.append_right]

/-! ## 3. Direct-Sum Baker–Schanuel Mixed Log-Exp-Power Collapse (Theorem I.1) -/

theorem direct_sum_baker_linearIndependent
    (K : IntermediateField ℚ ℂ)
    {r u v : ℕ}
    (L : Fin r → ℂ)
    (γ : Fin u → K)
    (ζ : Fin v → ℂ)
    (c : Fin v → Fin r → K)
    (π₀ : K →ₗ[ℚ] ℚ)
    (hπ₀_one : π₀ 1 = 1)
    (hc_ker : ∀ h j, π₀ (c h j) = 0)
    (hζ_eq : ∀ h, ζ h = ∑ j, (c h j : ℂ) * L j)
    (hBaker : LinearIndependent K (@Fin.cons r (fun _ => ℂ) (1 : ℂ) L))
    (hγ_lin : LinearIndependent ℚ γ)
    (hζ_lin : LinearIndependent ℚ ζ) :
    LinearIndependent ℚ (Fin.append (Fin.append L (fun l => (γ l : ℂ))) ζ) := by
  set Z := Fin.append (Fin.append L (fun l => (γ l : ℂ))) ζ
  rw [Fintype.linearIndependent_iff]
  intro w hw
  let wL : Fin r → ℚ := fun j => w (Fin.castAdd v (Fin.castAdd u j))
  let wγ : Fin u → ℚ := fun l => w (Fin.castAdd v (Fin.natAdd r l))
  let wζ : Fin v → ℚ := fun h => w (Fin.natAdd (r + u) h)
  have h_sum_split :
      (∑ idx : Fin ((r + u) + v), w idx • Z idx) =
      ((∑ j : Fin r, wL j • L j) + (∑ l : Fin u, wγ l • (γ l : ℂ))) + (∑ h : Fin v, wζ h • ζ h) := by
    have hs1 : (∑ idx : Fin ((r + u) + v), w idx • Z idx) =
        (∑ idx1 : Fin (r + u), w (Fin.castAdd v idx1) • Z (Fin.castAdd v idx1)) +
        (∑ h : Fin v, w (Fin.natAdd (r + u) h) • Z (Fin.natAdd (r + u) h)) :=
      Fin.sum_univ_add (fun idx => w idx • Z idx)
    have hs2 : (∑ idx1 : Fin (r + u), w (Fin.castAdd v idx1) • Z (Fin.castAdd v idx1)) =
        (∑ j : Fin r, wL j • L j) + (∑ l : Fin u, wγ l • (γ l : ℂ)) := by
      rw [Fin.sum_univ_add]
      congr 1
      · refine Finset.sum_congr rfl (fun j _ => ?_)
        simp [Z, wL, Fin.append_left]
      · refine Finset.sum_congr rfl (fun l _ => ?_)
        simp [Z, wγ, Fin.append_left, Fin.append_right]
    have hs3 : (∑ h : Fin v, w (Fin.natAdd (r + u) h) • Z (Fin.natAdd (r + u) h)) =
        (∑ h : Fin v, wζ h • ζ h) := by
      refine Finset.sum_congr rfl (fun h _ => ?_)
      simp [Z, wζ, Fin.append_right]
    rw [hs1, hs2, hs3]
  rw [h_sum_split] at hw
  let coeffK : Fin (r + 1) → K :=
    @Fin.cons r (fun _ => K) (∑ l, wγ l • γ l) (fun j => (wL j : K) + ∑ h, wζ h • c h j)
  let baseL : Fin (r + 1) → ℂ := @Fin.cons r (fun _ => ℂ) (1 : ℂ) L
  have hK_rel : ∑ idx : Fin (r + 1), coeffK idx • baseL idx = 0 := by
    rw [Fin.sum_univ_succ]
    simp only [coeffK, baseL, Fin.cons_zero, Fin.cons_succ]
    change ((∑ l, wγ l • γ l : K) : ℂ) * 1 +
      ∑ j, (((wL j : K) + ∑ h, wζ h • c h j : K) : ℂ) * L j = 0
    have h1 : ((∑ l, wγ l • γ l : K) : ℂ) * 1 = ∑ l, wγ l • (γ l : ℂ) := by
      simp [Rat.smul_def]
    have h2 : ∑ j, (((wL j : K) + ∑ h, wζ h • c h j : K) : ℂ) * L j =
        (∑ j, wL j • L j) + (∑ h, wζ h • ζ h) := by
      simp only [hζ_eq, Rat.smul_def]
      push_cast
      calc
        ∑ j, ((wL j : ℂ) + ∑ h, (wζ h : ℂ) * (c h j : ℂ)) * L j
            = (∑ j, (wL j : ℂ) * L j) + ∑ j, ∑ h, (wζ h : ℂ) * (c h j : ℂ) * L j := by
              rw [← Finset.sum_add_distrib]
              refine Finset.sum_congr rfl (fun j _ => ?_)
              rw [add_mul, Finset.sum_mul]
        _ = (∑ j, (wL j : ℂ) * L j) + ∑ h, (wζ h : ℂ) * ∑ j, (c h j : ℂ) * L j := by
              congr 1
              rw [Finset.sum_comm]
              refine Finset.sum_congr rfl (fun h _ => ?_)
              rw [Finset.mul_sum]
              refine Finset.sum_congr rfl (fun j _ => by ring)
    rw [h1, h2]
    linear_combination hw
  have hBaker_iff := Fintype.linearIndependent_iff.mp hBaker coeffK hK_rel
  have hγ_zero : ∑ l, wγ l • γ l = 0 := hBaker_iff 0
  have hwγ_all : ∀ l, wγ l = 0 := Fintype.linearIndependent_iff.mp hγ_lin wγ hγ_zero
  have hwL_all : ∀ j, wL j = 0 := by
    intro j
    have hj : (wL j : K) + ∑ h, wζ h • c h j = 0 := hBaker_iff (Fin.succ j)
    have hπ := congrArg π₀ hj
    simp only [map_add, map_sum, map_smul, hc_ker, smul_zero, Finset.sum_const_zero, add_zero,
      map_zero] at hπ
    have h_rat : π₀ (wL j : K) = wL j := by
      have : (wL j : K) = wL j • (1 : K) := by simp [Rat.smul_def]
      rw [this, map_smul, hπ₀_one, smul_eq_mul, mul_one]
    rwa [h_rat] at hπ
  have hζ_sum_zero : ∑ h, wζ h • ζ h = 0 := by
    have hL_sum : ∑ j, wL j • L j = 0 := by simp [hwL_all]
    have hγ_sum : ∑ l, wγ l • (γ l : ℂ) = 0 := by simp [hwγ_all]
    rw [hL_sum, hγ_sum, add_zero, zero_add] at hw
    exact hw
  have hwζ_all : ∀ h, wζ h = 0 := Fintype.linearIndependent_iff.mp hζ_lin wζ hζ_sum_zero
  intro idx
  refine Fin.addCases (fun idx1 => ?_) (fun h => hwζ_all h) idx
  refine Fin.addCases (fun j => hwL_all j) (fun l => hwγ_all l) idx1

theorem direct_sum_baker_schanuel_collapse
    (hSchanuel : SchanuelHypothesis)
    (K : IntermediateField ℚ ℂ) [Algebra.IsAlgebraic ℚ K]
    {r u v : ℕ}
    (L : Fin r → ℂ)
    (γ : Fin u → K)
    (ζ : Fin v → ℂ)
    (c : Fin v → Fin r → K)
    (π₀ : K →ₗ[ℚ] ℚ)
    (hπ₀_one : π₀ 1 = 1)
    (hc_ker : ∀ h j, π₀ (c h j) = 0)
    (hζ_eq : ∀ h, ζ h = ∑ j, (c h j : ℂ) * L j)
    (hL_exp : ∀ j, Complex.exp (L j) ∈ K)
    (hBaker : LinearIndependent K (@Fin.cons r (fun _ => ℂ) (1 : ℂ) L))
    (hγ_lin : LinearIndependent ℚ γ)
    (hζ_lin : LinearIndependent ℚ ζ) :
    AlgebraicIndependent K
      (Fin.append (Fin.append L (fun l => Complex.exp (γ l : ℂ))) (Complex.exp ∘ ζ)) := by
  set Z := Fin.append (Fin.append L (fun l => (γ l : ℂ))) ζ
  set G := Fin.append (Fin.append L (fun l => Complex.exp (γ l : ℂ))) (Complex.exp ∘ ζ)
  have hZ_lin : LinearIndependent ℚ Z :=
    direct_sum_baker_linearIndependent K L γ ζ c π₀ hπ₀_one hc_ker hζ_eq hBaker hγ_lin hζ_lin
  have hL_in_G : ∀ j, L j ∈ IntermediateField.adjoin K (Set.range G) := by
    intro j
    apply IntermediateField.subset_adjoin
    exact ⟨Fin.castAdd v (Fin.castAdd u j), by simp [G, Fin.append_left]⟩
  apply schanuel_master_collapse hSchanuel K Z G hZ_lin
  · intro idx
    refine Fin.addCases (fun idx1 => ?_) (fun h => ?_) idx
    · refine Fin.addCases (fun j => ?_) (fun l => ?_) idx1
      · simpa [Z, Fin.append_left] using hL_in_G j
      · simpa [Z, Fin.append_left, Fin.append_right] using
          (IntermediateField.adjoin K (Set.range G)).algebraMap_mem (γ l)
    · simp only [Z, Fin.append_right, hζ_eq]
      apply Subalgebra.sum_mem (IntermediateField.adjoin K (Set.range G)).toSubalgebra
      intro j _
      apply Subalgebra.mul_mem (IntermediateField.adjoin K (Set.range G)).toSubalgebra
      · exact (IntermediateField.adjoin K (Set.range G)).algebraMap_mem (c h j)
      · exact hL_in_G j
  · intro idx
    refine Fin.addCases (fun idx1 => ?_) (fun h => ?_) idx
    · refine Fin.addCases (fun j => ?_) (fun l => ?_) idx1
      · simpa [Z, Fin.append_left] using
          (IntermediateField.adjoin K (Set.range G)).algebraMap_mem ⟨Complex.exp (L j), hL_exp j⟩
      · apply IntermediateField.subset_adjoin
        exact ⟨Fin.castAdd v (Fin.natAdd r l), by simp [G, Z, Fin.append_left, Fin.append_right]⟩
    · apply IntermediateField.subset_adjoin
      exact ⟨Fin.natAdd (r + u) h, by simp [G, Z, Fin.append_right]⟩

/-! ## 4. Algebraic Independence of `ℓ₂`-Regularized Logistic Regression Loss (Theorem II.2) -/

lemma regularized_logistic_theta_algebraicIndependent
    (hSchanuel : SchanuelHypothesis)
    {θ : ℝ} (hθ_pos : 0 < θ) (hθ_opt : θ * (1 + Real.exp θ) = 1) :
    AlgebraicIndependent ℚ ![(θ : ℂ)] := by
  have hθ_ne : (θ : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr (ne_of_gt hθ_pos)
  have h_lin1 : LinearIndependent ℚ ![(θ : ℂ)] := by
    rw [Fintype.linearIndependent_iff]
    intro g hg i
    fin_cases i
    simp only [Fin.sum_univ_one, Matrix.cons_val_zero, Rat.smul_def] at hg
    rcases mul_eq_zero.mp hg with hq | hθc
    · exact Rat.cast_eq_zero.mp hq
    · exact absurd hθc hθ_ne
  have hexp_eq : Complex.exp (θ : ℂ) = (1 - (θ : ℂ)) / (θ : ℂ) := by
    rw [← Complex.ofReal_exp]
    have h_real : Real.exp θ = (1 - θ) / θ := by
      have hne : θ ≠ 0 := ne_of_gt hθ_pos
      field_simp [hne]
      linarith
    rw [h_real]
    push_cast
    rfl
  have h_ind_bot : AlgebraicIndependent (⊥ : IntermediateField ℚ ℂ) ![(θ : ℂ)] := by
    apply schanuel_master_collapse hSchanuel (⊥ : IntermediateField ℚ ℂ) ![(θ : ℂ)] ![(θ : ℂ)] h_lin1
    · intro i
      fin_cases i
      exact IntermediateField.subset_adjoin _ _ ⟨0, rfl⟩
    · intro i
      fin_cases i
      change Complex.exp (θ : ℂ) ∈ IntermediateField.adjoin (⊥ : IntermediateField ℚ ℂ) (Set.range ![(θ : ℂ)])
      rw [hexp_eq]
      have hmem : (θ : ℂ) ∈ IntermediateField.adjoin (⊥ : IntermediateField ℚ ℂ) (Set.range ![(θ : ℂ)]) :=
        IntermediateField.subset_adjoin _ _ ⟨0, rfl⟩
      exact div_mem (sub_mem (one_mem _) hmem) hmem
  exact h_ind_bot.restrictScalars (FaithfulSMul.algebraMap_injective ℚ (⊥ : IntermediateField ℚ ℂ))

theorem regularized_logistic_loss_algebraicIndependent
    (hSchanuel : SchanuelHypothesis)
    (K : IntermediateField ℚ ℂ) [Algebra.IsAlgebraic ℚ K]
    {θ : ℝ} (hθ_pos : 0 < θ) (hθ_lt_one : θ < 1)
    (hθ_opt : θ * (1 + Real.exp θ) = 1) :
    let L_star : ℝ := Real.log (1 + Real.exp (-θ)) + θ ^ 2 / 2
    AlgebraicIndependent K ![(θ : ℂ), (L_star : ℂ)] := by
  intro L_star
  have hL_closed : L_star = -θ + θ ^ 2 / 2 - Real.log θ := by
    simp only [L_star]
    have h1 : 1 + Real.exp (-θ) = Real.exp (-θ) / θ := by
      rw [Real.exp_neg]
      have hne : θ ≠ 0 := ne_of_gt hθ_pos
      have hexp_ne : Real.exp θ ≠ 0 := Real.exp_ne_zero θ
      field_simp [hne, hexp_ne]
      linarith
    rw [h1, Real.log_div (Real.exp_ne_zero (-θ)) (ne_of_gt hθ_pos), Real.log_exp]
    ring
  have hθ_algInd := regularized_logistic_theta_algebraicIndependent hSchanuel hθ_pos hθ_opt
  have h_lin2 : LinearIndependent ℚ ![(θ : ℂ), (Real.log θ : ℂ)] := by
    rw [Fintype.linearIndependent_iff]
    intro w hw
    simp only [Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one, Rat.smul_def] at hw
    have hw_real : (w 0 : ℝ) * θ + (w 1 : ℝ) * Real.log θ = 0 := by
      have hcast : (((w 0 : ℝ) * θ + (w 1 : ℝ) * Real.log θ : ℝ) : ℂ) = 0 := by
        push_cast
        exact hw
      exact Complex.ofReal_eq_zero.mp hcast
    set D : ℕ := (w 0).den * (w 1).den
    have hD_pos : (0 : ℝ) < (D : ℝ) :=
      Nat.cast_pos.mpr (Nat.mul_pos (w 0).den_pos (w 1).den_pos)
    let a : ℤ := (w 0).num * ((w 1).den : ℤ)
    let b : ℤ := (w 1).num * ((w 0).den : ℤ)
    have ha_eq : (w 0 : ℝ) * (D : ℝ) = (a : ℝ) := by
      simp only [D, a, Nat.cast_mul, Int.cast_mul, Int.cast_natCast]
      rw [Rat.cast_def (w 0)]
      have hd0 : ((w 0).den : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (w 0).den_nz
      field_simp [hd0]
    have hb_eq : (w 1 : ℝ) * (D : ℝ) = (b : ℝ) := by
      simp only [D, b, Nat.cast_mul, Int.cast_mul, Int.cast_natCast]
      rw [Rat.cast_def (w 1)]
      have hd1 : ((w 1).den : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (w 1).den_nz
      field_simp [hd1]
    have hab_real : (a : ℝ) * θ + (b : ℝ) * Real.log θ = 0 := by
      calc
        (a : ℝ) * θ + (b : ℝ) * Real.log θ
            = ((w 0 : ℝ) * θ + (w 1 : ℝ) * Real.log θ) * (D : ℝ) := by
              rw [← ha_eq, ← hb_eq]; ring
        _ = 0 := by rw [hw_real, zero_mul]
    have h_nonneg_case : ∀ (m n : ℤ), 0 ≤ m → (m : ℝ) * θ + (n : ℝ) * Real.log θ = 0 → m = 0 ∧ n = 0 := by
      intro m n hm hmn
      have hlog_neg : Real.log θ < 0 := Real.log_neg hθ_pos hθ_lt_one
      rcases eq_or_lt_of_le hm with rfl | hm_pos
      · simp only [Int.cast_zero, zero_mul, zero_add, mul_eq_zero] at hmn
        rcases hmn with hn0 | hlog0
        · exact ⟨rfl, Int.cast_eq_zero.mp hn0⟩
        · exact absurd hlog0 (ne_of_lt hlog_neg)
      · have hn_pos : 0 < n := by
          by_contra hn_not_pos
          have hn_le : n ≤ 0 := le_of_not_gt hn_not_pos
          have h1 : 0 < (m : ℝ) * θ := mul_pos (Int.cast_pos.mpr hm_pos) hθ_pos
          have h2 : 0 ≤ (n : ℝ) * Real.log θ :=
            mul_nonneg_of_nonpos_of_nonpos (Int.cast_nonpos.mpr hn_le) (le_of_lt hlog_neg)
          linarith
        lift m to ℕ using le_of_lt hm_pos
        lift n to ℕ using le_of_lt hn_pos
        push_cast at hmn hm_pos hn_pos
        have hexp_one : Real.exp ((m : ℝ) * θ + (n : ℝ) * Real.log θ) = 1 := by
          rw [hmn, Real.exp_zero]
        have hexp_split : Real.exp ((m : ℝ) * θ + (n : ℝ) * Real.log θ) =
            (Real.exp θ) ^ m * θ ^ n := by
          rw [Real.exp_add, Real.exp_natCast_mul, Real.exp_natCast_mul, Real.exp_log hθ_pos]
        have hexp_θ : Real.exp θ = (1 - θ) / θ := by
          have hne : θ ≠ 0 := ne_of_gt hθ_pos
          field_simp [hne]
          linarith
        rw [hexp_split, hexp_θ, div_pow] at hexp_one
        rcases le_or_gt m n with hmn_le | hnm_lt
        · have h_poly_eq : (1 - θ) ^ m * θ ^ (n - m) = 1 := by
            have hθm_ne : θ ^ m ≠ 0 := pow_ne_zero m (ne_of_gt hθ_pos)
            calc
              (1 - θ) ^ m * θ ^ (n - m)
                  = ((1 - θ) ^ m / θ ^ m) * (θ ^ m * θ ^ (n - m)) := by field_simp [hθm_ne]
              _ = ((1 - θ) ^ m / θ ^ m) * θ ^ n := by rw [← pow_add, Nat.add_sub_of_le hmn_le]
              _ = 1 := hexp_one
          have h1_sub_lt : 1 - θ < 1 := by linarith
          have h1_sub_pos : 0 < 1 - θ := by linarith
          have h_pow1_lt : (1 - θ) ^ m < 1 :=
            pow_lt_one₀ (le_of_lt h1_sub_pos) h1_sub_lt (by omega)
          have h_pow2_le : θ ^ (n - m) ≤ 1 := pow_le_one₀ (le_of_lt hθ_pos) (le_of_lt hθ_lt_one)
          have h_prod_lt : (1 - θ) ^ m * θ ^ (n - m) < 1 := by
            calc
              (1 - θ) ^ m * θ ^ (n - m) ≤ (1 - θ) ^ m * 1 :=
                mul_le_mul_of_nonneg_left h_pow2_le (pow_nonneg (le_of_lt h1_sub_pos) m)
              _ = (1 - θ) ^ m := mul_one _
              _ < 1 := h_pow1_lt
          linarith
        · set k : ℕ := m - n
          have hk_pos : 0 < k := Nat.sub_pos_of_lt hnm_lt
          have h_alg_rel : (1 - θ) ^ m - θ ^ k = 0 := by
            have hθn_ne : θ ^ n ≠ 0 := pow_ne_zero n (ne_of_gt hθ_pos)
            have hθm_ne : θ ^ m ≠ 0 := pow_ne_zero m (ne_of_gt hθ_pos)
            have h_eq : (1 - θ) ^ m = θ ^ k := by
              have h_mul1 : (1 - θ) ^ m * θ ^ n = 1 * θ ^ m := by
                refine (div_eq_iff hθm_ne).mp ?_
                calc (1 - θ) ^ m * θ ^ n / θ ^ m = (1 - θ) ^ m / θ ^ m * θ ^ n := by ring
                _ = 1 := hexp_one
              have h_mul : (1 - θ) ^ m * θ ^ n = θ ^ m := by linarith
              have h_split_m : θ ^ m = θ ^ k * θ ^ n := by
                rw [← pow_add, Nat.sub_add_cancel (le_of_lt hnm_lt)]
              rw [h_split_m] at h_mul
              exact mul_right_cancel₀ hθn_ne h_mul
            linarith
          let P : MvPolynomial (Fin 1) ℚ := (1 - MvPolynomial.X 0) ^ m - (MvPolynomial.X 0) ^ k
          have hP_eval_zero : MvPolynomial.aeval ![(θ : ℂ)] P = 0 := by
            simp only [P, map_sub, map_pow, map_one, MvPolynomial.aeval_X, Matrix.cons_val_zero]
            have hc : (((1 - θ) ^ m - θ ^ k : ℝ) : ℂ) = 0 := by rw [h_alg_rel, Complex.ofReal_zero]
            push_cast at hc
            exact hc
          have hP_zero : P = 0 := (algebraicIndependent_iff.mp hθ_algInd) P hP_eval_zero
          have hP_at_0 : MvPolynomial.eval (fun _ : Fin 1 => (0 : ℚ)) P = 1 := by
            simp [P, zero_pow (Nat.ne_of_gt hk_pos)]
          rw [hP_zero, map_zero] at hP_at_0
          norm_num at hP_at_0
    have hab_zero : a = 0 ∧ b = 0 := by
      rcases le_total 0 a with ha_nonneg | ha_nonpos
      · exact h_nonneg_case a b ha_nonneg hab_real
      · have hneg : ((-a : ℤ) : ℝ) * θ + ((-b : ℤ) : ℝ) * Real.log θ = 0 := by
          push_cast; linarith
        rcases h_nonneg_case (-a) (-b) (neg_nonneg.mpr ha_nonpos) hneg with ⟨hna, hnb⟩
        exact ⟨neg_eq_zero.mp hna, neg_eq_zero.mp hnb⟩
    intro i
    fin_cases i
    · have : (w 0 : ℝ) = 0 := by
        have hD_ne : (D : ℝ) ≠ 0 := ne_of_gt hD_pos
        apply mul_right_cancel₀ hD_ne
        rw [ha_eq, hab_zero.1, Int.cast_zero, zero_mul]
      exact Rat.cast_eq_zero.mp this
    · have : (w 1 : ℝ) = 0 := by
        have hD_ne : (D : ℝ) ≠ 0 := ne_of_gt hD_pos
        apply mul_right_cancel₀ hD_ne
        rw [hb_eq, hab_zero.2, Int.cast_zero, zero_mul]
      exact Rat.cast_eq_zero.mp this
  set z := ![(θ : ℂ), (Real.log θ : ℂ)]
  set g := ![(θ : ℂ), (L_star : ℂ)]
  have hθ_in : (θ : ℂ) ∈ IntermediateField.adjoin K (Set.range g) :=
    IntermediateField.subset_adjoin K (Set.range g) ⟨0, rfl⟩
  have hL_in : (L_star : ℂ) ∈ IntermediateField.adjoin K (Set.range g) :=
    IntermediateField.subset_adjoin K (Set.range g) ⟨1, rfl⟩
  apply schanuel_master_collapse hSchanuel K z g h_lin2
  · intro i
    fin_cases i
    · exact hθ_in
    · change (Real.log θ : ℂ) ∈ IntermediateField.adjoin K (Set.range g)
      have h_id : (Real.log θ : ℂ) = -(θ : ℂ) + (θ : ℂ) ^ 2 / 2 - (L_star : ℂ) := by
        have h_real_id : Real.log θ = -θ + θ ^ 2 / 2 - L_star := by linarith [hL_closed]
        have hc := congrArg (fun x : ℝ => (x : ℂ)) h_real_id
        push_cast at hc
        exact hc
      rw [h_id]
      have h2_mem : (2 : ℂ) ∈ IntermediateField.adjoin K (Set.range g) :=
        IntermediateField.natCast_mem _ 2
      exact sub_mem (add_mem (neg_mem hθ_in) (div_mem (pow_mem hθ_in 2) h2_mem)) hL_in
  · intro i
    fin_cases i
    · change Complex.exp (θ : ℂ) ∈ IntermediateField.adjoin K (Set.range g)
      have hexp_eq : Complex.exp (θ : ℂ) = (1 - (θ : ℂ)) / (θ : ℂ) := by
        rw [← Complex.ofReal_exp]
        have h_real : Real.exp θ = (1 - θ) / θ := by
          have hne : θ ≠ 0 := ne_of_gt hθ_pos
          field_simp [hne]
          linarith
        rw [h_real]
        push_cast
        rfl
      rw [hexp_eq]
      exact div_mem (sub_mem (one_mem _) hθ_in) hθ_in
    · change Complex.exp (Real.log θ : ℂ) ∈ IntermediateField.adjoin K (Set.range g)
      rw [← Complex.ofReal_exp, Real.exp_log hθ_pos]
      exact hθ_in

/-! ## 5. Exact Natural & Binary Varentropy Transcendence Dichotomies (Theorem III.2) -/

theorem varentropy_natural_dichotomy
    (hSchanuel : SchanuelHypothesis)
    (K : IntermediateField ℚ ℂ) [Algebra.IsAlgebraic ℚ K]
    {m r : ℕ} (ℓ : Fin r → ℝ) (p : Fin m → ℝ) (M : Fin m → Fin r → ℚ)
    (hℓ_lin : LinearIndependent ℚ (fun k => (ℓ k : ℂ)))
    (hℓ_exp : ∀ k, (Real.exp (ℓ k) : ℂ) ∈ K)
    (hp_mem : ∀ i, (p i : ℂ) ∈ K) :
    let log_p : Fin m → ℝ := fun i => ∑ k, (M i k : ℝ) * ℓ k
    let Ve : ℝ := (1 / 2 : ℝ) * ∑ i, ∑ j, p i * p j * (log_p i - log_p j) ^ 2
    ((Ve : ℂ) ∈ K ↔ Ve = 0) := by
  intro log_p Ve
  constructor
  · intro hVe_mem
    have h_algInd : AlgebraicIndependent K (fun k => (ℓ k : ℂ)) := by
      apply logarithms_algebraicIndependent_over_K hSchanuel K (fun k => (ℓ k : ℂ)) hℓ_lin
      intro k
      simpa [Complex.ofReal_exp] using hℓ_exp k
    let pK : Fin m → K := fun i => ⟨(p i : ℂ), hp_mem i⟩
    let L_poly : Fin m → MvPolynomial (Fin r) K :=
      fun i => ∑ k, MvPolynomial.C (M i k : K) * MvPolynomial.X k
    let Q_V : MvPolynomial (Fin r) K :=
      ∑ i, ∑ j, MvPolynomial.C (pK i * pK j) * (L_poly i - L_poly j) ^ 2
    let cK : K := ⟨(Ve : ℂ), hVe_mem⟩
    let P : MvPolynomial (Fin r) K := Q_V - MvPolynomial.C (2 * cK)
    have hP_eval : MvPolynomial.aeval (fun k => (ℓ k : ℂ)) P = 0 := by
      simp only [P, Q_V, L_poly, map_sub, map_sum, map_mul, map_pow, MvPolynomial.aeval_C,
        MvPolynomial.aeval_X]
      have hQ_eval : (∑ i, ∑ j, (algebraMap (↥K) ℂ (pK i)) * (algebraMap (↥K) ℂ (pK j)) *
          ((∑ k, (algebraMap (↥K) ℂ (M i k : K)) * (ℓ k : ℂ)) -
           (∑ k, (algebraMap (↥K) ℂ (M j k : K)) * (ℓ k : ℂ))) ^ 2) = (2 * Ve : ℂ) := by
        have h_eq : (2 * Ve : ℝ) = ∑ i, ∑ j, p i * p j * (log_p i - log_p j) ^ 2 := by
          simp only [Ve]; ring
        have h_eq_c : ((2 * Ve : ℝ) : ℂ) =
            ((∑ i, ∑ j, p i * p j * (log_p i - log_p j) ^ 2 : ℝ) : ℂ) := congrArg _ h_eq
        push_cast at h_eq_c ⊢
        rw [h_eq_c]
        refine Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl (fun j _ => ?_))
        have hp_i : algebraMap (↥K) ℂ (pK i) = (p i : ℂ) := rfl
        have hp_j : algebraMap (↥K) ℂ (pK j) = (p j : ℂ) := rfl
        have hM_i : (∑ k, (algebraMap (↥K) ℂ (M i k : K)) * (ℓ k : ℂ)) = (log_p i : ℂ) := by
          simp only [log_p]; push_cast; rfl
        have hM_j : (∑ k, (algebraMap (↥K) ℂ (M j k : K)) * (ℓ k : ℂ)) = (log_p j : ℂ) := by
          simp only [log_p]; push_cast; rfl
        rw [hp_i, hp_j, hM_i, hM_j]
      rw [hQ_eval]
      have hc2 : (algebraMap (↥K) ℂ 2) * (algebraMap (↥K) ℂ cK) = (2 * Ve : ℂ) := by
        change (2 : ℂ) * (Ve : ℂ) = (2 * Ve : ℂ)
        ring
      rw [hc2, sub_self]
    have hP_zero : P = 0 := (algebraicIndependent_iff.mp h_algInd) P hP_eval
    have h_at_zero := congrArg (MvPolynomial.aeval (fun _ : Fin r => (0 : ℂ))) hP_zero
    simp only [P, Q_V, L_poly, map_sub, map_sum, map_mul, map_pow, MvPolynomial.aeval_C,
      MvPolynomial.aeval_X, mul_zero, Finset.sum_const_zero, sub_self, ne_eq,
      OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, map_zero] at h_at_zero
    have hc_val : (algebraMap (↥K) ℂ 2) * (algebraMap (↥K) ℂ cK) = 2 * (Ve : ℂ) := rfl
    rw [hc_val] at h_at_zero
    have hVe_c : (Ve : ℂ) = 0 := by linear_combination -h_at_zero / 2
    exact Complex.ofReal_eq_zero.mp hVe_c
  · intro h0
    rw [h0, Complex.ofReal_zero]
    exact zero_mem K

theorem varentropy_binary_dichotomy
    (hSchanuel : SchanuelHypothesis)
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
    ((V2 : ℂ) ∈ K ↔ ∀ (i j : Fin m) (k : Fin s), M i (Fin.succ k) = M j (Fin.succ k)) := by
  intro log_p Ve V2
  constructor
  · intro hV2_mem
    have h_algInd : AlgebraicIndependent K (fun k => (ℓ k : ℂ)) := by
      apply logarithms_algebraicIndependent_over_K hSchanuel K (fun k => (ℓ k : ℂ)) hℓ_lin
      intro k
      simpa [Complex.ofReal_exp] using hℓ_exp k
    let pK : Fin m → K := fun i => ⟨(p i : ℂ), hp_mem i⟩
    let L_poly : Fin m → MvPolynomial (Fin (s + 1)) K :=
      fun i => ∑ k, MvPolynomial.C (M i k : K) * MvPolynomial.X k
    let Q_V : MvPolynomial (Fin (s + 1)) K :=
      ∑ i, ∑ j, MvPolynomial.C (pK i * pK j) * (L_poly i - L_poly j) ^ 2
    let cK : K := ⟨(V2 : ℂ), hV2_mem⟩
    let P_bin : MvPolynomial (Fin (s + 1)) K :=
      Q_V - MvPolynomial.C (2 * cK) * (MvPolynomial.X 0) ^ 2
    have hP_eval : MvPolynomial.aeval (fun k => (ℓ k : ℂ)) P_bin = 0 := by
      simp only [P_bin, Q_V, L_poly, map_sub, map_sum, map_mul, map_pow, MvPolynomial.aeval_C,
        MvPolynomial.aeval_X]
      have h_ve_v2 : (2 * Ve : ℝ) = 2 * V2 * (ℓ 0) ^ 2 := by
        simp only [V2]
        have hsq : (ℓ 0) ^ 2 ≠ 0 := pow_ne_zero 2 hℓ0_ne
        field_simp [hsq]
      have hQ_eval : (∑ i, ∑ j, (algebraMap (↥K) ℂ (pK i)) * (algebraMap (↥K) ℂ (pK j)) *
          ((∑ k, (algebraMap (↥K) ℂ (M i k : K)) * (ℓ k : ℂ)) -
           (∑ k, (algebraMap (↥K) ℂ (M j k : K)) * (ℓ k : ℂ))) ^ 2) =
          2 * (V2 : ℂ) * (ℓ 0 : ℂ) ^ 2 := by
        have h_eq : ∑ i, ∑ j, p i * p j * (log_p i - log_p j) ^ 2 = 2 * V2 * (ℓ 0) ^ 2 := by
          linarith [show (2 * Ve : ℝ) = ∑ i, ∑ j, p i * p j * (log_p i - log_p j) ^ 2 by
            simp only [Ve]; ring]
        have h_eq_c := congrArg (fun x : ℝ => (x : ℂ)) h_eq
        push_cast at h_eq_c ⊢
        rw [← h_eq_c]
        refine Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl (fun j _ => ?_))
        have hp_i : algebraMap (↥K) ℂ (pK i) = (p i : ℂ) := rfl
        have hp_j : algebraMap (↥K) ℂ (pK j) = (p j : ℂ) := rfl
        have hM_i : (∑ k, (algebraMap (↥K) ℂ (M i k : K)) * (ℓ k : ℂ)) = (log_p i : ℂ) := by
          simp only [log_p]; push_cast; rfl
        have hM_j : (∑ k, (algebraMap (↥K) ℂ (M j k : K)) * (ℓ k : ℂ)) = (log_p j : ℂ) := by
          simp only [log_p]; push_cast; rfl
        rw [hp_i, hp_j, hM_i, hM_j]
      rw [hQ_eval]
      have hc2 : (algebraMap (↥K) ℂ 2) * (algebraMap (↥K) ℂ cK) * (ℓ 0 : ℂ) ^ 2 =
          2 * (V2 : ℂ) * (ℓ 0 : ℂ) ^ 2 := rfl
      rw [hc2, sub_self]
    have hP_zero : P_bin = 0 := (algebraicIndependent_iff.mp h_algInd) P_bin hP_eval
    let g_proj : Fin (s + 1) → ℂ := @Fin.cons s (fun _ => ℂ) 0 (fun k => (ℓ (Fin.succ k) : ℂ))
    have h_proj := congrArg (MvPolynomial.aeval g_proj) hP_zero
    have h_real_sum_zero :
        ∑ i, ∑ j, p i * p j * (∑ k : Fin s, ((M i (Fin.succ k) - M j (Fin.succ k) : ℚ) : ℝ) * ℓ (Fin.succ k)) ^ 2 = 0 := by
      have hc : (((∑ i, ∑ j, p i * p j *
          (∑ k : Fin s, ((M i (Fin.succ k) - M j (Fin.succ k) : ℚ) : ℝ) * ℓ (Fin.succ k)) ^ 2 : ℝ)) : ℂ) = 0 := by
        rw [map_zero] at h_proj
        rw [← h_proj]
        simp only [P_bin, Q_V, L_poly, g_proj, map_sub, map_sum, map_mul, map_pow,
          MvPolynomial.aeval_C, MvPolynomial.aeval_X, Fin.cons_zero,
          zero_pow (by decide : 2 ≠ 0), mul_zero, sub_zero]
        push_cast
        refine Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl (fun j _ => ?_))
        have hp_i : algebraMap (↥K) ℂ (pK i) = (p i : ℂ) := rfl
        have hp_j : algebraMap (↥K) ℂ (pK j) = (p j : ℂ) := rfl
        rw [hp_i, hp_j, Fin.sum_univ_succ, Fin.sum_univ_succ]
        simp only [Fin.cons_zero, Fin.cons_succ, mul_zero, zero_add, ← Finset.sum_sub_distrib]
        congr 2
        refine Finset.sum_congr rfl (fun k _ => ?_)
        have hMk1 : algebraMap (↥K) ℂ (M i k.succ : K) = (M i k.succ : ℂ) := by simp
        have hMk2 : algebraMap (↥K) ℂ (M j k.succ : K) = (M j k.succ : ℂ) := by simp
        rw [hMk1, hMk2]
        ring
      exact Complex.ofReal_eq_zero.mp hc
    intro i j k
    have h_outer := (Finset.sum_eq_zero_iff_of_nonneg (fun i' _ =>
      Finset.sum_nonneg (fun j' _ =>
        mul_nonneg (mul_nonneg (le_of_lt (hp_pos i')) (le_of_lt (hp_pos j'))) (sq_nonneg _)))).mp
      h_real_sum_zero i (Finset.mem_univ i)
    have h_inner := (Finset.sum_eq_zero_iff_of_nonneg (fun j' _ =>
      mul_nonneg (mul_nonneg (le_of_lt (hp_pos i)) (le_of_lt (hp_pos j'))) (sq_nonneg _))).mp
      h_outer j (Finset.mem_univ j)
    have hp_ij_ne : p i * p j ≠ 0 := mul_ne_zero (ne_of_gt (hp_pos i)) (ne_of_gt (hp_pos j))
    have h_sq_zero : (∑ k' : Fin s, ((M i k'.succ - M j k'.succ : ℚ) : ℝ) * ℓ k'.succ) ^ 2 = 0 :=
      (mul_eq_zero.mp h_inner).resolve_left hp_ij_ne
    have h_lin_tail : ∑ k' : Fin s, ((M i k'.succ - M j k'.succ : ℚ) : ℝ) * ℓ k'.succ = 0 :=
      sq_eq_zero_iff.mp h_sq_zero
    let w : Fin (s + 1) → ℚ := @Fin.cons s (fun _ => ℚ) 0 (fun k' => M i k'.succ - M j k'.succ)
    have hw_zero : ∑ idx : Fin (s + 1), w idx • (ℓ idx : ℂ) = 0 := by
      rw [Fin.sum_univ_succ]
      simp only [w, Fin.cons_zero, Fin.cons_succ, zero_smul, zero_add, Rat.smul_def]
      have hc := congrArg (fun x : ℝ => (x : ℂ)) h_lin_tail
      push_cast at hc ⊢
      exact hc
    have hwk := Fintype.linearIndependent_iff.mp hℓ_lin w hw_zero (Fin.succ k)
    simp only [w, Fin.cons_succ] at hwk
    exact sub_eq_zero.mp hwk
  · intro h_cancel
    have hV2_rat : V2 = (1 / 2 : ℝ) * ∑ i, ∑ j, p i * p j * ((M i 0 - M j 0 : ℚ) : ℝ) ^ 2 := by
      have h_diff : ∀ i j, log_p i - log_p j = ((M i 0 - M j 0 : ℚ) : ℝ) * ℓ 0 := by
        intro i j
        simp only [log_p, Fin.sum_univ_succ]
        have h_tail_eq : (∑ k : Fin s, (M i k.succ : ℝ) * ℓ k.succ) =
            (∑ k : Fin s, (M j k.succ : ℝ) * ℓ k.succ) := by
          refine Finset.sum_congr rfl (fun k _ => ?_)
          rw [h_cancel i j k]
        rw [h_tail_eq]
        push_cast
        ring
      simp only [V2, Ve, h_diff]
      have hsq : (ℓ 0) ^ 2 ≠ 0 := pow_ne_zero 2 hℓ0_ne
      have h_pull : (∑ i, ∑ j, p i * p j * (((M i 0 - M j 0 : ℚ) : ℝ) * ℓ 0) ^ 2) =
          (∑ i, ∑ j, p i * p j * ((M i 0 - M j 0 : ℚ) : ℝ) ^ 2) * (ℓ 0) ^ 2 := by
        rw [Finset.sum_mul]
        refine Finset.sum_congr rfl (fun i _ => ?_)
        rw [Finset.sum_mul]
        refine Finset.sum_congr rfl (fun j _ => by ring)
      rw [h_pull]
      field_simp [hsq]
    rw [hV2_rat]
    push_cast
    apply mul_mem (div_mem (one_mem K) (IntermediateField.natCast_mem K 2))
    apply Subalgebra.sum_mem K.toSubalgebra
    intro i _
    apply Subalgebra.sum_mem K.toSubalgebra
    intro j _
    apply mul_mem (mul_mem (hp_mem i) (hp_mem j))
    have hq1 : ((M i 0 : ℚ) : ℂ) ∈ K := K.algebraMap_mem (M i 0)
    have hq2 : ((M j 0 : ℚ) : ℂ) ∈ K := K.algebraMap_mem (M j 0)
    exact pow_mem (sub_mem hq1 hq2) 2

/-! ## 6. Direct Bridge to `OAI.NumberTheory.Transcendence.schanuel` & `L`-Layer Exp-Tower PIT -/

/-- Exact signature of `OAI.NumberTheory.Transcendence.schanuel` in `openai/math`
    (`lean/OAI/NumberTheory/Transcendence/Schanuel.lean`, commit `0a7d702ba75d`). -/
abbrev OAISchanuelType : Prop :=
  ∀ (n : ℕ) (z : Fin n → ℂ), LinearIndependent ℚ z →
    (n : Cardinal) ≤ Algebra.trdeg ℚ (IntermediateField.adjoin ℚ
      (Set.range z ∪ Set.range (Complex.exp ∘ z)))

/-- Kernel definitional equality (`rfl`) between `openai/math`'s `OAI.NumberTheory.Transcendence.schanuel`
    and `SchanuelPIT.SchanuelHypothesis` (zero adapter glue). -/
theorem oai_schanuel_signature_rfl : OAISchanuelType = SchanuelHypothesis := rfl

/-- Special case of `schanuel_master_collapse` directly over `ℚ`. -/
theorem schanuel_collapse_rat
    (hS : OAISchanuelType)
    {n : ℕ} (z g : Fin n → ℂ)
    (hz_lin : LinearIndependent ℚ z)
    (hz_mem : ∀ i, z i ∈ IntermediateField.adjoin ℚ (Set.range g))
    (hexp_mem : ∀ i, Complex.exp (z i) ∈ IntermediateField.adjoin ℚ (Set.range g)) :
    AlgebraicIndependent ℚ g := by
  let Fz := IntermediateField.adjoin ℚ (Set.range z ∪ Set.range (Complex.exp ∘ z))
  let Eg := IntermediateField.adjoin ℚ (Set.range g)
  have hFz_sub : (Fz : Set ℂ) ⊆ (Eg : Set ℂ) := by
    change Fz ≤ Eg
    rw [IntermediateField.adjoin_le_iff]
    rintro x (⟨i, rfl⟩ | ⟨i, rfl⟩)
    · exact hz_mem i
    · exact hexp_mem i
  let incl : Fz →ₐ[ℚ] Eg :=
    { toFun := fun x => ⟨x.1, hFz_sub x.2⟩
      map_one' := rfl
      map_mul' := fun _ _ => rfl
      map_zero' := rfl
      map_add' := fun _ _ => rfl
      commutes' := fun _ => rfl }
  have h_inj : Function.Injective incl := fun _ _ h =>
    Subtype.ext (congrArg (Subtype.val : Eg → ℂ) h)
  have h_trdeg : (n : Cardinal) ≤ Algebra.trdeg ℚ Eg :=
    (hS n z hz_lin).trans (trdeg_le_of_injective incl h_inj)
  rw [← trdeg_algebra_adjoin_eq ℚ (Set.range g)] at h_trdeg
  exact algebraicIndependent_of_le_trdeg_algebra_adjoin ℚ g h_trdeg

/-- Iterated exponential constants `E_0 = 1`, `E_{k+1} = exp(E_k)` (`1, e, e^e, e^{e^e}, ...`). -/
noncomputable def expIter : ℕ → ℂ
  | 0 => 1
  | k + 1 => Complex.exp (expIter k)

/-- The `L`-layer nested exponential tower `(e, e^e, ..., exp^[L](1))`. -/
noncomputable def expTower (L : ℕ) : Fin L → ℂ :=
  fun i => expIter (i.val + 1)

/-- End-to-end test wired to `OAISchanuelType`: for every depth `L : ℕ`, the entire `L`-layer
    nested exponential tower `(e, e^e, e^{e^e}, ..., exp^[L](1))` is jointly algebraically
    independent over `ℚ`. -/
theorem iterated_exp_tower_algebraicIndependent
    (oai_schanuel : OAISchanuelType) (L : ℕ) :
    AlgebraicIndependent ℚ (expTower L) := by
  induction L with
  | zero =>
    rw [algebraicIndependent_iff]
    intro p hp
    have hp_const : p = MvPolynomial.C (MvPolynomial.constantCoeff p) := by
      ext m
      rw [Subsingleton.elim m 0, MvPolynomial.coeff_C]
      simp [MvPolynomial.constantCoeff]
    rw [hp_const, MvPolynomial.aeval_C] at hp
    have hc : MvPolynomial.constantCoeff p = 0 :=
      (RingHom.injective (algebraMap ℚ ℂ)) (by simpa using hp)
    rw [hp_const, hc, map_zero]
  | succ L ih =>
    let z : Fin (L + 1) → ℂ := @Fin.cons L (fun _ => ℂ) (1 : ℂ) (expTower L)
    have hz_lin : LinearIndependent ℚ z := by
      rw [Fintype.linearIndependent_iff]
      intro w hw
      let P : MvPolynomial (Fin L) ℚ :=
        MvPolynomial.C (w 0) + ∑ i : Fin L, MvPolynomial.C (w i.succ) * MvPolynomial.X i
      have hP_eval : MvPolynomial.aeval (expTower L) P = 0 := by
        simp only [P, map_add, map_sum, map_mul, MvPolynomial.aeval_C, MvPolynomial.aeval_X]
        have h_sum := hw
        rw [Fin.sum_univ_succ] at h_sum
        simpa [z, Fin.cons_zero, Fin.cons_succ, Rat.smul_def] using h_sum
      have hP_zero : P = 0 := (algebraicIndependent_iff.mp ih) P hP_eval
      have hw0 : w 0 = 0 := by
        have h0 := congrArg MvPolynomial.constantCoeff hP_zero
        simpa [P, map_add, map_sum, map_mul] using h0
      intro idx
      refine Fin.cases hw0 (fun j => ?_) idx
      have hj := congrArg
        (MvPolynomial.eval (fun i : Fin L => if i = j then (1 : ℚ) else 0)) hP_zero
      simpa [P, hw0, map_add, map_sum, map_mul] using hj
    apply schanuel_collapse_rat oai_schanuel z (expTower (L + 1)) hz_lin
    · intro idx
      refine Fin.cases ?_ (fun i => ?_) idx
      · simp [z]
      · apply IntermediateField.subset_adjoin
        refine ⟨i.castSucc, ?_⟩
        simp [z, expTower]
    · intro idx
      refine Fin.cases ?_ (fun i => ?_) idx
      · apply IntermediateField.subset_adjoin
        refine ⟨0, ?_⟩
        simp [z, expTower, expIter]
      · apply IntermediateField.subset_adjoin
        refine ⟨i.succ, ?_⟩
        simp [z, expTower, expIter]

/-- End-to-end PIT zero-testing theorem for arbitrary `L`-layer nested exponential towers
    wired directly to `OAI.NumberTheory.Transcendence.schanuel`. -/
theorem iterated_exp_tower_pit_zero_iff
    (oai_schanuel : OAISchanuelType) (L : ℕ) (P : MvPolynomial (Fin L) ℚ) :
    MvPolynomial.aeval (expTower L) P = 0 ↔ P = 0 := by
  have h_ind := iterated_exp_tower_algebraicIndependent oai_schanuel L
  rw [algebraicIndependent_iff] at h_ind
  exact ⟨h_ind P, fun h => by simp [h]⟩

/-- Concrete 3-layer nested exponential zero-test wired to `OAI.NumberTheory.Transcendence.schanuel`:
    proving `e + e^e * e^(e^e) - 7 ≠ 0` reduces directly to evaluating `X_0 + X_1 * X_2 - 7` at `0`. -/
theorem three_layer_exp_poly_ne_zero (oai_schanuel : OAISchanuelType) :
    Complex.exp 1 + Complex.exp (Complex.exp 1) *
      Complex.exp (Complex.exp (Complex.exp 1)) - 7 ≠ 0 := by
  let P : MvPolynomial (Fin 3) ℚ :=
    MvPolynomial.X 0 + MvPolynomial.X 1 * MvPolynomial.X 2 - MvPolynomial.C 7
  have h_aeval : MvPolynomial.aeval (expTower 3) P =
      Complex.exp 1 + Complex.exp (Complex.exp 1) *
        Complex.exp (Complex.exp (Complex.exp 1)) - 7 := by
    simp [P, expTower, expIter]
  rw [← h_aeval, ne_eq, iterated_exp_tower_pit_zero_iff oai_schanuel 3 P]
  intro hP
  have h_ev := congrArg (MvPolynomial.eval (fun _ : Fin 3 => (0 : ℚ))) hP
  norm_num [P] at h_ev

#print axioms schanuel_master_collapse
#print axioms schanuel_pit_zero_iff
#print axioms inductive_softmax_layer_lifting
#print axioms direct_sum_baker_schanuel_collapse
#print axioms regularized_logistic_loss_algebraicIndependent
#print axioms varentropy_natural_dichotomy
#print axioms varentropy_binary_dichotomy
#print axioms oai_schanuel_signature_rfl
#print axioms iterated_exp_tower_pit_zero_iff
#print axioms three_layer_exp_poly_ne_zero

end SchanuelPIT
