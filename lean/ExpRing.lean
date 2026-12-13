import Lean
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum

/-!
# `exp_ring`: Modular-Guided Decision Tactic for Exponential–Logarithmic Identities

`exp_ring` closes identities over `ℝ` involving `+`, `-`, `*`, `/`, natural powers,
`Real.exp`, `Real.log` (on positive rationals and exponentials), `Real.sinh`, `Real.cosh`,
and `Real.tanh`, including nested exponentials (`Real.exp (Real.exp ...)`):

1. **Fast Cunningham-Chain Modular Pre-Check (`p_0 | p_1 - 1 | ... | p_4 - 1`):**
   Evaluates both sides modulo precomputed 58–85 bit prime chains before proof search,
   refuting non-identities immediately and clustering equivalent nested exponent subtrees
   in `O(1)`.
2. **Kernel Proof Synthesis (`0 sorry`, standard Lean 4 axioms only):**
   - Unfolds hyperbolic functions (`tanh`, `sinh`, `cosh`) and `log (exp _)`.
   - Decomposes positive rational `Real.log` constants onto a pairwise-coprime integer
     basis via Bernstein's factorization-free `ppio` algorithm.
   - Collapses nested `Real.exp` subtrees bottom-up by modular fingerprint classes.
   - Reduces exponent vectors to a unimodular `ℤ`-lattice basis (avoiding high-degree
     polynomial blowup on large multipliers such as `tanh (60000 * x)`), extracts
     integer `Real.log q` prefactors, clears denominators via `field_simp`/`positivity`,
     and closes the polynomial identity with `ring`.
-/

namespace ExpRing

open Lean Meta Elab Tactic

/-! ## 1. Kernel Rewrite Lemmas -/

theorem exp_nat_mul_eq (n : ℕ) (x : ℝ) : Real.exp ((n : ℝ) * x) = (Real.exp x) ^ n := by
  induction n with
  | zero => simp
  | succ k ih =>
    push_cast
    rw [add_mul, one_mul, Real.exp_add, ih, pow_succ]

theorem exp_neg_nat_mul_eq (n : ℕ) (x : ℝ) :
    Real.exp (-((n : ℝ) * x)) = ((Real.exp x) ^ n)⁻¹ := by
  rw [Real.exp_neg, exp_nat_mul_eq]

theorem exp_nat_mul_log {q : ℝ} (hq : 0 < q) (n : ℕ) :
    Real.exp ((n : ℝ) * Real.log q) = q ^ n := by
  rw [exp_nat_mul_eq, Real.exp_log hq]

theorem exp_neg_nat_mul_log {q : ℝ} (hq : 0 < q) (n : ℕ) :
    Real.exp (-((n : ℝ) * Real.log q)) = (q ^ n)⁻¹ := by
  rw [exp_neg_nat_mul_eq, Real.exp_log hq]

theorem exp_add_congr {a b u v : ℝ} (ha : Real.exp a = u) (hb : Real.exp b = v) :
    Real.exp (a + b) = u * v := by
  rw [Real.exp_add, ha, hb]

/-! ## 2. Exact Rational & Factorization-Free Coprime Basis (`ppio`) -/

structure QRat where
  num : Int
  den : Nat
  deriving Repr, BEq, Hashable, Inhabited

namespace QRat

def zero : QRat := ⟨0, 1⟩
def one : QRat := ⟨1, 1⟩

def mkNorm (n : Int) (d : Nat) : QRat :=
  if d == 0 || n == 0 then zero
  else
    let g := Int.gcd n (Int.ofNat d)
    ⟨n / Int.ofNat g, d / g⟩

def ofInt (n : Int) : QRat := ⟨n, 1⟩
def ofNat (n : Nat) : QRat := ⟨Int.ofNat n, 1⟩

def add (a b : QRat) : QRat :=
  mkNorm (a.num * Int.ofNat b.den + b.num * Int.ofNat a.den) (a.den * b.den)

def sub (a b : QRat) : QRat :=
  mkNorm (a.num * Int.ofNat b.den - b.num * Int.ofNat a.den) (a.den * b.den)

def neg (a : QRat) : QRat := ⟨-a.num, a.den⟩

def mul (a b : QRat) : QRat :=
  mkNorm (a.num * b.num) (a.den * b.den)

def div? (a b : QRat) : Option QRat :=
  if b.num == 0 then none
  else if b.num > 0 then
    some (mkNorm (a.num * Int.ofNat b.den) (a.den * b.num.toNat))
  else
    some (mkNorm (-a.num * Int.ofNat b.den) (a.den * (-b.num).toNat))

def powNat (a : QRat) (k : Nat) : QRat :=
  mkNorm (a.num ^ k) (a.den ^ k)

def isZero (a : QRat) : Bool := a.num == 0
def isPos (a : QRat) : Bool := a.num > 0 && a.den > 0
def isInt (a : QRat) : Bool := a.den == 1

end QRat

private def ppioLoop (fuel c d : Nat) : Nat × Nat :=
  match fuel with
  | 0 => (c, d)
  | fuel' + 1 =>
    let g := Nat.gcd d c
    if g <= 1 then (c, d)
    else ppioLoop fuel' (c * g) (d / g)

def ppio (a b : Nat) : Nat × Nat :=
  if a <= 1 || b <= 1 then (1, a)
  else
    let g := Nat.gcd a b
    if g <= 1 then (1, a)
    else ppioLoop (a.log2 + 2) g (a / g)

partial def insertCoprimeAtom (atoms : Array Nat) (n : Nat) : Array Nat :=
  if n <= 1 then atoms
  else Id.run do
    let mut next : Array Nat := #[]
    let mut rem := n
    for b in atoms do
      if rem <= 1 then
        next := next.push b
      else
        let g := Nat.gcd b rem
        if g <= 1 then
          next := next.push b
        else
          let (cb, db) := ppio b g
          if db > 1 then next := next.push db
          let (cr, dr) := ppio rem g
          rem := dr
          next := insertCoprimeAtom next g
          if cb / g > 1 then next := insertCoprimeAtom next (cb / g)
          if cr / g > 1 then next := insertCoprimeAtom next (cr / g)
    if rem > 1 then
      next := next.push rem
    return next

private partial def exactMult (n base : Nat) : Nat × Nat :=
  if base <= 1 || n % base != 0 then (0, n)
  else
    let (k, r) := exactMult (n / base) base
    (k + 1, r)

def coprimeLogBasis (rats : Array QRat) :
    Option (Array Nat × Array (Array (Nat × Int))) := Id.run do
  let mut atoms : Array Nat := #[]
  for r in rats do
    if !r.isPos then return none
    let num := r.num.toNat
    if num > 1 then atoms := insertCoprimeAtom atoms num
    if r.den > 1 then atoms := insertCoprimeAtom atoms r.den
  let sortedAtoms := atoms.qsort (· < ·)
  let mut decomps : Array (Array (Nat × Int)) := #[]
  for r in rats do
    let mut num := r.num.toNat
    let mut den := r.den
    let mut row : Array (Nat × Int) := #[]
    for idx in [:sortedAtoms.size] do
      let b := sortedAtoms[idx]!
      let (en, num') := if num > 1 then exactMult num b else (0, 1)
      let (ed, den') := if den > 1 then exactMult den b else (0, 1)
      num := num'
      den := den'
      let diff : Int := Int.ofNat en - Int.ofNat ed
      if diff != 0 then
        row := row.push (idx, diff)
    if num != 1 || den != 1 then return none
    decomps := decomps.push row
  return some (sortedAtoms, decomps)

/-! ## 3. Cunningham Prime-Chain Modular Evaluator -/

structure PrimeChain where
  primes : Array Nat
  gens   : Array Nat
  deriving Inhabited

def primeChains : Array PrimeChain := #[
  { primes := #[
      288230376151712789,
      5764607523034255781,
      1452681095804632456813,
      209186077795867073781073,
      15898141912485897607361549
    ]
    gens := #[
      0,
      1048576,
      510964553994549227234,
      205179770615625390478537,
      75557863725914323419136
    ] },
  { primes := #[
      288230376156711953,
      20752587083283260617,
      332041393332532169873,
      23906980319942316230857,
      1816930504315616033545133
    ]
    gens := #[
      0,
      11529214964345053637,
      65536,
      4722366482869645213696,
      75557863725914323419136
    ] }
]

private partial def modPow (base exp mod : Nat) : Nat :=
  if mod <= 1 then 0
  else go (base % mod) exp 1
where
  go (b e acc : Nat) : Nat :=
    if e == 0 then acc
    else
      let acc' := if e % 2 == 1 then (acc * b) % mod else acc
      go ((b * b) % mod) (e / 2) acc'

def modInv? (a p : Nat) : Option Nat :=
  let r := a % p
  if r == 0 then none else some (modPow r (p - 2) p)

def intMod (z : Int) (p : Nat) : Nat :=
  let r := z % Int.ofNat p
  if r < 0 then (r + Int.ofNat p).toNat else r.toNat

inductive SymIR where
  | const (q : QRat)
  | var (idx : Nat)
  | logAtom (idx : Nat)
  | add (a b : SymIR)
  | sub (a b : SymIR)
  | mul (a b : SymIR)
  | div (a b : SymIR)
  | neg (a : SymIR)
  | inv (a : SymIR)
  | powNat (a : SymIR) (k : Nat)
  | exp (a : SymIR)
  deriving Repr, Inhabited

namespace SymIR

def depth : SymIR → Nat
  | .const _ | .var _ | .logAtom _ => 0
  | .add a b | .sub a b | .mul a b | .div a b => max a.depth b.depth
  | .neg a | .inv a | .powNat a _ => a.depth
  | .exp a => a.depth + 1

def hasLog : SymIR → Bool
  | .const _ | .var _ => false
  | .logAtom _ => true
  | .add a b | .sub a b | .mul a b | .div a b => a.hasLog || b.hasLog
  | .neg a | .inv a | .powNat a _ | .exp a => a.hasLog

end SymIR

private def varResidue (kind tag chainIdx level : Nat) (p : Nat) : Nat :=
  let h1 := (tag + 1) * 6364136223846793005 + (kind + 1) * 1442695040888963407
  let h2 := h1 + (chainIdx + 3) * 2685821657736338717 + (level + 7) * 982451653
  (h2 % (p - 5)) + 3

/-- Extract constant-anchor first-order Taylor gradient in `logAtom` generators. -/
partial def jetLogGrad (ir : SymIR) : Option (Option QRat × Array (Nat × QRat)) := do
  match ir with
  | .const q => some (some q, #[])
  | .var _ => some (some QRat.zero, #[])
  | .logAtom idx => some (some QRat.zero, #[(idx, QRat.one)])
  | .neg a =>
    let (v, g) ← jetLogGrad a
    some (v.map QRat.neg, g.map fun (i, c) => (i, c.neg))
  | .add a b =>
    let (va, ga) ← jetLogGrad a
    let (vb, gb) ← jetLogGrad b
    let v := match va, vb with | some x, some y => some (x.add y) | _, _ => none
    some (v, mergeGrad ga gb)
  | .sub a b =>
    let (va, ga) ← jetLogGrad a
    let (vb, gb) ← jetLogGrad b
    let v := match va, vb with | some x, some y => some (x.sub y) | _, _ => none
    some (v, mergeGrad ga (gb.map fun (i, c) => (i, c.neg)))
  | .mul a b =>
    let (va, ga) ← jetLogGrad a
    let (vb, gb) ← jetLogGrad b
    if ga.isEmpty && gb.isEmpty then
      let v := match va, vb with | some x, some y => some (x.mul y) | _, _ => none
      some (v, #[])
    else
      match va, vb with
      | some xa, some xb =>
        let g1 := if xb.isZero then #[] else ga.map fun (i, c) => (i, xb.mul c)
        let g2 := if xa.isZero then #[] else gb.map fun (i, c) => (i, xa.mul c)
        some (some (xa.mul xb), mergeGrad g1 g2)
      | _, _ => none
  | .div a b =>
    let (va, ga) ← jetLogGrad a
    let (vb, gb) ← jetLogGrad b
    if !gb.isEmpty then none
    else
      match vb with
      | some xb =>
        if xb.isZero then none
        else
          let v ← match va with
            | some xa => do let q ← xa.div? xb; some (some q)
            | none => if ga.isEmpty then some none else none
          let mut gOut : Array (Nat × QRat) := #[]
          for (i, c) in ga do
            let q ← c.div? xb
            if !q.isZero then gOut := gOut.push (i, q)
          some (v, gOut)
      | none => if ga.isEmpty then some (none, #[]) else none
  | .inv a =>
    jetLogGrad (.div (.const QRat.one) a)
  | .powNat a k =>
    if k == 0 then some (some QRat.one, #[])
    else
      let (va, ga) ← jetLogGrad a
      if ga.isEmpty then
        some (va.map (fun x => x.powNat k), #[])
      else
        match va with
        | some xa =>
          let prev := xa.powNat (k - 1)
          let factor := (QRat.ofNat k).mul prev
          let gOut := if factor.isZero then #[] else ga.map fun (i, c) => (i, factor.mul c)
          some (some (prev.mul xa), gOut)
        | none => none
  | .exp a =>
    let (va, ga) ← jetLogGrad a
    if !ga.isEmpty then none
    else match va with
      | some xa => if xa.isZero then some (some QRat.one, #[]) else some (none, #[])
      | none => some (none, #[])
where
  mergeGrad (g1 g2 : Array (Nat × QRat)) : Array (Nat × QRat) := Id.run do
    let mut acc := g1
    for (idx, c) in g2 do
      let mut found := false
      for j in [:acc.size] do
        let (idx', c') := acc[j]!
        if idx' == idx then
          acc := acc.set! j (idx, c'.add c)
          found := true
          break
      if !found then acc := acc.push (idx, c)
    return acc.filter fun (_, c) => !c.isZero

partial def normalizeIRLogs (atoms : Array Nat) (ir : SymIR) : Option SymIR := do
  if !ir.hasLog then return ir
  match ir with
  | .add a b => return .add (← normalizeIRLogs atoms a) (← normalizeIRLogs atoms b)
  | .sub a b => return .sub (← normalizeIRLogs atoms a) (← normalizeIRLogs atoms b)
  | .mul a b => return .mul (← normalizeIRLogs atoms a) (← normalizeIRLogs atoms b)
  | .div a b => return .div (← normalizeIRLogs atoms a) (← normalizeIRLogs atoms b)
  | .neg a => return .neg (← normalizeIRLogs atoms a)
  | .inv a => return .inv (← normalizeIRLogs atoms a)
  | .powNat a k => return .powNat (← normalizeIRLogs atoms a) k
  | .exp a =>
    let a' ← normalizeIRLogs atoms a
    if !a'.hasLog then return .exp a'
    let (_, grad) ← jetLogGrad a'
    if grad.isEmpty then return .exp a'
    let mut pref : QRat := QRat.one
    let mut rem : SymIR := a'
    for (idx, coeff) in grad do
      if !coeff.isInt then failure
      let m := coeff.num
      if m > 0 then
        pref := pref.mul ((QRat.ofNat atoms[idx]!).powNat m.toNat)
        rem := .sub rem (.mul (.const (QRat.ofInt m)) (.logAtom idx))
      else if m < 0 then
        let pPow := (QRat.ofNat atoms[idx]!).powNat (-m).toNat
        pref ← pref.div? pPow
        rem := .add rem (.mul (.const (QRat.ofNat (-m).toNat)) (.logAtom idx))
    return .mul (.const pref) (.exp rem)
  | _ => return ir

partial def evalSymIRMod (chain : PrimeChain) (chainIdx level : Nat) (ir : SymIR) : Option Nat := do
  if h : level < chain.primes.size then
    let p := chain.primes[level]
    match ir with
    | .const q =>
      let num := intMod q.num p
      if q.den == 1 then some num
      else
        let invD ← modInv? q.den p
        some ((num * invD) % p)
    | .var idx => some (varResidue 1 idx chainIdx level p)
    | .logAtom idx => some (varResidue 2 idx chainIdx level p)
    | .neg a =>
      let va ← evalSymIRMod chain chainIdx level a
      some ((p - (va % p)) % p)
    | .inv a =>
      let va ← evalSymIRMod chain chainIdx level a
      modInv? va p
    | .add a b =>
      let va ← evalSymIRMod chain chainIdx level a
      let vb ← evalSymIRMod chain chainIdx level b
      some ((va + vb) % p)
    | .sub a b =>
      let va ← evalSymIRMod chain chainIdx level a
      let vb ← evalSymIRMod chain chainIdx level b
      some ((va + p - (vb % p)) % p)
    | .mul a b =>
      let va ← evalSymIRMod chain chainIdx level a
      let vb ← evalSymIRMod chain chainIdx level b
      some ((va * vb) % p)
    | .div a b =>
      let va ← evalSymIRMod chain chainIdx level a
      let vb ← evalSymIRMod chain chainIdx level b
      let invB ← modInv? vb p
      some ((va * invB) % p)
    | .powNat a k =>
      let va ← evalSymIRMod chain chainIdx level a
      some (modPow va k p)
    | .exp a =>
      if level == 0 then none
      else
        let u ← evalSymIRMod chain chainIdx (level - 1) a
        some (modPow chain.gens[level]! u p)
  else none

/-! ## 4. Lowering Lean `Expr` into `SymIR` & Rational Numerals -/

partial def extractNatLit? (e : Expr) : MetaM (Option Nat) := do
  let e ← instantiateMVars e
  if let some n := e.rawNatLit? then return some n
  let fn := e.getAppFn
  let args := e.getAppArgs
  if fn.isConstOf ``OfNat.ofNat && args.size >= 2 then
    if let some n := args[1]!.rawNatLit? then return some n
  if fn.isConstOf ``Nat.cast && args.size >= 1 then
    return ← extractNatLit? args.back!
  return none

partial def extractQRat? (e : Expr) : MetaM (Option QRat) := do
  let e ← instantiateMVars e
  if let some n := ← extractNatLit? e then
    return some (QRat.ofNat n)
  let fn := e.getAppFn
  let args := e.getAppArgs
  if fn.isConstOf ``Neg.neg && args.size == 3 then
    if let some a := ← extractQRat? args[2]! then return some a.neg
  if fn.isConstOf ``Inv.inv && args.size == 3 then
    if let some a := ← extractQRat? args[2]! then return QRat.one.div? a
  if fn.isConstOf ``HAdd.hAdd && args.size == 6 then
    if let (some a, some b) := (← extractQRat? args[4]!, ← extractQRat? args[5]!) then
      return some (a.add b)
  if fn.isConstOf ``HSub.hSub && args.size == 6 then
    if let (some a, some b) := (← extractQRat? args[4]!, ← extractQRat? args[5]!) then
      return some (a.sub b)
  if fn.isConstOf ``HMul.hMul && args.size == 6 then
    if let (some a, some b) := (← extractQRat? args[4]!, ← extractQRat? args[5]!) then
      return some (a.mul b)
  if fn.isConstOf ``HDiv.hDiv && args.size == 6 then
    if let (some a, some b) := (← extractQRat? args[4]!, ← extractQRat? args[5]!) then
      return a.div? b
  if fn.isConstOf ``HPow.hPow && args.size == 6 then
    if let (some a, some k) := (← extractQRat? args[4]!, ← extractNatLit? args[5]!) then
      if k <= 256 then return some (a.powNat k)
  return none

structure LowerState where
  vars : Array Expr := #[]
  logRats : Array QRat := #[]

private def internVar (e : Expr) (st : LowerState) : MetaM (Nat × LowerState) := do
  for idx in [:st.vars.size] do
    if st.vars[idx]! == e || (← withReducible (isDefEq st.vars[idx]! e)) then
      return (idx, st)
  let idx := st.vars.size
  return (idx, { st with vars := st.vars.push e })

private def internLogRat (q : QRat) (st : LowerState) : Nat × LowerState :=
  match st.logRats.findIdx? (· == q) with
  | some idx => (idx, st)
  | none => (st.logRats.size, { st with logRats := st.logRats.push q })

inductive RawIR where
  | const (q : QRat)
  | var (idx : Nat)
  | logRat (idx : Nat)
  | add (a b : RawIR)
  | sub (a b : RawIR)
  | mul (a b : RawIR)
  | div (a b : RawIR)
  | neg (a : RawIR)
  | inv (a : RawIR)
  | powNat (a : RawIR) (k : Nat)
  | exp (a : RawIR)

partial def lowerExprToRaw (e : Expr) (st : LowerState) : MetaM (Option (RawIR × LowerState)) := do
  let e ← instantiateMVars e
  if let some n := ← extractNatLit? e then
    return some (.const (QRat.ofNat n), st)
  let fn := e.getAppFn
  let args := e.getAppArgs
  if fn.isConstOf ``HAdd.hAdd && args.size == 6 then
    let some (a, st) ← lowerExprToRaw args[4]! st | return none
    let some (b, st) ← lowerExprToRaw args[5]! st | return none
    return some (.add a b, st)
  if fn.isConstOf ``HSub.hSub && args.size == 6 then
    let some (a, st) ← lowerExprToRaw args[4]! st | return none
    let some (b, st) ← lowerExprToRaw args[5]! st | return none
    return some (.sub a b, st)
  if fn.isConstOf ``HMul.hMul && args.size == 6 then
    let some (a, st) ← lowerExprToRaw args[4]! st | return none
    let some (b, st) ← lowerExprToRaw args[5]! st | return none
    return some (.mul a b, st)
  if fn.isConstOf ``HDiv.hDiv && args.size == 6 then
    let some (a, st) ← lowerExprToRaw args[4]! st | return none
    let some (b, st) ← lowerExprToRaw args[5]! st | return none
    return some (.div a b, st)
  if fn.isConstOf ``Neg.neg && args.size == 3 then
    let some (a, st) ← lowerExprToRaw args[2]! st | return none
    return some (.neg a, st)
  if fn.isConstOf ``Inv.inv && args.size == 3 then
    let some (a, st) ← lowerExprToRaw args[2]! st | return none
    return some (.inv a, st)
  if fn.isConstOf ``HPow.hPow && args.size == 6 then
    let some k ← extractNatLit? args[5]! | return none
    let some (a, st) ← lowerExprToRaw args[4]! st | return none
    return some (.powNat a k, st)
  if fn.isConstOf ``Real.exp && args.size == 1 then
    let some (a, st) ← lowerExprToRaw args[0]! st | return none
    return some (.exp a, st)
  if fn.isConstOf ``Real.sinh && args.size == 1 then
    let some (a, st) ← lowerExprToRaw args[0]! st | return none
    let ep := RawIR.exp a
    return some (.div (.sub ep (.inv ep)) (.const (QRat.ofNat 2)), st)
  if fn.isConstOf ``Real.cosh && args.size == 1 then
    let some (a, st) ← lowerExprToRaw args[0]! st | return none
    let ep := RawIR.exp a
    return some (.div (.add ep (.inv ep)) (.const (QRat.ofNat 2)), st)
  if fn.isConstOf ``Real.tanh && args.size == 1 then
    let some (a, st) ← lowerExprToRaw args[0]! st | return none
    let ep := RawIR.exp a
    let em := RawIR.inv ep
    return some (.div (.sub ep em) (.add ep em), st)
  if fn.isConstOf ``Real.log && args.size == 1 then
    let arg ← instantiateMVars args[0]!
    if arg.getAppFn.isConstOf ``Real.exp && arg.getAppArgs.size == 1 then
      return ← lowerExprToRaw (arg.getAppArgs[0]!) st
    if let some q := ← extractQRat? arg then
      if !q.isPos then return none
      if q == QRat.one then return some (.const QRat.zero, st)
      let (idx, st) := internLogRat q st
      return some (.logRat idx, st)
    let (vIdx, st) ← internVar e st
    return some (.var vIdx, st)
  let (vIdx, st) ← internVar e st
  return some (.var vIdx, st)

partial def bindRawToSym (decomps : Array (Array (Nat × Int))) : RawIR → SymIR
  | .const q => .const q
  | .var i => .var i
  | .logRat idx =>
    let row := decomps[idx]!
    if row.isEmpty then .const QRat.zero
    else
      row.foldl (init := SymIR.const QRat.zero) fun acc (atomIdx, mult) =>
        let term := SymIR.mul (.const (QRat.ofInt mult)) (.logAtom atomIdx)
        match acc with
        | .const z => if z.isZero then term else .add acc term
        | _ => .add acc term
  | .add a b => .add (bindRawToSym decomps a) (bindRawToSym decomps b)
  | .sub a b => .sub (bindRawToSym decomps a) (bindRawToSym decomps b)
  | .mul a b => .mul (bindRawToSym decomps a) (bindRawToSym decomps b)
  | .div a b => .div (bindRawToSym decomps a) (bindRawToSym decomps b)
  | .neg a => .neg (bindRawToSym decomps a)
  | .inv a => .inv (bindRawToSym decomps a)
  | .powNat a k => .powNat (bindRawToSym decomps a) k
  | .exp a => .exp (bindRawToSym decomps a)

def checkExprsModularEq (exprs : Array Expr) : MetaM (Option (Array (Array Nat))) := do
  let mut st : LowerState := {}
  let mut raws : Array RawIR := #[]
  for e in exprs do
    let some (r, st') ← lowerExprToRaw e st | return none
    st := st'
    raws := raws.push r
  let (atoms, decomps) ← match coprimeLogBasis st.logRats with
    | some res => pure res
    | none => return none
  let mut syms : Array SymIR := #[]
  let mut topLevel := 0
  for r in raws do
    let s0 := bindRawToSym decomps r
    let some s ← pure (normalizeIRLogs atoms s0) | return none
    if s.depth > 4 then return none
    if s.depth > topLevel then topLevel := s.depth
    syms := syms.push s
  let mut fps : Array (Array Nat) := Array.replicate syms.size #[]
  for cIdx in [:primeChains.size] do
    let chain := primeChains[cIdx]!
    for i in [:syms.size] do
      let some v ← pure (evalSymIRMod chain cIdx topLevel syms[i]!) | return none
      fps := fps.set! i (fps[i]!.push v)
  return some fps

/-! ## 5. Unimodular `ℤ`-Lattice Row Reduction for Exponent Bases -/

private def natLcm (a b : Nat) : Nat :=
  if a == 0 || b == 0 then 0 else (a / Nat.gcd a b) * b

/-- Reduce `M ∈ ℤ^{m × t}` via unimodular row operations to upper-triangular nonzero rows `U`,
    returning `(U, coords)` with `M[i] = ∑_j coords[i][j] * U[j]` (`coords[i][j] ∈ ℤ`). -/
partial def unimodularRowBasis (mMat : Array (Array Int)) (numCols : Nat) :
    Option (Array (Array Int) × Array (Array Int)) := Id.run do
  let mut work := mMat
  let m := work.size
  let mut pivRow := 0
  let mut pivCols : Array Nat := #[]
  for col in [:numCols] do
    if pivRow >= m then break
    -- Repeatedly reduce nonzero entries in `col` at rows `>= pivRow`
    while true do
      let mut nzRows : Array Nat := #[]
      for r in [pivRow:m] do
        if (work[r]!)[col]! != 0 then nzRows := nzRows.push r
      if nzRows.isEmpty then break
      -- Pick row with minimum `|entry|`
      let mut best := nzRows[0]!
      for r in nzRows do
        if (work[r]!)[col]!.natAbs < (work[best]!)[col]!.natAbs then best := r
      if best != pivRow then
        let tmp := work[pivRow]!
        work := work.set! pivRow work[best]!
        work := work.set! best tmp
      if (work[pivRow]!)[col]! < 0 then
        work := work.set! pivRow (work[pivRow]!.map (-·))
      let pivVal := (work[pivRow]!)[col]!
      let mut anyRem := false
      for r in [pivRow + 1 : m] do
        let v := (work[r]!)[col]!
        if v != 0 then
          let q := v / pivVal
          let rowP := work[pivRow]!
          let rowR := work[r]!
          let mut newRow : Array Int := #[]
          for c in [:numCols] do
            newRow := newRow.push (rowR[c]! - q * rowP[c]!)
          work := work.set! r newRow
          if newRow[col]! != 0 then anyRem := true
      if !anyRem then
        pivCols := pivCols.push col
        pivRow := pivRow + 1
        break
  let basis := work.extract 0 pivRow
  -- Express every original row in `basis` using pivot columns
  let mut coords : Array (Array Int) := #[]
  for r in [:m] do
    let mut rem := mMat[r]!
    let mut cVec : Array Int := #[]
    for j in [:pivRow] do
      let pCol := pivCols[j]!
      let pVal := (basis[j]!)[pCol]!
      if pVal == 0 || rem[pCol]! % pVal != 0 then return none
      let q := rem[pCol]! / pVal
      cVec := cVec.push q
      let bRow := basis[j]!
      let mut nextRem : Array Int := #[]
      for c in [:numCols] do
        nextRem := nextRem.push (rem[c]! - q * bRow[c]!)
      rem := nextRem
    if rem.any (· != 0) then return none
    coords := coords.push cVec
  return some (basis, coords)

/-! ## 6. Term Builders & Proof Synthesis Engine -/

def mkRealNatLit (n : Nat) : MetaM Expr := do
  let realTy := mkConst ``Real
  mkNumeral realTy n

def mkRealNatCast (n : Nat) : MetaM Expr :=
  mkAppOptM ``Nat.cast #[some (mkConst ``Real), none, some (mkNatLit n)]

def mkRealQRat (q : QRat) : MetaM Expr := do
  let numNat ← mkRealNatLit q.num.natAbs
  let signed ← if q.num < 0 then mkAppM ``Neg.neg #[numNat] else pure numNat
  if q.den == 1 then return signed
  else
    let denE ← mkRealNatLit q.den
    mkAppM ``HDiv.hDiv #[signed, denE]

partial def containsRealExp (e : Expr) : Bool :=
  if e.getAppFn.isConstOf ``Real.exp then true
  else
    match e with
    | .app f a => containsRealExp f || containsRealExp a
    | .lam _ t b _ => containsRealExp t || containsRealExp b
    | .forallE _ t b _ => containsRealExp t || containsRealExp b
    | .letE _ t v b _ => containsRealExp t || containsRealExp v || containsRealExp b
    | .mdata _ b => containsRealExp b
    | .proj _ _ b => containsRealExp b
    | _ => false

partial def expNestDepth (e : Expr) : Nat :=
  if e.getAppFn.isConstOf ``Real.exp && e.getAppArgs.size == 1 then
    expNestDepth (e.getAppArgs[0]!) + 1
  else
    match e with
    | .app f a => max (expNestDepth f) (expNestDepth a)
    | _ => 0

partial def collectPositiveRatLogs (e : Expr) (acc : Array (Expr × Expr × QRat)) :
    MetaM (Array (Expr × Expr × QRat)) := do
  let e ← instantiateMVars e
  let mut acc := acc
  if e.getAppFn.isConstOf ``Real.log && e.getAppArgs.size == 1 then
    let arg := e.getAppArgs[0]!
    if let some q := ← extractQRat? arg then
      if q.isPos then
        if !acc.any (fun (e', _, _) => e' == e) then
          acc := acc.push (e, arg, q)
  match e with
  | .app f a =>
    acc ← collectPositiveRatLogs f acc
    acc ← collectPositiveRatLogs a acc
    return acc
  | _ => return acc

partial def collectTopLevelExps (e : Expr) (acc : Array (Expr × Expr)) :
    MetaM (Array (Expr × Expr)) := do
  let e ← instantiateMVars e
  if e.getAppFn.isConstOf ``Real.exp && e.getAppArgs.size == 1 then
    let arg := e.getAppArgs[0]!
    if !acc.any (fun (e', _) => e' == e) then
      return acc.push (e, arg)
    return acc
  match e with
  | .app f a =>
    let acc ← collectTopLevelExps f acc
    collectTopLevelExps a acc
  | _ => return acc

partial def collectNestedExpArgsAtDepth (targetDepth : Nat) (e : Expr) (acc : Array Expr) :
    MetaM (Array Expr) := do
  let e ← instantiateMVars e
  let mut acc := acc
  match e with
  | .app f a =>
    acc ← collectNestedExpArgsAtDepth targetDepth f acc
    acc ← collectNestedExpArgsAtDepth targetDepth a acc
  | _ => pure ()
  if e.getAppFn.isConstOf ``Real.exp && e.getAppArgs.size == 1 then
    let arg := e.getAppArgs[0]!
    if expNestDepth arg == targetDepth && !acc.any (· == arg) then
      acc := acc.push arg
  return acc

/-- Parse `w : Expr` as a `ℚ`-linear combination of atomic `ℝ` subexpressions. -/
partial def decomposeLinearQ (e : Expr) (atoms : Array Expr) :
    MetaM (Array (Nat × QRat) × Array Expr) := do
  let e ← instantiateMVars e
  if let some q := ← extractQRat? e then
    if q.isZero then return (#[], atoms)
    let oneE ← mkRealNatLit 1
    let (idx, atoms) ← internAtom oneE atoms
    return (#[(idx, q)], atoms)
  let fn := e.getAppFn
  let args := e.getAppArgs
  if fn.isConstOf ``HAdd.hAdd && args.size == 6 then
    let (v1, atoms) ← decomposeLinearQ args[4]! atoms
    let (v2, atoms) ← decomposeLinearQ args[5]! atoms
    return (mergeLin v1 v2, atoms)
  if fn.isConstOf ``HSub.hSub && args.size == 6 then
    let (v1, atoms) ← decomposeLinearQ args[4]! atoms
    let (v2, atoms) ← decomposeLinearQ args[5]! atoms
    return (mergeLin v1 (scaleLin QRat.one.neg v2), atoms)
  if fn.isConstOf ``Neg.neg && args.size == 3 then
    let (v1, atoms) ← decomposeLinearQ args[2]! atoms
    return (scaleLin QRat.one.neg v1, atoms)
  if fn.isConstOf ``HMul.hMul && args.size == 6 then
    if let some q := ← extractQRat? args[4]! then
      let (v, atoms) ← decomposeLinearQ args[5]! atoms
      return (scaleLin q v, atoms)
    if let some q := ← extractQRat? args[5]! then
      let (v, atoms) ← decomposeLinearQ args[4]! atoms
      return (scaleLin q v, atoms)
  if fn.isConstOf ``HDiv.hDiv && args.size == 6 then
    if let some q := ← extractQRat? args[5]! then
      if let some qInv := QRat.one.div? q then
        let (v, atoms) ← decomposeLinearQ args[4]! atoms
        return (scaleLin qInv v, atoms)
  let (idx, atoms) ← internAtom e atoms
  return (#[(idx, QRat.one)], atoms)
where
  internAtom (a : Expr) (atoms : Array Expr) : MetaM (Nat × Array Expr) := do
    for idx in [:atoms.size] do
      if atoms[idx]! == a || (← withReducible (isDefEq atoms[idx]! a)) then
        return (idx, atoms)
    return (atoms.size, atoms.push a)
  scaleLin (q : QRat) (v : Array (Nat × QRat)) : Array (Nat × QRat) :=
    if q.isZero then #[]
    else v.filterMap fun (i, c) =>
      let prod := q.mul c
      if prod.isZero then none else some (i, prod)
  mergeLin (v1 v2 : Array (Nat × QRat)) : Array (Nat × QRat) := Id.run do
    let mut acc := v1
    for (idx, c) in v2 do
      let mut found := false
      for j in [:acc.size] do
        let (idx', c') := acc[j]!
        if idx' == idx then
          acc := acc.set! j (idx, c'.add c)
          found := true
          break
      if !found then acc := acc.push (idx, c)
    return acc.filter fun (_, c) => !c.isZero

private def applyEqProofToMainGoal (proof : Expr) : TacticM Unit := do
  let hName ← mkFreshUserName `h_exp_rw
  let goal ← getMainGoal
  let (fvarId, goal') ← goal.note hName proof
  replaceMainGoal [goal']
  let hIdent := mkIdent hName
  evalTactic (← `(tactic| try simp only [$hIdent:ident]))
  if (← getGoals).isEmpty then return
  let curGoal ← getMainGoal
  if let some g ← Observing (curGoal.clear fvarId) then
    replaceMainGoal [g]
where
  Observing (act : MetaM MVarId) : MetaM (Option MVarId) := do
    try some <$> act catch _ => pure none

private def proveSubgoalEq (lhs rhs : Expr) (tac : TacticM Unit) : TacticM (Option Expr) := do
  let eqTy ← mkEq lhs rhs
  let subMVar ← mkFreshExprMVar eqTy
  let saved ← getGoals
  try
    setGoals [subMVar.mvarId!]
    tac
    if !(← getGoals).isEmpty then
      setGoals saved
      return none
    setGoals saved
    instantiateMVars subMVar
  catch _ =>
    setGoals saved
    return none

private def provePosReal (argE : Expr) : TacticM (Option Expr) := do
  let zeroE ← mkRealNatLit 0
  let ltTy ← mkAppM ``LT.lt #[zeroE, argE]
  let subMVar ← mkFreshExprMVar ltTy
  let saved ← getGoals
  try
    setGoals [subMVar.mvarId!]
    evalTactic (← `(tactic| norm_num))
    if !(← getGoals).isEmpty then
      setGoals saved
      return none
    setGoals saved
    some <$> instantiateMVars subMVar
  catch _ =>
    setGoals saved
    return none

private def buildFactoredProdExpr (atoms : Array Nat) (exps : Array (Nat × Nat)) : MetaM Expr := do
  if exps.isEmpty then mkRealNatLit 1
  else
    let mut acc : Option Expr := none
    for (idx, e) in exps do
      let bE ← mkRealNatLit atoms[idx]!
      let powE ← mkAppM ``HPow.hPow #[bE, mkNatLit e]
      acc ← match acc with
        | none => pure (some powE)
        | some cur => some <$> mkAppM ``HMul.hMul #[cur, powE]
    return acc.get!

private def rewriteRatLogsInGoal : TacticM Unit := do
  let target ← getMainTarget
  let entries ← collectPositiveRatLogs target #[]
  if entries.isEmpty then return
  let rats := entries.map fun (_, _, q) => q
  let some (atoms, decomps) := coprimeLogBasis rats | return
  for i in [:entries.size] do
    let (_, argE, q) := entries[i]!
    let row := decomps[i]!
    -- Skip if already an atomic basis log `Real.log b`
    if q.den == 1 && row.size == 1 && row[0]!.2 == 1 && argE.isAppOf ``OfNat.ofNat then
      continue
    let mut posExps : Array (Nat × Nat) := #[]
    let mut negExps : Array (Nat × Nat) := #[]
    let mut sumTerms : Array Expr := #[]
    for (atomIdx, mult) in row do
      let bE ← mkRealNatLit atoms[atomIdx]!
      let logBE ← mkAppM ``Real.log #[bE]
      let cE ← mkRealQRat (QRat.ofInt mult)
      let termE ← mkAppM ``HMul.hMul #[cE, logBE]
      sumTerms := sumTerms.push termE
      if mult > 0 then posExps := posExps.push (atomIdx, mult.toNat)
      else if mult < 0 then negExps := negExps.push (atomIdx, (-mult).toNat)
    let rhsLogE ← if sumTerms.isEmpty then mkRealNatLit 0
      else
        let mut s := sumTerms[0]!
        for t in sumTerms.extract 1 sumTerms.size do
          s ← mkAppM ``HAdd.hAdd #[s, t]
        pure s
    let numFactE ← buildFactoredProdExpr atoms posExps
    let denFactE ← buildFactoredProdExpr atoms negExps
    let factoredArgE ← if negExps.isEmpty then pure numFactE
      else mkAppM ``HDiv.hDiv #[numFactE, denFactE]
    if let some hArg ← proveSubgoalEq argE factoredArgE (do evalTactic (← `(tactic| norm_num))) then
      let logFactE ← mkAppM ``Real.log #[factoredArgE]
      let hCongr ← mkCongrArg (mkConst ``Real.log) hArg
      if let some hExpand ← proveSubgoalEq logFactE rhsLogE (do
        evalTactic (← `(tactic|
          (try simp (disch := positivity) only [Real.log_div, Real.log_mul, Real.log_pow, Real.log_one]);
          (try push_cast);
          (try ring_nf);
          (try norm_num)))) then
        let fullProof ← mkEqTrans hCongr hExpand
        applyEqProofToMainGoal fullProof
        if (← getGoals).isEmpty then return

private def rewriteDepthOneExpsInGoal : TacticM Unit := do
  let target ← getMainTarget
  let expEntries ← collectTopLevelExps target #[]
  if expEntries.isEmpty then return
  let mut linAtoms : Array Expr := #[]
  let mut rows : Array (Array (Nat × QRat)) := #[]
  for (_, w) in expEntries do
    let (vec, atoms') ← decomposeLinearQ w linAtoms
    linAtoms := atoms'
    rows := rows.push vec
  -- Classify atoms into positive rational `Real.log b` vs general linear atoms
  let mut atomLogRat : Array (Option (Expr × QRat)) := #[]
  for a in linAtoms do
    if a.getAppFn.isConstOf ``Real.log && a.getAppArgs.size == 1 then
      let arg := a.getAppArgs[0]!
      if let some q := ← extractQRat? arg then
        if q.isPos then
          atomLogRat := atomLogRat.push (some (arg, q))
          continue
    atomLogRat := atomLogRat.push none
  -- Separate integer `k * Real.log b` components from the rational linear matrix
  let numAtoms := linAtoms.size
  let mut remDense : Array (Array QRat) := #[]
  let mut extractedLogs : Array (Array (Expr × Int × Expr)) := #[]
  for i in [:expEntries.size] do
    let mut denseRow := Array.replicate numAtoms QRat.zero
    let mut logPulls : Array (Expr × Int × Expr) := #[]
    for (aIdx, coeff) in rows[i]! do
      match atomLogRat[aIdx]! with
      | some (argE, _) =>
        if coeff.isInt && coeff.num != 0 then
          logPulls := logPulls.push (argE, coeff.num, linAtoms[aIdx]!)
        else
          denseRow := denseRow.set! aIdx coeff
      | none =>
        denseRow := denseRow.set! aIdx coeff
    remDense := remDense.push denseRow
    extractedLogs := extractedLogs.push logPulls
  -- Compute common denominator D across `remDense` and unimodular integer row basis
  let mut commonDen : Nat := 1
  for row in remDense do
    for q in row do
      commonDen := natLcm commonDen q.den
  let intMat : Array (Array Int) := remDense.map fun row =>
    row.map fun q => q.num * Int.ofNat (commonDen / q.den)
  let some (basisInt, coords) := unimodularRowBasis intMat numAtoms | return
  -- Materialize basis expressions `e_j : ℝ` and `Y_j = Real.exp e_j`
  let mut basisExprs : Array Expr := #[]
  let mut basisExps : Array Expr := #[]
  for bRow in basisInt do
    let mut terms : Array Expr := #[]
    for c in [:numAtoms] do
      let v := bRow[c]!
      if v != 0 then
        let qCoeff := QRat.mkNorm v commonDen
        let cE ← mkRealQRat qCoeff
        let tE ← mkAppM ``HMul.hMul #[cE, linAtoms[c]!]
        terms := terms.push tE
    let eJ ← if terms.isEmpty then mkRealNatLit 0
      else
        let mut s := terms[0]!
        for t in terms.extract 1 terms.size do
          s ← mkAppM ``HAdd.hAdd #[s, t]
        pure s
    let expEJ ← mkAppM ``Real.exp #[eJ]
    basisExprs := basisExprs.push eJ
    basisExps := basisExps.push expEJ
  -- Rewrite each `Real.exp w_i` into `∏ b_k^{m_k} * ∏ (Real.exp e_j)^{n_{ij}}`
  for i in [:expEntries.size] do
    let (_, wi) := expEntries[i]!
    let logPulls := extractedLogs[i]!
    let cVec := coords[i]!
    -- Skip if `wi` is already literally one of the basis elements `e_j` with unit coordinate
    if logPulls.isEmpty && cVec.filter (· != 0) == #[1] then
      let jIdx := (cVec.findIdx? (· == 1)).get!
      if wi == basisExprs[jIdx]! then continue
    let mut pieces : Array (Expr × Expr × Expr) := #[]
    let mut ok := true
    for (argE, m, _) in logPulls do
      let some hq ← provePosReal argE | do ok := false; break
      let absN := m.natAbs
      let nCastE ← mkRealNatCast absN
      let logArgE ← mkAppM ``Real.log #[argE]
      let prodLogE ← mkAppM ``HMul.hMul #[nCastE, logArgE]
      let powQ ← mkAppM ``HPow.hPow #[argE, mkNatLit absN]
      if m < 0 then
        let wPiece ← mkAppM ``Neg.neg #[prodLogE]
        let fPiece ← mkAppM ``Inv.inv #[powQ]
        let hPiece ← mkAppM ``exp_neg_nat_mul_log #[hq, mkNatLit absN]
        pieces := pieces.push (wPiece, fPiece, hPiece)
      else
        let hPiece ← mkAppM ``exp_nat_mul_log #[hq, mkNatLit absN]
        pieces := pieces.push (prodLogE, powQ, hPiece)
    if !ok then continue
    for j in [:basisExprs.size] do
      let m := cVec[j]!
      if m != 0 then
        let absN := m.natAbs
        let nCastE ← mkRealNatCast absN
        let prodBaseE ← mkAppM ``HMul.hMul #[nCastE, basisExprs[j]!]
        let powExp ← mkAppM ``HPow.hPow #[basisExps[j]!, mkNatLit absN]
        if m < 0 then
          let wPiece ← mkAppM ``Neg.neg #[prodBaseE]
          let fPiece ← mkAppM ``Inv.inv #[powExp]
          let hPiece ← mkAppM ``exp_neg_nat_mul_eq #[mkNatLit absN, basisExprs[j]!]
          pieces := pieces.push (wPiece, fPiece, hPiece)
        else
          let hPiece ← mkAppM ``exp_nat_mul_eq #[mkNatLit absN, basisExprs[j]!]
          pieces := pieces.push (prodBaseE, powExp, hPiece)
    let (canonW, _, hSplit) ← if pieces.isEmpty then do
      let z ← mkRealNatLit 0
      let o ← mkRealNatLit 1
      pure (z, o, mkConst ``Real.exp_zero)
    else do
      let mut cur := pieces[0]!
      for nxt in pieces.extract 1 pieces.size do
        let wSum ← mkAppM ``HAdd.hAdd #[cur.1, nxt.1]
        let fProd ← mkAppM ``HMul.hMul #[cur.2.1, nxt.2.1]
        let hComb ← mkAppM ``exp_add_congr #[cur.2.2, nxt.2.2]
        cur := (wSum, fProd, hComb)
      pure cur
    if let some hW ← proveSubgoalEq wi canonW (do
      evalTactic (← `(tactic| (try push_cast); ring1))) then
      let hCongr ← mkCongrArg (mkConst ``Real.exp) hW
      let fullProof ← mkEqTrans hCongr hSplit
      applyEqProofToMainGoal fullProof
      if (← getGoals).isEmpty then return

private def closeRationalGoal : TacticM Bool := do
  let saved ← saveState
  try
    evalTactic (← `(tactic|
      (try field_simp (disch := first
        | positivity
        | exact ne_of_gt (Real.log_pos (by norm_num))
        | exact ne_of_lt (Real.log_neg (by norm_num) (by norm_num))
        | norm_num));
      (try norm_num);
      (try ring1)))
    if (← getGoals).isEmpty then return true
    restoreState saved
    return false
  catch _ =>
    restoreState saved
    return false

partial def expRingCore (fuel : Nat) : TacticM Unit := do
  if fuel == 0 then throwError "exp_ring: recursion depth exceeded"
  let target ← instantiateMVars (← getMainTarget)
  let some (_, lhs, rhs) := target.eq? | throwError "exp_ring: goal must be an equality `a = b`"
  -- 1. Fast modular Cunningham-chain pre-check / refutation
  if let some fps ← checkExprsModularEq #[lhs, rhs] then
    if fps[0]! != fps[1]! then
      throwError "exp_ring: expressions are not equal (refuted modulo prime chain)"
  -- 2. Unfold hyperbolics and `log (exp _)`
  evalTactic (← `(tactic|
    try simp only [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq, Real.log_exp]))
  if (← getGoals).isEmpty then return
  if ← closeRationalGoal then return
  -- 3. Decompose positive rational `Real.log` constants onto coprime basis
  rewriteRatLogsInGoal
  if (← getGoals).isEmpty then return
  if ← closeRationalGoal then return
  -- 4. Collapse nested `Real.exp` subtrees bottom-up by modular equivalence class
  let curTarget ← instantiateMVars (← getMainTarget)
  let maxD := expNestDepth curTarget
  if maxD >= 2 then
    for d in [1:maxD] do
      if (← getGoals).isEmpty then return
      let tNow ← instantiateMVars (← getMainTarget)
      let cands ← collectNestedExpArgsAtDepth d tNow #[]
      if cands.size >= 2 then
        if let some fps ← checkExprsModularEq cands then
          let mut used := Array.replicate cands.size false
          for i in [:cands.size] do
            if used[i]! then continue
            used := used.set! i true
            for j in [i + 1 : cands.size] do
              if (← getGoals).isEmpty then return
              if !used[j]! && fps[i]! == fps[j]! then
                if let some hSub ← proveSubgoalEq cands[j]! cands[i]! (expRingCore (fuel - 1)) then
                  used := used.set! j true
                  let hExp ← mkCongrArg (mkConst ``Real.exp) hSub
                  applyEqProofToMainGoal hExp
                  if (← getGoals).isEmpty then return
  if (← getGoals).isEmpty then return
  -- 5. Unimodular ℤ-lattice exponent basis reduction + `Real.log` prefactor extraction
  rewriteDepthOneExpsInGoal
  if (← getGoals).isEmpty then return
  if ← closeRationalGoal then return
  throwError "exp_ring: failed to close exponential-logarithmic goal"

/-- Close algebraic identities over `ℝ` involving `Real.exp`, `Real.log`, `Real.sinh`,
    `Real.cosh`, `Real.tanh`, and nested exponentials, using Cunningham prime-chain
    modular pre-verification and unimodular `ℤ`-lattice exponent reduction. -/
elab "exp_ring" : tactic => withMainContext do
  expRingCore 6

end ExpRing

/-! ## 7. Verification Suite (`0 sorry`, standard axioms only) -/

section VerificationTests

-- 1. Linear exponential combinations
theorem test_exp_linear (x y : ℝ) :
    Real.exp (2 * x + y) * Real.exp (-x) = Real.exp x * Real.exp y := by
  exp_ring

-- 2. Fractional exponent lattice (`e_1 = x / 2`)
theorem test_exp_half (x : ℝ) :
    Real.exp (x / 2) ^ 2 = Real.exp x := by
  exp_ring

-- 3. High-multiplier hyperbolic identity (`e_1 = 60000 * x`, avoids degree-120000 blowup)
theorem test_tanh_high_degree (x : ℝ) :
    Real.tanh (60000 * x) = (Real.exp (120000 * x) - 1) / (Real.exp (120000 * x) + 1) := by
  exp_ring

-- 4. Pythagorean hyperbolic identity
theorem test_cosh_sq_sub_sinh_sq (x : ℝ) :
    Real.cosh (80 * x) ^ 2 - Real.sinh (80 * x) ^ 2 = 1 := by
  exp_ring

-- 5. Factorization-free coprime logarithm basis (`ppio`)
theorem test_log_12 :
    Real.log 12 = 2 * Real.log 2 + Real.log 3 := by
  exp_ring

theorem test_log_ratio :
    Real.log 8 / Real.log 2 = 3 := by
  exp_ring

-- 6. Mixed `exp` + `log` prefactor extraction
theorem test_exp_log_prefactor (x : ℝ) :
    Real.exp (2 * Real.log 3 + x) = 9 * Real.exp x := by
  exp_ring

theorem test_tanh_log_shift (x : ℝ) :
    Real.tanh (Real.log 2 + x) = (4 * Real.exp (2 * x) - 1) / (4 * Real.exp (2 * x) + 1) := by
  exp_ring

-- 7. Depth-2 & Depth-3 nested exponentials (`exp (exp ...)`)
theorem test_nested_exp_rational (x : ℝ) :
    Real.exp ((Real.exp (2 * x) + Real.exp x) / (Real.exp x + 1)) =
      Real.exp (Real.exp x) := by
  exp_ring

theorem test_nested_exp_log (x : ℝ) :
    Real.exp (Real.exp (Real.log 2 + x)) = Real.exp (2 * Real.exp x) := by
  exp_ring

theorem test_depth3_exp_tanh (x : ℝ) :
    Real.exp (Real.exp (Real.tanh (50 * x))) =
      Real.exp (Real.exp ((Real.exp (100 * x) - 1) / (Real.exp (100 * x) + 1))) := by
  exp_ring

-- 8. Instantaneous modular refutation on non-identities
/-- error: exp_ring: expressions are not equal (refuted modulo prime chain) -/
#guard_msgs in
example (x y : ℝ) : Real.exp (x + y) = Real.exp x + Real.exp y := by
  exp_ring

#print axioms test_depth3_exp_tanh
#print axioms test_tanh_high_degree
#print axioms test_nested_exp_log

end VerificationTests
