/-!
# The fit96 memory model

Sizes are kept in exact natural numbers. Bits per weight are stored in sixteenths of a bit
(\`bpw16\`), so every llama.cpp type is an integer: IQ2_XXS = 2.0625 bpw = 33/16, Q6_K = 6.5625 = 105/16,
Q8_0 = 8.5 = 136/16, F32 = 32 = 512/16. A group of \`p\` weights at \`b\` sixteenths of a bit takes
\`p * b\` sixteenth-bits, which is \`p * b / 128\` bytes. To stay in \`Nat\` we compare everything
scaled by 128 (one unit = 1/128 byte).
-/

namespace Fit96

/-- A tensor group: (parameter count, bits per weight in sixteenths). -/
abbrev Group := Nat × Nat

/-- Total weight size of a recipe, in sixteenth-bits (= bytes * 128). -/
def weightUnits : List Group → Nat
  | [] => 0
  | (p, b) :: t => p * b + weightUnits t

/-- Everything resident, in units of 1/128 byte: weights + fixed byte overheads (KV, buffers). -/
def residentUnits (gs : List Group) (fixedBytes : Nat) : Nat :=
  weightUnits gs + 128 * fixedBytes

/-- \`LowerBits xs ys\`: same groups and same parameter counts, every group in \`xs\` has bpw at most
the bpw of the matching group in \`ys\`. -/
inductive LowerBits : List Group → List Group → Prop
  | nil : LowerBits [] []
  | cons {p b b' : Nat} {t t' : List Group} :
      b ≤ b' → LowerBits t t' → LowerBits ((p, b) :: t) ((p, b') :: t')

/-- Lowering the bits of any groups never increases the weight size. -/
theorem weightUnits_mono {xs ys : List Group} (h : LowerBits xs ys) :
    weightUnits xs ≤ weightUnits ys := by
  induction h with
  | nil => exact Nat.le_refl _
  | cons hb _ ih =>
    simp only [weightUnits]
    exact Nat.add_le_add (Nat.mul_le_mul_left _ hb) ih

/-- ...and so never increases the resident total either. -/
theorem residentUnits_mono {xs ys : List Group} (h : LowerBits xs ys) (f : Nat) :
    residentUnits xs f ≤ residentUnits ys f :=
  Nat.add_le_add_right (weightUnits_mono h) _

/-- Lowering one group's bits (the rest unchanged) is a special case. -/
theorem LowerBits.refl : (xs : List Group) → LowerBits xs xs
  | [] => .nil
  | (_, _) :: t => .cons (Nat.le_refl _) (LowerBits.refl t)

theorem lower_one_group (pre post : List Group) (p b b' : Nat) (h : b ≤ b') (f : Nat) :
    residentUnits (pre ++ (p, b) :: post) f ≤ residentUnits (pre ++ (p, b') :: post) f := by
  apply residentUnits_mono
  induction pre with
  | nil => exact .cons h (LowerBits.refl post)
  | cons x t ih => exact .cons (Nat.le_refl _) ih

/-- If a recipe fits, every recipe with lower or equal bits per group also fits. -/
theorem fits_of_lower {xs ys : List Group} (h : LowerBits xs ys) (f budget : Nat)
    (hy : residentUnits ys f ≤ 128 * budget) : residentUnits xs f ≤ 128 * budget :=
  Nat.le_trans (residentUnits_mono h f) hy

end Fit96
