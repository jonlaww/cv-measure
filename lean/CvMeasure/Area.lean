/-
CvMeasure.Area — triangle area and the sum of triangle areas behind
`mesh_surface_area`, `triangles_area_2d` and `region_area_triangles`.

Scope. Two separate facts are proved.
1. Algebra of the triangle formula `½ |(b - a) × (c - a)|` (Lagrange identity,
   independence of the start vertex).
2. Additivity: for ANY area function that is non-negative and additive on a
   class of measurable sets, the area of a surface that the triangles cover is
   the sum of the triangle areas, if each two triangles meet in a set of zero area.

NOT proved here: that the two-dimensional Hausdorff measure of a flat triangle
is `½ |(b - a) × (c - a)|`, and that a shared edge or vertex has zero area.
They are hypotheses of `surface_area_eq_sum_formula`.

`CvMeasure.Mosaic` shows that each real measure gives an `AreaSpace`
(`AreaSpace.ofMeasure`), so the additivity theorem holds for real measures
(`measure_unionAll_eq_sum`).
-/
import CvMeasure.Space
import Mathlib.Data.Set.Basic
import Mathlib.Algebra.BigOperators.Group.List.Basic

namespace CvMeasure

/-- Area formula of the triangle `a b c` in space: `½ |(b - a) × (c - a)|`. -/
noncomputable def triArea3 (a b c : V3) : ℝ :=
  √(dot3 (cross3 (b - a) (c - a)) (cross3 (b - a) (c - a))) / 2

/-- Lagrange identity: `|u × v|² = |u|² |v|² - (u · v)²`. So `½ |u × v|` is
`½ |u| |v| sin θ`, the classical base × height / 2. -/
theorem lagrange_identity (u v : V3) :
    dot3 (cross3 u v) (cross3 u v) = dot3 u u * dot3 v v - dot3 u v ^ 2 := by
  simp only [dot3, cross3]
  ring

/-- The triangle formula does not depend on the vertex you start from. -/
theorem triArea3_rotate (a b c : V3) : triArea3 a b c = triArea3 b c a := by
  unfold triArea3
  have h : dot3 (cross3 (b - a) (c - a)) (cross3 (b - a) (c - a))
      = dot3 (cross3 (c - b) (a - b)) (cross3 (c - b) (a - b)) := by
    simp only [dot3, cross3, Prod.fst_sub, Prod.snd_sub]
    ring
  rw [h]

theorem triArea3_nonneg (a b c : V3) : 0 ≤ triArea3 a b c := by
  unfold triArea3
  exact div_nonneg (Real.sqrt_nonneg _) (by norm_num)

/-- An area function on a class of measurable subsets of `α`. The
two-dimensional Hausdorff measure on Borel sets of finite measure has these
properties; that instance is not constructed here. -/
structure AreaSpace (α : Type*) where
  /-- The sets that have an area. -/
  meas : Set α → Prop
  /-- The area. -/
  area : Set α → ℝ
  meas_empty : meas ∅
  meas_union : ∀ {A B : Set α}, meas A → meas B → meas (A ∪ B)
  meas_inter : ∀ {A B : Set α}, meas A → meas B → meas (A ∩ B)
  area_empty : area ∅ = 0
  area_nonneg : ∀ A : Set α, 0 ≤ area A
  /-- Additivity, written so that the overlap is counted once. -/
  area_union_add_inter :
    ∀ {A B : Set α}, meas A → meas B → area (A ∪ B) + area (A ∩ B) = area A + area B

/-- The union of a list of sets. -/
def unionAll {α : Type*} : List (Set α) → Set α
  | [] => ∅
  | A :: L => A ∪ unionAll L

variable {α : Type*} (μ : AreaSpace α)

theorem meas_unionAll : ∀ L : List (Set α), (∀ A ∈ L, μ.meas A) → μ.meas (unionAll L)
  | [], _ => μ.meas_empty
  | A :: L, h =>
    μ.meas_union (h A (List.mem_cons_self ..))
      (meas_unionAll L fun B hB => h B (List.mem_cons_of_mem _ hB))

/-- If `T` meets each set of the list in zero area, it meets their union in zero area. -/
theorem area_inter_unionAll (T : Set α) (hT : μ.meas T) :
    ∀ L : List (Set α), (∀ A ∈ L, μ.meas A) → (∀ A ∈ L, μ.area (T ∩ A) = 0) →
      μ.area (T ∩ unionAll L) = 0
  | [], _, _ => by
    show μ.area (T ∩ ∅) = 0
    rw [Set.inter_empty]; exact μ.area_empty
  | A :: L, hm, hz => by
    have hA := hm A (List.mem_cons_self ..)
    have hL : ∀ B ∈ L, μ.meas B := fun B hB => hm B (List.mem_cons_of_mem _ hB)
    have ih := area_inter_unionAll T hT L hL fun B hB => hz B (List.mem_cons_of_mem _ hB)
    have h0 := hz A (List.mem_cons_self ..)
    have hadd := μ.area_union_add_inter (μ.meas_inter hT hA)
      (μ.meas_inter hT (meas_unionAll μ L hL))
    show μ.area (T ∩ (A ∪ unionAll L)) = 0
    rw [Set.inter_union_distrib_left]
    have hn1 := μ.area_nonneg (T ∩ A ∪ T ∩ unionAll L)
    have hn2 := μ.area_nonneg (T ∩ A ∩ (T ∩ unionAll L))
    linarith

/-- **Sum of triangle areas.** If the pieces of a list are measurable and each two
of them meet in a set of zero area, the area of their union is the sum of their areas. -/
theorem area_unionAll :
    ∀ L : List (Set α), (∀ A ∈ L, μ.meas A) →
      L.Pairwise (fun A B => μ.area (A ∩ B) = 0) →
      μ.area (unionAll L) = (L.map μ.area).sum
  | [], _, _ => by
    show μ.area ∅ = _
    simp [μ.area_empty]
  | A :: L, hm, hp => by
    have hA := hm A (List.mem_cons_self ..)
    have hL : ∀ B ∈ L, μ.meas B := fun B hB => hm B (List.mem_cons_of_mem _ hB)
    obtain ⟨hAL, hLL⟩ := List.pairwise_cons.mp hp
    have ih := area_unionAll L hL hLL
    have hz := area_inter_unionAll μ A hA L hL hAL
    have hadd := μ.area_union_add_inter hA (meas_unionAll μ L hL)
    show μ.area (A ∪ unionAll L) = ((A :: L).map μ.area).sum
    rw [List.map_cons, List.sum_cons]
    linarith

/-- **Triangulated surface theorem.** Let the triangles of the list cover the
surface `S` (`S` is their union) and let each two of them meet in a set of zero
area (a shared edge, a shared vertex, or nothing). If `formula T` is the area of
each triangle `T`, the area of `S` is the sum of the formula values.
This is the specification of `mesh_surface_area`. -/
theorem surface_area_eq_sum_formula (S : Set α) (tris : List (Set α)) (formula : Set α → ℝ)
    (hcover : S = unionAll tris) (hmeas : ∀ T ∈ tris, μ.meas T)
    (hedges : tris.Pairwise (fun A B => μ.area (A ∩ B) = 0))
    (hformula : ∀ T ∈ tris, μ.area T = formula T) :
    μ.area S = (tris.map formula).sum := by
  rw [hcover, area_unionAll μ tris hmeas hedges]
  congr 1
  exact List.map_congr_left hformula

end CvMeasure
