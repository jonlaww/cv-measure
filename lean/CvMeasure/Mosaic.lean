/-
CvMeasure.Mosaic — area of the union of two regions (2D mosaicing), for a real
measure. Behind `mosaic_union_area` and `mosaic_union_area_masks`.

Scope. `μ` is any measure on a measurable space `α`; for a mosaic, `α` is the
metric plane and `μ` is its area measure. The two regions are subsets of the
SAME space: that is the assumption "both regions are expressed in the same
metric plane". The theorem says nothing about how well two images are
registered to that plane.

This file also shows that a real measure, on measurable sets of finite
measure, has the properties of `AreaSpace`. So the triangle-sum theorem of
`CvMeasure.Area` holds for real measures.
-/
import CvMeasure.Area
import Mathlib.MeasureTheory.Measure.Basic

namespace CvMeasure

open MeasureTheory

variable {α : Type*} [MeasurableSpace α]

/-- **Mosaic union theorem.** For two measurable regions of finite area in one
space, area(A ∪ B) = area(A) + area(B) − area(A ∩ B). -/
theorem mosaic_union_area (μ : Measure α) (A B : Set α)
    (_hA : MeasurableSet A) (hB : MeasurableSet B) (hAf : μ A ≠ ⊤) (hBf : μ B ≠ ⊤) :
    (μ (A ∪ B)).toReal = (μ A).toReal + (μ B).toReal - (μ (A ∩ B)).toReal := by
  have h := measure_union_add_inter (μ := μ) A hB
  have hU : μ (A ∪ B) ≠ ⊤ :=
    ne_top_of_le_ne_top (ENNReal.add_ne_top.mpr ⟨hAf, hBf⟩) (measure_union_le A B)
  have hI : μ (A ∩ B) ≠ ⊤ := ne_top_of_le_ne_top hAf (measure_mono Set.inter_subset_left)
  have h2 := congrArg ENNReal.toReal h
  rw [ENNReal.toReal_add hU hI, ENNReal.toReal_add hAf hBf] at h2
  linarith

/-- If the overlap is ignored, the sum of the two areas is too large by the overlap area. -/
theorem mosaic_naive_sum_error (μ : Measure α) (A B : Set α)
    (hA : MeasurableSet A) (hB : MeasurableSet B) (hAf : μ A ≠ ⊤) (hBf : μ B ≠ ⊤) :
    (μ A).toReal + (μ B).toReal - (μ (A ∪ B)).toReal = (μ (A ∩ B)).toReal := by
  have h := mosaic_union_area μ A B hA hB hAf hBf
  linarith

/-- A real measure, on measurable sets of finite measure, is an `AreaSpace`. -/
noncomputable def AreaSpace.ofMeasure (μ : Measure α) : AreaSpace α where
  meas A := MeasurableSet A ∧ μ A ≠ ⊤
  area A := (μ A).toReal
  meas_empty := ⟨MeasurableSet.empty, by simp⟩
  meas_union := fun hA hB =>
    ⟨hA.1.union hB.1,
      ne_top_of_le_ne_top (ENNReal.add_ne_top.mpr ⟨hA.2, hB.2⟩) (measure_union_le _ _)⟩
  meas_inter := fun hA hB =>
    ⟨hA.1.inter hB.1, ne_top_of_le_ne_top hA.2 (measure_mono Set.inter_subset_left)⟩
  area_empty := by simp
  area_nonneg := fun _ => ENNReal.toReal_nonneg
  area_union_add_inter := fun {A B} hA hB => by
    have h := mosaic_union_area μ A B hA.1 hB.1 hA.2 hB.2
    linarith

/-- **Triangulated surface theorem for a real measure.** Measurable pieces of
finite measure, each two of which meet in a set of measure zero, have a union
whose measure is the sum of their measures. -/
theorem measure_unionAll_eq_sum (μ : Measure α) (L : List (Set α))
    (hmeas : ∀ T ∈ L, MeasurableSet T ∧ μ T ≠ ⊤)
    (hedges : L.Pairwise (fun A B => (μ (A ∩ B)).toReal = 0)) :
    (μ (unionAll L)).toReal = (L.map fun T => (μ T).toReal).sum :=
  area_unionAll (AreaSpace.ofMeasure μ) L hmeas hedges

end CvMeasure
