/-
CvMeasure.ErrorBounds — worst-case error bounds that the runtime checker uses.

Scope: exact real arithmetic. Each theorem says: IF the inputs are within the
stated bounds of their true values, THEN the output is within the stated bound.
The theorems do not say that the input bounds are true for your camera.
-/
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace CvMeasure

/-- **Clearance error bound.** `d`, `r` are the true centre-to-edge distance and
radius. `d'`, `r'` are the estimates. This is `clearance_error_bound` in the code. -/
theorem clearance_error_bound (d r d' r' εd εr : ℝ)
    (hd : |d' - d| ≤ εd) (hr : |r' - r| ≤ εr) :
    |(d' - r') - (d - r)| ≤ εd + εr := by
  rw [abs_le] at hd hr ⊢
  constructor <;> linarith [hd.1, hd.2, hr.1, hr.2]

/-- **Conformance, PASS.** If the computed clearance minus the bound is at least
the limit `m`, the true clearance is at least `m`. This is the PASS rule of `conformance`. -/
theorem conformance_pass (d r d' r' εd εr m : ℝ)
    (hd : |d' - d| ≤ εd) (hr : |r' - r| ≤ εr) (h : m ≤ (d' - r') - (εd + εr)) :
    m ≤ d - r := by
  have hb := clearance_error_bound d r d' r' εd εr hd hr
  rw [abs_le] at hb
  linarith [hb.1, hb.2]

/-- **Conformance, FAIL.** If the computed clearance plus the bound is below the
limit `m`, the true clearance is below `m`. This is the FAIL rule of `conformance`. -/
theorem conformance_fail (d r d' r' εd εr m : ℝ)
    (hd : |d' - d| ≤ εd) (hr : |r' - r| ≤ εr) (h : (d' - r') + (εd + εr) < m) :
    d - r < m := by
  have hb := clearance_error_bound d r d' r' εd εr hd hr
  rw [abs_le] at hb
  linarith [hb.1, hb.2]

/-- **Length error bound** for `length = scale × pixels` (`measure_length`).
The bound is exact, not first-order. -/
theorem length_error_bound (s d s' d' εs εd : ℝ)
    (hs : |s' - s| ≤ εs) (hd : |d' - d| ≤ εd) :
    |s' * d' - s * d| ≤ |s'| * εd + |d| * εs := by
  have e : s' * d' - s * d = s' * (d' - d) + d * (s' - s) := by ring
  have h1 : |s' * (d' - d)| ≤ |s'| * εd := by
    rw [abs_mul]; exact mul_le_mul_of_nonneg_left hd (abs_nonneg _)
  have h2 : |d * (s' - s)| ≤ |d| * εs := by
    rw [abs_mul]; exact mul_le_mul_of_nonneg_left hs (abs_nonneg _)
  rw [e]
  have h3 := abs_add_le (s' * (d' - d)) (d * (s' - s))
  linarith

/-- **Weighted-sum error bound.** If each section area is within `ε` of its true
value and the weights are not negative, the weighted sum is within
`ε × (sum of the weights)`. The trapezoid rule of `integrate_sections` is a
weighted sum; its weights are not negative when the stations increase, and
they add to the groove length. -/
theorem weighted_sum_error_bound {ι : Type*} (s : Finset ι) (w A A' : ι → ℝ) (ε : ℝ)
    (hw : ∀ i ∈ s, 0 ≤ w i) (h : ∀ i ∈ s, |A' i - A i| ≤ ε) :
    |∑ i ∈ s, w i * A' i - ∑ i ∈ s, w i * A i| ≤ ε * ∑ i ∈ s, w i := by
  rw [← Finset.sum_sub_distrib, Finset.mul_sum]
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i hi => ?_)
  have h1 := mul_le_mul_of_nonneg_left (h i hi) (hw i hi)
  rw [← mul_sub, abs_mul, abs_of_nonneg (hw i hi)]
  linarith

end CvMeasure
