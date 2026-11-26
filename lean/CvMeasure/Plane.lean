/-
CvMeasure.Plane — plane geometry behind `hole_to_edge_clearance`,
`hole_to_segment_clearance` and `point_segment_distance`.

Scope: exact real coordinates. Points are pairs of real numbers and the
distance is the Euclidean distance written out with `Real.sqrt`.
Nothing here is a statement about floating-point code.
-/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Order.Bounds.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.LinearCombination

namespace CvMeasure

/-- A point or a vector of the plane. -/
abbrev V2 := ℝ × ℝ

/-- Dot product. -/
def dot2 (u v : V2) : ℝ := u.1 * v.1 + u.2 * v.2

/-- Euclidean distance. -/
noncomputable def dist2 (p q : V2) : ℝ := √((p.1 - q.1) ^ 2 + (p.2 - q.2) ^ 2)

/-- The direction `d` turned by 90 degrees: the normal of a line along `d`. -/
def perp (d : V2) : V2 := (-d.2, d.1)

theorem dist2_comm (p q : V2) : dist2 p q = dist2 q p := by
  unfold dist2
  have h : (p.1 - q.1) ^ 2 + (p.2 - q.2) ^ 2 = (q.1 - p.1) ^ 2 + (q.2 - p.2) ^ 2 := by ring
  rw [h]

theorem dist2_nonneg (p q : V2) : 0 ≤ dist2 p q := Real.sqrt_nonneg _

theorem dot2_perp_self (d : V2) (hd : dot2 d d = 1) : dot2 (perp d) (perp d) = 1 := by
  simp only [dot2, perp] at *
  linarith

/-- Triangle inequality for sums of two squares. -/
theorem sqrt_sumsq_triangle (a b c d : ℝ) :
    √((a + c) ^ 2 + (b + d) ^ 2) ≤ √(a ^ 2 + b ^ 2) + √(c ^ 2 + d ^ 2) := by
  have hB : 0 ≤ a ^ 2 + b ^ 2 := by positivity
  have hC : 0 ≤ c ^ 2 + d ^ 2 := by positivity
  have hcs : a * c + b * d ≤ √(a ^ 2 + b ^ 2) * √(c ^ 2 + d ^ 2) := by
    rw [← Real.sqrt_mul hB]
    refine le_trans (le_abs_self _) (Real.abs_le_sqrt ?_)
    nlinarith [sq_nonneg (a * d - b * c)]
  rw [Real.sqrt_le_iff]
  refine ⟨by positivity, ?_⟩
  nlinarith [Real.sq_sqrt hB, Real.sq_sqrt hC]

/-- Triangle inequality for `dist2`. -/
theorem dist2_triangle (p q s : V2) : dist2 p s ≤ dist2 p q + dist2 q s := by
  unfold dist2
  have h : (p.1 - s.1) ^ 2 + (p.2 - s.2) ^ 2
      = ((p.1 - q.1) + (q.1 - s.1)) ^ 2 + ((p.2 - q.2) + (q.2 - s.2)) ^ 2 := by ring
  rw [h]
  exact sqrt_sumsq_triangle _ _ _ _

/-- Cauchy–Schwarz with a unit vector: a component is never longer than the vector. -/
theorem abs_dot2_sub_le_dist2 (n p q : V2) (hn : dot2 n n = 1) :
    |dot2 n (p - q)| ≤ dist2 p q := by
  unfold dist2
  apply Real.abs_le_sqrt
  simp only [dot2, Prod.fst_sub, Prod.snd_sub] at *
  have key : (n.1 * (p.1 - q.1) + n.2 * (p.2 - q.2)) ^ 2
      + (n.1 * (p.2 - q.2) - n.2 * (p.1 - q.1)) ^ 2
      = ((p.1 - q.1) ^ 2 + (p.2 - q.2) ^ 2) * (n.1 * n.1 + n.2 * n.2) := by ring
  rw [hn, mul_one] at key
  nlinarith [sq_nonneg (n.1 * (p.2 - q.2) - n.2 * (p.1 - q.1))]

/-! ### Minimum distance from a circle to a set -/

/-- **General clearance theorem.** Let `qs` be a point of `S` nearest the centre `c`,
at a distance of at least `r` (and not zero). Then the least distance between
a point of the circle (centre `c`, radius `r`) and a point of `S` is
`dist2 c qs - r`. -/
theorem circle_to_set_isLeast (S : Set V2) (c qs : V2) (r : ℝ) (hr : 0 ≤ r)
    (hqs : qs ∈ S) (hmin : ∀ q ∈ S, dist2 c qs ≤ dist2 c q)
    (hpos : 0 < dist2 c qs) (hrle : r ≤ dist2 c qs) :
    IsLeast {x | ∃ p q, dist2 p c = r ∧ q ∈ S ∧ x = dist2 p q} (dist2 c qs - r) := by
  obtain ⟨ρ, hρ⟩ : ∃ ρ, ρ = dist2 c qs := ⟨_, rfl⟩
  rw [← hρ] at hpos hrle ⊢
  have hρne : ρ ≠ 0 := ne_of_gt hpos
  have hQ : (c.1 - qs.1) ^ 2 + (c.2 - qs.2) ^ 2 = ρ ^ 2 := by
    rw [hρ]; unfold dist2; exact (Real.sq_sqrt (by positivity)).symm
  constructor
  · -- the value is attained on the ray from `c` to `qs`
    refine ⟨(c.1 + r / ρ * (qs.1 - c.1), c.2 + r / ρ * (qs.2 - c.2)), qs, ?_, hqs, ?_⟩
    · have e : (c.1 + r / ρ * (qs.1 - c.1) - c.1) ^ 2 + (c.2 + r / ρ * (qs.2 - c.2) - c.2) ^ 2
          = r ^ 2 := by
        have e1 : (c.1 + r / ρ * (qs.1 - c.1) - c.1) ^ 2 + (c.2 + r / ρ * (qs.2 - c.2) - c.2) ^ 2
            = (r / ρ) ^ 2 * ((c.1 - qs.1) ^ 2 + (c.2 - qs.2) ^ 2) := by ring
        rw [e1, hQ]; field_simp
      show √((c.1 + r / ρ * (qs.1 - c.1) - c.1) ^ 2 + (c.2 + r / ρ * (qs.2 - c.2) - c.2) ^ 2) = r
      rw [e, Real.sqrt_sq hr]
    · have e : (c.1 + r / ρ * (qs.1 - c.1) - qs.1) ^ 2 + (c.2 + r / ρ * (qs.2 - c.2) - qs.2) ^ 2
          = (ρ - r) ^ 2 := by
        have e1 : (c.1 + r / ρ * (qs.1 - c.1) - qs.1) ^ 2
            + (c.2 + r / ρ * (qs.2 - c.2) - qs.2) ^ 2
            = (1 - r / ρ) ^ 2 * ((c.1 - qs.1) ^ 2 + (c.2 - qs.2) ^ 2) := by ring
        rw [e1, hQ]; field_simp
      show ρ - r
        = √((c.1 + r / ρ * (qs.1 - c.1) - qs.1) ^ 2 + (c.2 + r / ρ * (qs.2 - c.2) - qs.2) ^ 2)
      rw [e, Real.sqrt_sq (by linarith)]
  · -- no pair is nearer: triangle inequality
    rintro x ⟨p, q, hp, hq, rfl⟩
    have h1 := dist2_triangle c p q
    have h2 := hmin q hq
    rw [dist2_comm c p, hp] at h1
    rw [← hρ] at h2
    linarith

/-! ### Nearest point of a finite straight edge -/

/-- The point `a + t d` of the line through `a` along `d`. -/
def pointAt (a d : V2) (t : ℝ) : V2 := (a.1 + t * d.1, a.2 + t * d.2)

/-- The finite edge from `a` to `a + L d`. -/
def edgeSegment (a d : V2) (L : ℝ) : Set V2 := {q | ∃ t, 0 ≤ t ∧ t ≤ L ∧ q = pointAt a d t}

/-- Line parameter of the foot of the perpendicular from `c`. -/
def footParam (a d c : V2) : ℝ := dot2 d (c - a)

/-- `t` limited to the interval `[0, L]`. -/
noncomputable def clamp (t L : ℝ) : ℝ := max 0 (min L t)

/-- **The algorithm for the nearest point of the edge**: project the centre on
the line, then limit the parameter to the edge. If the foot is past an end,
the result is that endpoint. This is `point_segment_distance` in the code. -/
noncomputable def nearestOnSegment (a d : V2) (L : ℝ) (c : V2) : V2 :=
  pointAt a d (clamp (footParam a d c) L)

theorem clamp_mem (t L : ℝ) (hL : 0 ≤ L) : 0 ≤ clamp t L ∧ clamp t L ≤ L := by
  unfold clamp
  exact ⟨le_max_left _ _, max_le hL (min_le_left _ _)⟩

theorem clamp_eq_self (t L : ℝ) (h0 : 0 ≤ t) (h1 : t ≤ L) : clamp t L = t := by
  unfold clamp
  rw [min_eq_right h1, max_eq_right h0]

theorem clamp_sq_le (t0 t L : ℝ) (hL : 0 ≤ L) (h0 : 0 ≤ t) (h1 : t ≤ L) :
    (clamp t0 L - t0) ^ 2 ≤ (t - t0) ^ 2 := by
  unfold clamp
  rcases le_total t0 0 with h | h
  · rw [max_eq_left (le_trans (min_le_right _ _) h)]
    nlinarith
  · rcases le_total t0 L with h' | h'
    · rw [min_eq_right h', max_eq_right h]
      nlinarith [sq_nonneg (t - t0)]
    · rw [min_eq_left h', max_eq_right hL]
      nlinarith

/-- Squared distance from `c` to the point `a + t d`, for a unit direction `d`. -/
theorem sq_dist_pointAt (a d c : V2) (t : ℝ) (hd : dot2 d d = 1) :
    (c.1 - (a.1 + t * d.1)) ^ 2 + (c.2 - (a.2 + t * d.2)) ^ 2
      = ((c.1 - a.1) ^ 2 + (c.2 - a.2) ^ 2 - footParam a d c ^ 2) + (t - footParam a d c) ^ 2 := by
  simp only [footParam, dot2, Prod.fst_sub, Prod.snd_sub] at *
  linear_combination (t ^ 2) * hd

theorem nearestOnSegment_mem (a d c : V2) (L : ℝ) (hL : 0 ≤ L) :
    nearestOnSegment a d L c ∈ edgeSegment a d L :=
  ⟨clamp (footParam a d c) L, (clamp_mem _ _ hL).1, (clamp_mem _ _ hL).2, rfl⟩

/-- **Specification of the nearest-point algorithm**: no point of the edge is
nearer to `c` than `nearestOnSegment`. Valid for a unit direction and `0 ≤ L`. -/
theorem nearestOnSegment_le (a d c : V2) (L : ℝ) (hd : dot2 d d = 1) (hL : 0 ≤ L) :
    ∀ q ∈ edgeSegment a d L, dist2 c (nearestOnSegment a d L c) ≤ dist2 c q := by
  rintro q ⟨t, h0, h1, rfl⟩
  unfold dist2 nearestOnSegment pointAt
  apply Real.sqrt_le_sqrt
  show (c.1 - (a.1 + clamp (footParam a d c) L * d.1)) ^ 2
      + (c.2 - (a.2 + clamp (footParam a d c) L * d.2)) ^ 2
      ≤ (c.1 - (a.1 + t * d.1)) ^ 2 + (c.2 - (a.2 + t * d.2)) ^ 2
  rw [sq_dist_pointAt a d c _ hd, sq_dist_pointAt a d c t hd]
  linarith [clamp_sq_le (footParam a d c) t L hL h0 h1]

/-- **Minimum clearance from a circular hole to a finite straight edge, all cases.**
The least distance between the circle and the edge is the distance from the
centre to the nearest point of the edge, minus the radius. The nearest point
is the perpendicular foot or an endpoint, as `nearestOnSegment` selects.

Assumptions: unit direction; `0 ≤ L`; `0 ≤ r`; the nearest point of the edge
is not the centre and is at least `r` from it (the hole does not cross the edge). -/
theorem min_clearance_segment (a d c : V2) (L r : ℝ) (hd : dot2 d d = 1) (hL : 0 ≤ L)
    (hr : 0 ≤ r) (hpos : 0 < dist2 c (nearestOnSegment a d L c))
    (hrle : r ≤ dist2 c (nearestOnSegment a d L c)) :
    IsLeast {x | ∃ p q, dist2 p c = r ∧ q ∈ edgeSegment a d L ∧ x = dist2 p q}
      (dist2 c (nearestOnSegment a d L c) - r) :=
  circle_to_set_isLeast _ c _ r hr (nearestOnSegment_mem a d c L hL)
    (nearestOnSegment_le a d c L hd hL) hpos hrle

/-- If the perpendicular foot is on the edge, the distance from the centre to the
edge is the perpendicular centre-to-line distance `|n · (c - a)|`, `n = perp d`. -/
theorem dist_nearest_of_foot_on_edge (a d c : V2) (L : ℝ) (hd : dot2 d d = 1)
    (h0 : 0 ≤ footParam a d c) (h1 : footParam a d c ≤ L) :
    dist2 c (nearestOnSegment a d L c) = |dot2 (perp d) (c - a)| := by
  unfold dist2 nearestOnSegment pointAt
  rw [clamp_eq_self _ _ h0 h1]
  show √((c.1 - (a.1 + footParam a d c * d.1)) ^ 2 + (c.2 - (a.2 + footParam a d c * d.2)) ^ 2)
      = |dot2 (perp d) (c - a)|
  rw [sq_dist_pointAt a d c _ hd, ← Real.sqrt_sq_eq_abs]
  congr 1
  simp only [footParam, dot2, perp, Prod.fst_sub, Prod.snd_sub] at *
  linear_combination (-((c.1 - a.1) ^ 2 + (c.2 - a.2) ^ 2)) * hd

/-- **The plate-with-hole theorem.** If the perpendicular foot is on the edge
segment and the circle is on one side of the edge line (`r ≤ |n · (c - a)|`,
see `circle_one_side`), the minimum clearance from the hole to the edge is the
perpendicular centre-to-line distance minus the radius.
This is the formula of `hole_to_edge_clearance`. -/
theorem hole_edge_clearance_perp (a d c : V2) (L r : ℝ) (hd : dot2 d d = 1)
    (hr : 0 ≤ r) (h0 : 0 ≤ footParam a d c) (h1 : footParam a d c ≤ L)
    (hpos : 0 < |dot2 (perp d) (c - a)|) (hrle : r ≤ |dot2 (perp d) (c - a)|) :
    IsLeast {x | ∃ p q, dist2 p c = r ∧ q ∈ edgeSegment a d L ∧ x = dist2 p q}
      (|dot2 (perp d) (c - a)| - r) := by
  have hL : 0 ≤ L := le_trans h0 h1
  have e := dist_nearest_of_foot_on_edge a d c L hd h0 h1
  rw [← e] at hpos hrle ⊢
  exact min_clearance_segment a d c L r hd hL hr hpos hrle

/-- "The circle lies entirely on one side of the line": if `r < |n · (c - a)|`,
each point `p` of the circle is strictly on the same side of the line as the centre. -/
theorem circle_one_side (a d c p : V2) (r : ℝ) (hd : dot2 d d = 1)
    (hr : r < |dot2 (perp d) (c - a)|) (hp : dist2 p c = r) :
    0 < dot2 (perp d) (p - a) * dot2 (perp d) (c - a) := by
  have hw := abs_dot2_sub_le_dist2 (perp d) p c (dot2_perp_self d hd)
  rw [hp] at hw
  have hsplit : dot2 (perp d) (p - a) = dot2 (perp d) (p - c) + dot2 (perp d) (c - a) := by
    simp only [dot2, Prod.fst_sub, Prod.snd_sub]; ring
  rw [hsplit]
  obtain ⟨hw1, hw2⟩ := abs_le.mp hw
  rcases le_or_gt 0 (dot2 (perp d) (c - a)) with hm | hm
  · rw [abs_of_nonneg hm] at hr
    exact mul_pos (by linarith) (by linarith)
  · rw [abs_of_neg hm] at hr
    exact mul_pos_of_neg_of_neg (by linarith) hm

end CvMeasure
