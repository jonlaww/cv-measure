/-
CvMeasure.Space — point-to-plane distance behind `dist_point_plane`,
`project_point_plane` and the groove depth of `groove_from_heightmap`.

Scope: exact real coordinates. Points are triples of real numbers.
-/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Order.Bounds.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Tactic.LinearCombination

namespace CvMeasure

/-- A point or a vector of space. -/
abbrev V3 := ℝ × ℝ × ℝ

/-- Dot product. -/
def dot3 (u v : V3) : ℝ := u.1 * v.1 + u.2.1 * v.2.1 + u.2.2 * v.2.2

/-- Cross product. -/
def cross3 (u v : V3) : V3 :=
  (u.2.1 * v.2.2 - u.2.2 * v.2.1, u.2.2 * v.1 - u.1 * v.2.2, u.1 * v.2.1 - u.2.1 * v.1)

/-- Euclidean distance. -/
noncomputable def dist3 (p q : V3) : ℝ :=
  √((p.1 - q.1) ^ 2 + (p.2.1 - q.2.1) ^ 2 + (p.2.2 - q.2.2) ^ 2)

/-- Signed distance from `p` to the plane through `c` with normal `n`.
This is `dist_point_plane` in the code. The groove depth is its negative. -/
def signedDist (c n p : V3) : ℝ := dot3 n (p - c)

/-- `q` is a point of the plane through `c` with normal `n`. -/
def OnPlane (c n q : V3) : Prop := dot3 n (q - c) = 0

/-- Foot of the perpendicular from `p`. This is `project_point_plane` in the code. -/
def footOnPlane (c n p : V3) : V3 :=
  (p.1 - signedDist c n p * n.1, p.2.1 - signedDist c n p * n.2.1,
   p.2.2 - signedDist c n p * n.2.2)

/-- Cauchy–Schwarz with a unit vector, in space. -/
theorem abs_dot3_sub_le_dist3 (n p q : V3) (hn : dot3 n n = 1) :
    |dot3 n (p - q)| ≤ dist3 p q := by
  unfold dist3
  apply Real.abs_le_sqrt
  simp only [dot3, Prod.fst_sub, Prod.snd_sub] at *
  have key : (n.1 * (p.1 - q.1) + n.2.1 * (p.2.1 - q.2.1) + n.2.2 * (p.2.2 - q.2.2)) ^ 2
      + ((n.2.1 * (p.2.2 - q.2.2) - n.2.2 * (p.2.1 - q.2.1)) ^ 2
        + (n.2.2 * (p.1 - q.1) - n.1 * (p.2.2 - q.2.2)) ^ 2
        + (n.1 * (p.2.1 - q.2.1) - n.2.1 * (p.1 - q.1)) ^ 2)
      = ((p.1 - q.1) ^ 2 + (p.2.1 - q.2.1) ^ 2 + (p.2.2 - q.2.2) ^ 2)
        * (n.1 * n.1 + n.2.1 * n.2.1 + n.2.2 * n.2.2) := by ring
  rw [hn, mul_one] at key
  nlinarith [sq_nonneg (n.2.1 * (p.2.2 - q.2.2) - n.2.2 * (p.2.1 - q.2.1)),
    sq_nonneg (n.2.2 * (p.1 - q.1) - n.1 * (p.2.2 - q.2.2)),
    sq_nonneg (n.1 * (p.2.1 - q.2.1) - n.2.1 * (p.1 - q.1))]

/-- The foot is a point of the plane (unit normal). -/
theorem footOnPlane_onPlane (c n p : V3) (hn : dot3 n n = 1) :
    OnPlane c n (footOnPlane c n p) := by
  simp only [OnPlane, footOnPlane, signedDist, dot3, Prod.fst_sub, Prod.snd_sub] at *
  linear_combination
    (-(n.1 * (p.1 - c.1) + n.2.1 * (p.2.1 - c.2.1) + n.2.2 * (p.2.2 - c.2.2))) * hn

/-- The distance from `p` to its foot is the magnitude of the signed distance (unit normal). -/
theorem dist3_footOnPlane (c n p : V3) (hn : dot3 n n = 1) :
    dist3 p (footOnPlane c n p) = |signedDist c n p| := by
  unfold dist3 footOnPlane
  rw [← Real.sqrt_sq_eq_abs]
  congr 1
  simp only [dot3] at hn
  show (p.1 - (p.1 - signedDist c n p * n.1)) ^ 2
      + (p.2.1 - (p.2.1 - signedDist c n p * n.2.1)) ^ 2
      + (p.2.2 - (p.2.2 - signedDist c n p * n.2.2)) ^ 2 = signedDist c n p ^ 2
  linear_combination (signedDist c n p ^ 2) * hn

/-- No point of the plane is nearer to `p` than the magnitude of the signed distance. -/
theorem abs_signedDist_le_dist3 (c n p q : V3) (hn : dot3 n n = 1) (hq : OnPlane c n q) :
    |signedDist c n p| ≤ dist3 p q := by
  have h := abs_dot3_sub_le_dist3 n p q hn
  have e : signedDist c n p = dot3 n (p - q) := by
    simp only [OnPlane, signedDist, dot3, Prod.fst_sub, Prod.snd_sub] at *
    linarith
  rw [e]; exact h

/-- **Point-to-plane theorem.** If the normal has unit length, the magnitude of the
signed point-to-plane distance is the perpendicular distance: it is the least
distance from `p` to a point of the plane, and it is reached at the foot. -/
theorem abs_signedDist_isLeast (c n p : V3) (hn : dot3 n n = 1) :
    IsLeast {x | ∃ q, OnPlane c n q ∧ x = dist3 p q} |signedDist c n p| := by
  constructor
  · exact ⟨footOnPlane c n p, footOnPlane_onPlane c n p hn, (dist3_footOnPlane c n p hn).symm⟩
  · rintro x ⟨q, hq, rfl⟩
    exact abs_signedDist_le_dist3 c n p q hn hq

/-- **Depth error bound.** If a measured point `p'` is within `ε` of the true point
`p`, its signed distance to a fixed plane (unit normal) is within `ε` of the true one. -/
theorem signedDist_error_le (c n p p' : V3) (ε : ℝ) (hn : dot3 n n = 1)
    (hp : dist3 p' p ≤ ε) : |signedDist c n p' - signedDist c n p| ≤ ε := by
  have h := abs_dot3_sub_le_dist3 n p' p hn
  have e : signedDist c n p' - signedDist c n p = dot3 n (p' - p) := by
    simp only [signedDist, dot3, Prod.fst_sub, Prod.snd_sub]; ring
  rw [e]; exact le_trans h hp

end CvMeasure
