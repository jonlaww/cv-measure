/-
CvMeasure.Rigid — groove depth does not change under a rigid change of
coordinates. Behind `rigid_transform`, `transform_plane`, `depths_below_plane`
and `max_depth_below_plane`.

Scope: exact real coordinates. The points and the oriented reference plane
(point `c`, normal `n`) must have THE SAME change of coordinates `x ↦ R x + t`.
A plane that is fitted again in the new frame with a different orientation
rule is not covered: its normal can have the opposite sign.
-/
import CvMeasure.Space

namespace CvMeasure

/-- Groove depth of `p` below the oriented plane `(c, n)`: the negative of the signed distance. -/
def grooveDepth (c n p : V3) : ℝ := -signedDist c n p

/-- **Invariance, general form.** Let `R` keep differences and dot products
(a rotation or a reflection). If the points and the plane have the same change
`x ↦ R x + t`, the signed distance does not change. -/
theorem signedDist_rigid_invariant (R : V3 → V3) (t c n p : V3)
    (hsub : ∀ u v, R (u - v) = R u - R v)
    (hdot : ∀ u v, dot3 (R u) (R v) = dot3 u v) :
    signedDist (R c + t) (R n) (R p + t) = signedDist c n p := by
  unfold signedDist
  rw [add_sub_add_right_eq_sub, ← hsub, hdot]

/-- A unit normal stays a unit normal, so the moved value is still a perpendicular distance. -/
theorem unit_normal_rigid (R : V3 → V3) (n : V3)
    (hdot : ∀ u v, dot3 (R u) (R v) = dot3 u v) (hn : dot3 n n = 1) :
    dot3 (R n) (R n) = 1 := by
  rw [hdot]; exact hn

/-- The matrix with columns `a`, `b`, `c` applied to `u`. -/
def matMul3 (a b c u : V3) : V3 :=
  (u.1 * a.1 + u.2.1 * b.1 + u.2.2 * c.1,
   u.1 * a.2.1 + u.2.1 * b.2.1 + u.2.2 * c.2.1,
   u.1 * a.2.2 + u.2.1 * b.2.2 + u.2.2 * c.2.2)

theorem matMul3_sub (a b c u v : V3) :
    matMul3 a b c (u - v) = matMul3 a b c u - matMul3 a b c v := by
  simp only [matMul3, Prod.fst_sub, Prod.snd_sub, Prod.mk_sub_mk, Prod.mk.injEq]
  refine ⟨by ring, by ring, by ring⟩

/-- A matrix with orthonormal columns (`Rᵀ R = I`) keeps dot products. -/
theorem matMul3_dot (a b c u v : V3)
    (haa : dot3 a a = 1) (hbb : dot3 b b = 1) (hcc : dot3 c c = 1)
    (hab : dot3 a b = 0) (hac : dot3 a c = 0) (hbc : dot3 b c = 0) :
    dot3 (matMul3 a b c u) (matMul3 a b c v) = dot3 u v := by
  simp only [dot3, matMul3] at *
  linear_combination (u.1 * v.1) * haa + (u.2.1 * v.2.1) * hbb + (u.2.2 * v.2.2) * hcc
    + (u.1 * v.2.1 + u.2.1 * v.1) * hab + (u.1 * v.2.2 + u.2.2 * v.1) * hac
    + (u.2.1 * v.2.2 + u.2.2 * v.2.1) * hbc

/-- **Groove depth is invariant under a rigid change of coordinates.**
`R` is the matrix with orthonormal columns `a`, `b`, `c` and `t` is a translation.
If each reconstructed point `p` becomes `R p + t` and the oriented reference
plane `(c₀, n)` becomes `(R c₀ + t, R n)`, the groove depth is the same. -/
theorem groove_depth_rigid_invariant (a b c t c₀ n p : V3)
    (haa : dot3 a a = 1) (hbb : dot3 b b = 1) (hcc : dot3 c c = 1)
    (hab : dot3 a b = 0) (hac : dot3 a c = 0) (hbc : dot3 b c = 0) :
    grooveDepth (matMul3 a b c c₀ + t) (matMul3 a b c n) (matMul3 a b c p + t)
      = grooveDepth c₀ n p := by
  unfold grooveDepth
  rw [signedDist_rigid_invariant (matMul3 a b c) t c₀ n p (matMul3_sub a b c)
    (fun u v => matMul3_dot a b c u v haa hbb hcc hab hac hbc)]

/-- If the normal is reversed and the points are not, the depth changes sign.
This is the failure that `max_depth_below_plane` reports as "the plane normal
points into the material". -/
theorem grooveDepth_neg_normal (c n p : V3) :
    grooveDepth c (-n) p = -grooveDepth c n p := by
  simp only [grooveDepth, signedDist, dot3, Prod.fst_sub, Prod.snd_sub, Prod.fst_neg, Prod.snd_neg]
  ring

end CvMeasure
