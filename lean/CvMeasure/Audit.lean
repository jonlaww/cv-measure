/-
CvMeasure.Audit — prints the axioms that each headline theorem depends on.
A verified theorem shows only Lean's three standard axioms
(`propext`, `Classical.choice`, `Quot.sound`) and never `sorryAx`.
-/
import CvMeasure.Plane
import CvMeasure.Space
import CvMeasure.Area
import CvMeasure.ErrorBounds

open CvMeasure

#print axioms circle_to_set_isLeast
#print axioms nearestOnSegment_le
#print axioms min_clearance_segment
#print axioms hole_edge_clearance_perp
#print axioms circle_one_side
#print axioms abs_signedDist_isLeast
#print axioms signedDist_error_le
#print axioms lagrange_identity
#print axioms triArea3_rotate
#print axioms area_unionAll
#print axioms surface_area_eq_sum_formula
#print axioms clearance_error_bound
#print axioms conformance_pass
#print axioms conformance_fail
#print axioms length_error_bound
#print axioms weighted_sum_error_bound
