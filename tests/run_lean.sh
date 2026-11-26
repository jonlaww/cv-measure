#!/usr/bin/env bash
# Lean proof check: compile all proofs and audit the axioms.
# Run `lake exe cache get` in lean/ first if you want the prebuilt mathlib.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results
(cd lean && lake build 2>&1) | tee results/lean_build.txt
grep -q "Build completed successfully" results/lean_build.txt
if grep -q "sorryAx" results/lean_build.txt; then echo "LEAN: a proof uses sorry"; exit 1; fi
if grep -rnw "sorry\|axiom" lean/CvMeasure/; then echo "LEAN: sorry or axiom in the source"; exit 1; fi
bad=$(grep "depends on axioms" results/lean_build.txt | grep -vc "\[propext, Classical.choice, Quot.sound\]" || true)
{
  echo "revision: $(git rev-parse HEAD 2>/dev/null || echo unknown)$(git diff --quiet 2>/dev/null || echo ' (with local changes)')"
  echo "lean: $(cd lean && lean --version)"
  echo "mathlib: $(grep -B8 '"name": "mathlib"' lean/lake-manifest.json | grep '"rev"' | tr -d ' ",' | cut -d: -f2)"
  echo "theorems: $(cat lean/CvMeasure/*.lean | grep -c '^theorem')"
  echo "audited theorems: $(grep -c 'depends on axioms' results/lean_build.txt)"
  echo "audited theorems with other axioms: $bad"
} | tee results/lean_summary.txt
[ "$bad" = "0" ]
echo "LEAN PROOFS: PASS"
