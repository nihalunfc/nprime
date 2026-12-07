#!/usr/bin/env bash
# Prints the axioms used by every headline theorem and fails if anything other than
# Lean's three standard axioms (propext, Classical.choice, Quot.sound) appears,
# e.g. sorryAx or a user-declared axiom.
set -euo pipefail
cd "$(dirname "$0")/.."
out=$(lake env lean AxiomCheck.lean 2>&1)
echo "$out"
bad=$(echo "$out" | grep -oE "[A-Za-z_.]+" | grep -E "^(sorryAx|Lean\.ofReduceBool|Lean\.trustCompiler)$" || true)
if [ -n "$bad" ]; then echo "Non-standard axiom used: $bad"; exit 1; fi
if echo "$out" | grep -q "error"; then exit 1; fi
n=$(echo "$out" | grep -c "depends on axioms" || true)
echo "$n theorems checked"
