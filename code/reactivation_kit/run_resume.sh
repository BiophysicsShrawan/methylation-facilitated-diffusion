#!/usr/bin/env bash
# Finish the external phase after the first run stopped (network timeout in R11):
#   R10 new HCT116 configuration (title-based classification, duplicates removed, Roseman DMSO vs DNMT1i added)
#   R11 every contrast, with download retries and solver scores computed once per methylation store
#   R14 the same-learner (L1-logistic) A/B/C ladder, K562 and external
#   R12 failures, R09 figure, R13 summary and results zip
# Run from your meth-data folder:   bash reactivation_kit/run_resume.sh
set -euo pipefail
export SK_MAX_PROCS=${SK_MAX_PROCS:-10}
export MPLCONFIGDIR="$PWD/rk_out/.mpl"
mkdir -p rk_out "$MPLCONFIGDIR"
K=reactivation_kit
LOG=rk_out/run_resume.log
run() { echo "=== $*  $(date '+%F %T')" | tee -a "$LOG"; python3 "$K/$1.py" "${@:2}" 2>&1 | tee -a "$LOG"; }
run R10_hct116_discovery --overwrite
run R11_external
run R14_linear_ladder
run R12_failures
run R09_figure
run R13_summary
echo "Resume finished: send rk_out/reactivation_results.zip" | tee -a "$LOG"
