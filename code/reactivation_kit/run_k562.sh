#!/usr/bin/env bash
# K562 phase: cohort, features, solver, A/B/C models, shuffle test, spacing rules, figure, summary.
# Run from your meth-data folder:   bash reactivation_kit/run_k562.sh
# Uses at most 10 processes (SK_MAX_PROCS=4 bash reactivation_kit/run_k562.sh to use fewer).
set -euo pipefail
export SK_MAX_PROCS=${SK_MAX_PROCS:-10}
#export MPLCONFIGDIR=${MPLCONFIGDIR:-$PWD/rk_out/.mpl}
export MPLCONFIGDIR="$PWD/rk_out/.mpl"
mkdir -p rk_out "$MPLCONFIGDIR"
K=reactivation_kit
LOG=rk_out/run_k562.log
for s in R00_check_setup R01_fetch_k562 R02_motif_scan R03_meth_extract R04_build_cohort R05_solver_scores \
         R06_models R07_shuffle R08_spacing R09_figure R13_summary; do
    echo "=== $s  $(date '+%F %T')" | tee -a "$LOG"
    python3 "$K/$s.py" 2>&1 | tee -a "$LOG"
done
echo "K562 phase finished: send rk_out/reactivation_results.zip" | tee -a "$LOG"
