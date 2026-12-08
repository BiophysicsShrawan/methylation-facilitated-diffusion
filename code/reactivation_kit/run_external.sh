#!/usr/bin/env bash
# External phase (after run_k562.sh): HCT116 discovery, frozen predictions, failure analysis, figure, summary.
# Run from your meth-data folder:   bash reactivation_kit/run_external.sh
# R10 writes rk_out/hct116_config.json the first time; if it already exists your edited copy is used.
set -euo pipefail
export SK_MAX_PROCS=${SK_MAX_PROCS:-10}
export MPLCONFIGDIR="$PWD/rk_out/.mpl"
mkdir -p rk_out "$MPLCONFIGDIR"
K=reactivation_kit
LOG=rk_out/run_external.log
for s in R10_hct116_discovery R11_external R12_failures R09_figure R13_summary; do
    echo "=== $s  $(date '+%F %T')" | tee -a "$LOG"
    python3 "$K/$s.py" 2>&1 | tee -a "$LOG"
done
echo "External phase finished: send rk_out/reactivation_results.zip" | tee -a "$LOG"
