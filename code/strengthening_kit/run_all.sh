#!/usr/bin/env bash
# Run every step in order, from your meth-data folder:
#
#     bash strengthening_kit/run_all.sh                 # everything (downloads ~8-12 GB first)
#     bash strengthening_kit/run_all.sh --skip-fetch    # data already downloaded
#     bash strengthening_kit/run_all.sh --skip-dbsnp    # everything except the 1.5-GB dbSNP file
#
# Logs go to sk_logs/, results to sk_out/, downloads to sk_data/.
# A failing step is reported and the next one still runs; re-run any single
# step with:  python3 strengthening_kit/<step>.py
set -u
if [ ! -f myc_facilitated_diffusion.py ] || [ ! -f closed_form_checks.py ]; then
    echo "Run this from your meth-data folder (myc_facilitated_diffusion.py and closed_form_checks.py must be here)."
    exit 1
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export SK_MAX_PROCS="${SK_MAX_PROCS:-10}"
PY="${PYTHON:-python3}"
KIT="$(dirname "$0")"
mkdir -p sk_logs
SKIP_FETCH=0
FETCH_ARGS=""
for a in "$@"; do
    case "$a" in
        --skip-fetch) SKIP_FETCH=1 ;;
        --skip-dbsnp) FETCH_ARGS="--skip-dbsnp" ;;
        *) echo "unknown option $a"; exit 1 ;;
    esac
done

declare -a FAILED=()
run() {
    local step="$1"; shift
    echo ""
    echo "################################################################################"
    echo "# $step  $(date '+%H:%M:%S')"
    echo "################################################################################"
    "$PY" "$KIT/$step.py" "$@" 2>&1 | tee "sk_logs/$step.log"
    local st=${PIPESTATUS[0]}
    if [ "$st" -ne 0 ]; then
        FAILED+=("$step")
        echo ">>> $step exited with status $st (see sk_logs/$step.log)"
    fi
}

run 00_check_setup
run 01_provenance
if [ "$SKIP_FETCH" -eq 0 ]; then
    run 02_fetch_data $FETCH_ARGS
fi
run 03_scan_sites
run 04_extract_wgbs_and_snps
run 05_ctcf_robustness
run 06_kinetic_readouts
run 07_other_cell_lines
run 08_nrf1
run 09_genome_wide_offset
run 10_hct116_discovery
run 11_collect_results

echo ""
if [ "${#FAILED[@]}" -gt 0 ]; then
    echo "Steps that failed: ${FAILED[*]}  -- send their logs from sk_logs/ along with sk_out/RESULTS_SUMMARY.txt"
else
    echo "All steps finished. Send sk_out/RESULTS_SUMMARY.txt (and sk_out/reports/ if you can)."
fi
