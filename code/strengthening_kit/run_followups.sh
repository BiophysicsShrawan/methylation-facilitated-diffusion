#!/usr/bin/env bash
# Follow-up checks after the first kit run, from your meth-data folder:
#
#     bash strengthening_kit/run_followups.sh
#
# 12  gate-04 check, motif position, strand, CpG-free matched, kinetic CIs; downloads the PMD file
# 09  genome-wide offset again, now with the PMD annotation
# 13  causal test: K562 CTCF after 5-aza demethylation (GSE50610 via ChIP-Atlas, ~1-1.5 GB)
#
# Send back: sk_out/followup_results.zip (reports, result JSONs and logs)
set -u
if [ ! -f myc_facilitated_diffusion.py ] || [ ! -d sk_out ]; then
    echo "Run this from your meth-data folder, after run_all.sh (sk_out/ must exist)."
    exit 1
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export SK_MAX_PROCS="${SK_MAX_PROCS:-10}"
export MPLCONFIGDIR="$PWD/sk_logs/mpl"
PY="${PYTHON:-python3}"
KIT="$(dirname "$0")"
mkdir -p sk_logs "$MPLCONFIGDIR"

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

run 12_followups
run 09_genome_wide_offset
run 13_demethylation_test "$@"

# one file to send back: the three reports, every result JSON (full precision for the text) and any failed log
"$PY" - <<'PYEOF'
import glob, os, zipfile
files = sorted(glob.glob("sk_out/*.json")) + [p for p in ("sk_out/reports/12_followups.txt",
        "sk_out/reports/09_genome_wide_offset.txt", "sk_out/reports/13_demethylation_test.txt") if os.path.exists(p)]
files += [p for p in glob.glob("sk_logs/1[23]_*.log") + glob.glob("sk_logs/09_*.log")]
with zipfile.ZipFile("sk_out/followup_results.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in files:
        z.write(f)
print("\nWrote sk_out/followup_results.zip ({} files)".format(len(files)))
PYEOF

echo ""
if [ "${#FAILED[@]}" -gt 0 ]; then
    echo "Steps that failed: ${FAILED[*]}  -- their logs are inside the zip."
fi
echo "Send back: sk_out/followup_results.zip"
