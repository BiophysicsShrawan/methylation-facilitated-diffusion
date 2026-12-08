# Reactivation kit

**The question (from your supervisor).** Among CTCF motifs that are silent in untreated cells, does the
*spatial arrangement* of DNA methylation around the motif predict which ones gain CTCF after
demethylation? It has to predict beyond motif strength, accessibility and the methylation of the
motif itself.

The kit runs on your machine from the `meth-data` folder. It reuses `strengthening_kit/` (downloads, the 2bit
reader, the JASPAR matrix, the published model constants), uses **at most 10 processes**, and publishes or
uploads nothing.

## What it does (your supervisor's four steps)

| Step | Script | What happens |
|---|---|---|
| 1. Difficult test set | `R02`, `R03`, `R04` | Every MA0139.1 hit in hg38 (relative score ≥ 0.80). Unbound means no untreated CTCF peak within 200 bp in any untreated K562 data set; the site must also be outside the blacklist, mappable, and below the 99th percentile of untreated signal. Methylation must be adequate (≥ 5 CpGs with ≥ 3 reads within 1 kb, and the motif CpG measured). Gained vs silent is called from the replicate ChIP-seq, with a moderated replicate SE for weak signals. The subgroup of highly methylated motifs (≥ 0.7) is defined in advance. |
| 2. Models A, B, C | `R05`, `R06` | **A** = motif score, untreated CTCF signal, accessibility, motif-position methylation (core positions 2 and 12), CpG density, GC, read depth. **B** = A + methylation in 9 distance bands per side (motif ± 2 bp excluded). **C** = B + the first-passage solver's predicted change in search time under a demethylation scenario. Five chromosome-grouped folds; the scenario (fraction removed f, D0) is chosen *inside* each training set. Gradient boosting is the primary model and spline-logistic the secondary. **C vs B is the decisive comparison.** |
| 3. Shuffle test | `R07` | Methylation is permuted among CpGs of the same band and side. Positions, motif CpGs and band means stay fixed, so A and B see identical data. The solver is recomputed and the prediction repeated: all bands at once (null distribution), then near / mid / far / outer one at a time to find where the arrangement matters. |
| 4. External prediction | `R10`, `R11` | Features, physical parameters, scenario and models are frozen in K562 (SHA-256 checked). They are tested on HCT116: genetic (DNMT1/DNMT3B DKO, GSE50610) and chemical (DNMT1 inhibitor GSK3484862, GSE217760; 5-aza from GSE182104-8 if reachable). Results are reported for all sites, for sites whose coordinates were **never in training**, and for each site predicted by the K562 fold model that never saw its chromosome. |
| Failures | `R12` | Post-treatment methylation, used only after prediction, splits the errors into "barely demethylated" and "demethylated but silent", and runs an oracle check. |
| Main figure | `R09` | Average precision of A/B/C; among matched silent motifs, the fraction that gained in the predicted-strong vs predicted-weak third (absolute fractions, counts, 10-Mb block CIs); shuffle null; where the arrangement matters. |
| Venue rules | `R13` | Applies the three NAR criteria and the alternative routes, and writes `rk_out/reactivation_results.zip`. |
| Spacing rules | `R08` | Distance profile (A + one band vs A), 5′ vs 3′, an L1 rule and a depth-3 tree (the NAR alternative if B ≈ C). Both rules are frozen for HCT116. |
| Same-learner ladder | `R14` | A, B, C (and A + solver) refitted with one L1-logistic learner, its penalty chosen by inner chromosome folds, so B − A and C − B are not confounded with the learner. Frozen and applied to every HCT116 contrast. Added in version 2. |

Only pre-treatment data enter any prediction. The demethylation scenario is chosen in K562 and then frozen.

## Before you run

```bash
python3 -m pip install --user scikit-learn joblib pyBigWig biopython matplotlib   # if R00 reports them missing
```
Unzip so that `reactivation_kit/` sits next to `strengthening_kit/` inside `meth-data`.

- **Inputs reused:** the K562 WGBS (`ENCFF660IHA.bed.gz`, rep2), `sk_data/hg38.2bit`, the ChIP-Atlas files of step 13 and `K562_CTCF_chip_peaks.bed.gz`.
- **Downloads:** the ENCODE blacklist (GitHub) and the K562 ATAC fold-change bigWig (ENCODE) if it isn't on disk.
- **External phase:** HCT116 ChIP-Atlas tracks (bisulfite bigWigs can be 0.5–1 GB each).
- **Disk:** about 3 GB (K562) + 3–5 GB (HCT116).
- **Memory:** with less than 12 GB free, run with `SK_MAX_PROCS=4`.

## Run

```bash
cd meth-data
python3 reactivation_kit/R00_check_setup.py        # packages, inputs, network, self-tests (must say "All checks passed")
bash reactivation_kit/run_k562.sh                  # K562 phase, ~3-5 h on 10 processes
bash reactivation_kit/run_external.sh              # HCT116 phase, ~3-6 h (downloads included)
bash reactivation_kit/run_resume.sh                # version 2: R10 (new configuration), R11, R14, R12, R09, R13
```
**What to send back:** `rk_out/reactivation_results.zip` after each phase. It holds the reports, JSON, figure and logs, under 5 MB.

**If something stops:** every step can be re-run on its own (`python3 reactivation_kit/R0X_....py`). Downloads resume, and finished stores, scans and caches are reused. After R04, look at the power check: with fewer than ~100 gained sites, send me the report before going on.

**HCT116 configuration:** `R10` writes `rk_out/hct116_config.json` from GEO and ChIP-Atlas. Look at its table (`rk_out/reports/R10_hct116_discovery.txt`):
- Set `"use": false` to skip a contrast.
- Replace any entry by `{"path": "your/file"}` to use a local file.
- Re-running R10 never overwrites your edited file; its new proposal goes to `hct116_config.new.json`.
- `--scan-chipatlas` also searches the whole ChIP-Atlas list for other HCT116 data.

**Useful options:**
- `R05 --half-window 2000` gives a faster solver window. The published one is 5000.
- `R06 --label y_strict` (also `y_lenient`, `y_z2`) re-runs with the sensitivity outcome definitions.
- `R07 --perms 20 --group-perms 10 --refit-perms 5`. More shuffles sharpen p but take longer.
- `R12 --k562-post SRX…|file` adds post-treatment K562 methylation if you have it.

## Decision rules (R13)

- **NAR** if all three hold:
  1. frozen C beats B on average precision in HCT116 (block-bootstrap CI > 0);
  2. the gain persists within strata matched on motif score, accessibility, ±1-kb methylation and motif methylation (K562);
  3. the shuffle test removes C's gain (p < 0.05), localised to at least one band group.
- **NAR alternative** if B ≈ C, but the flank bands add to A in K562 (boosting or the R14 linear ladder) and the frozen linear B − A gain holds in HCT116 (CI > 0 in at least one contrast, negative in none). Without the ladder, the frozen L1 rule beating A stands in.
- **Biophysical Journal** if A ≈ B with both learners: motif methylation and accessibility explain nearly everything. The current paper then stays focused on occupancy vs search time.
- In between, R13 says which criteria hold and what that implies.

## Version 2 (after the first full run)

- **Why:** the external run stopped on a network timeout (ChIP-Atlas SSL handshake), R10 had misread some GEO titles, and the L1 rule beat boosted A, B and C in K562 and HCT116, so the learner had to be separated from the features.
- **R10:** condition and assay come from the sample title (series-wide protocol text is only a fallback), so DMSO controls are no longer called treated; `_input_` libraries and HaloTag/dTAG samples are excluded; SuperSeries repeats are removed. New contrasts: Roseman 2025 DMSO vs DNMT1 inhibitor in HCT116 and in K562. Every GEO, ChIP-Atlas and ENCODE request is retried (`RK_DL_TRIES`, `RK_DL_WAIT`). Section 5 lists what changed from the previous configuration; `--overwrite` keeps the old file as `hct116_config.json.bak-<time>`.
- **R11:** downloads retried with longer waits; a failed contrast no longer stops the others (re-run it with `--only NAME`); solver scores are computed once per methylation store and cached.
- **R14:** the same-learner ladder (table above). **R13:** reports the ladder and uses it in the decision.
- **R09:** panel a has one row per data set, so five or more contrasts fit; small shares keep enough decimals (0.057%, not 0.1%); panel c's title stays true when C does not beat B.
- `run_resume.sh` runs R10 `--overwrite`, R11, R14, R12, R09 and R13 and logs to `rk_out/run_resume.log`.

## Pre-specified settings (fixed before any outcome was seen)

- **Motif:** MA0139.1, relative score ≥ 0.80. Motif window = any CpG with a cytosine within the motif ± 2 bp.
- **Bands (bp from the motif edge, each side):** 3–25, 25–50, 50–100, 100–200, 200–400, 400–700, 700–1000, 1000–2000, 2000–5000.
- **Signal and coverage:** unbound within 200 bp; ChIP signal = motif centre ± 100 bp; pseudocount 0.1 RPM; CpG measured at ≥ 3 reads.
- **Outcome:**
  - gained = treated peak in ≥ 1 replicate, pooled log2 ≥ 1, and log2 ≥ 0.58 in every treated replicate;
  - silent = no treated peak and log2 < 0.58;
  - everything else is ambiguous (kept for the continuous analyses).
- **Solver:** the published landscape and constants (U_max 1.5 kT, koff0 2/s, kon 4/s, D3D 5e7). Window ± 5 kb, target = motif centre ± 6 bp, search time from a uniform bound start. Scenario grid f ∈ {0.25, 0.5, 0.75, 1.0} × D0 ∈ {1e5, 1e6, 1e7}; the default for C_fix is f = 0.5, D0 = 1e6.
- **Statistics:** 5 chromosome folds, 10-Mb block bootstrap (1000), subgroup motif methylation ≥ 0.7.

## Checks done before delivery

- **Self-tests (R00, also run on your machine):**
  - the fast solver matches `sk_kinetics.mfpt` (relative difference 3e-8);
  - the landscape matches `build_dense_landscape` exactly;
  - the numpy motif scan matches the published `best_hit`;
  - the weighted AP and AUC match scikit-learn.
- **Synthetic worlds** (12 chromosomes, ~9,500 planted motifs, K562 and HCT116 files at the kit's download paths, mocked GEO and ChIP-Atlas answers):
  - **Planted arrangement effect:** C > B in K562 and in frozen HCT116, the shuffle test localised the planted band (100–400 bp), R12 recovered the planted "barely demethylated" failures, and R13 returned NAR.
  - **Null world (no flank effect):** B − A and C − B were both null (CIs include 0), so nested selection leaks nothing.
