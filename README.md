# Code and data: methylation-driven facilitated diffusion tested against genome-scale data

Code, per-locus results and console logs for Choudhary S.K. and Bhattacherjee A., "Limits of inferring transcription-factor search kinetics from genome-wide DNA methylation and occupancy data" (submitted to NAR Genomics and Bioinformatics).

Archived version: https://doi.org/10.5281/zenodo.24964151. Repository: https://github.com/BiophysicsShrawan/methylation-facilitated-diffusion.

The analyses drive a stochastic facilitated-diffusion model with ENCODE whole-genome bisulfite sequencing data from K562 and GM12878 cells at six gene promoters and 178 blind control loci, and test it against chromatin accessibility and CTCF occupancy. Because the model obeys detailed balance, its dwell time, bound fraction and local occupancy also have exact closed forms (Supplementary Section S1.5), which `closed_form_checks.py`, `ctcf_scale_followup.py` and `meanfield_and_sparse.py` compute.

## Input data

The inputs of the main analyses are public at the ENCODE portal (https://www.encodeproject.org) and are not stored here; the `fetch_encode_*.py` scripts download them. The scripts in `code/strengthening_kit/` also use public files from UCSC, JASPAR, Genome in a Bottle, dbSNP, GEO and ChIP-Atlas and the partially methylated domain annotation of Zhou et al. (2018), which they download themselves (see the README there).

| Assay | K562 | GM12878 |
| --- | --- | --- |
| WGBS, replicate 1 (main analysis) | ENCFF660IHA | ENCFF570TIL |
| WGBS, replicate 2 | ENCFF328NMN | ENCFF614QHA |
| WGBS experiment | ENCSR765JPC | ENCSR890UQO |
| ATAC-seq fold change over control | ENCFF798GCW (ENCSR956DNB) | ENCFF487LOB (ENCSR095QNB) |
| ATAC-seq peaks (superseded analysis) | ENCFF738NOA | ENCFF917REN |
| CTCF ChIP-seq IDR peaks | ENCFF042WXA (ENCSR000DWE) | ENCFF138REW (ENCSR000DZN) |

CTCF motif: JASPAR MA0139.1. Genome: GRCh38.

## Layout

- `code/` scripts (table below)
- `code/strengthening_kit/` robustness, extension and demethylation analyses (Supplementary Section S1.6; README there)
- `data/` Supplementary Data files S1-S20 (table below)
- `data/summaries/` summary JSON files with every reported statistic
- `data/extra/` panel definitions and per-promoter accessibility values
- `logs/` unedited console output of the reported runs
- `figures/` final figures: PNG at 600 dpi at their printed size, and PDF
- `figures/si_figures/`, `figures/publication_figures/` source data plotted in Supplementary Figures S1-S4 and S6; to redraw those figures run `python3 ../code/make_supp_figures.py` inside `figures/`

## Running

Put the scripts and the downloaded ENCODE files in one folder and run the scripts there with Python 3 (package versions in `requirements.txt`). Random seeds are fixed (`numpy.random.SeedSequence`, with per-locus seeds from `zlib.crc32` of the locus and cell-line names), so reruns reproduce the logs. Revision scripts cap simulation processes with the environment variable `REVISION_MAX_PROCS` (default 10). The closed-form analyses (`meanfield_and_sparse.py`, `closed_form_checks.py`, `ctcf_scale_followup.py`) need no simulation.

## Scripts

| Script | Role |
| --- | --- |
| `fetch_encode_wgbs.py` | Fetches WGBS methylation data; checks CpG context of candidate files |
| `myc_facilitated_diffusion.py` | Core model: landscape construction, stochastic simulation, single-locus driver |
| `multi_locus_methylation_kinetics.py` | 53-locus panel, control-locus generation, residual-outlier and concentration tests |
| `myc_parameter_sensitivity.py` | MYC-only parameter sweep (Figure S1) |
| `actb_sensitivity_sweep.py` | ACTB-specific sweep run before the data correction (Supplementary Data S5) |
| `recompute_actb_trend.py` | 12/27/47-locus panel-size trend (Figure S6B) |
| `fetch_encode_accessibility.py` | ATAC-seq peak fetch (superseded analysis, Section S1.4) |
| `validate_accessibility.py` | Superseded peak-based accessibility analysis (Table S3) |
| `fetch_encode_ctcf_chip.py` | CTCF ChIP-seq peak fetch |
| `validate_ctcf_chip.py` | Superseded general-panel CTCF analysis (Section S1.4) |
| `generate_genomewide_control_panel.py` | Builds the 131 control loci on 17 further chromosomes |
| `fix_genomewide_locus_names.py` | Helper: locus-name clean-up for the genome-wide panel |
| `run_genomewide_panel.py` | Simulates the genome-wide panel |
| `revision_common.py` | Helper: WGBS caches, ENCODE access, process-capped ensembles |
| `revision_stats.py` | Fisher-z intervals, ANCOVA and power (Table S10) |
| `meanfield_and_sparse.py` | Closed forms; interpolated and sparse landscapes (Table S12) |
| `wgbs_replicates.py` | WGBS biological replicates (Table S13) |
| `followup_checks.py` | Window-scale accessibility; replicate tau_eq (Table S13) |
| `accessibility_v2.py` | Fold-change accessibility tests and positive control (Table S11) |
| `ctcf_anchored_panel.py` | CTCF-site panel and positive control (Table S14) |
| `closed_form_checks.py` | Read-depth filters and exact CTCF occupancy at all sites (Tables S15-S16) |
| `ctcf_scale_followup.py` | CTCF scale profile and partial correlations; Figure 4 and Table S17 |
| `add_mannwhitney_robustness.py` | Welch vs Mann-Whitney (Table S9) |
| `full_panel_parameter_sensitivity.py` | Full-panel parameter sweep (Table S7) |
| `bh_fdr.py` | Benjamini-Hochberg correction of the superseded tests (Table S6) |
| `generate_schematic_figure_landscape.py` | Figure 1 |
| `make_figures_v3.py` | Figures 2, 5 and S5; confidence intervals of Table S14 |
| `generate_validation_figures.py` | Figure 6 (accessibility) |
| `make_supp_figures.py` | Figures S1-S4 and S6 at 600 dpi, from the source data in figures/si_figures and figures/publication_figures |
| `generate_publication_figures.py` | Source data for Figure S6 (figures/publication_figures) |
| `generate_si_figures.py` | Source data for Figures S1-S4 (figures/si_figures) |
| `generate_fig6.py` | Superseded genome-wide figure (now Figure 5C) |
| `make_supp_tables.py` | Tables S8-S10 |
| `make_supp_tables_v2.py` | Tables S11-S14 |

## Supplementary Data files

| Item | File(s) | Content |
| --- | --- | --- |
| S1 | `multi_locus_results_with_accessibility.csv` | 53-locus panel: coordinates, CpG counts, methylation, dwell time, fraction bound, Welch statistics (Figures S3, S4, S6A) |
| S2 | `multi_locus_center_concentration.csv` | Positional concentration statistics and residuals (Figure S2) |
| S3 | `multi_locus_residual_outliers.csv`, `actb_panel_size_trend.json` | Residual-outlier test, six genes (Table S1); ACTB residual significance as the control panel grew (Figure S6B) |
| S4 | `accessibility_validation_summary.json` | Superseded peak-based accessibility correlations (Tables S3, S6) |
| S5 | `actb_parameter_sensitivity.json` | ACTB-specific sweep before the data correction (Section S1.1) |
| S6 | `MYC_sensitivity_sweep.json` | MYC-only parameter sweep (Figure S1) |
| S7 | `ctcf_validation_summary.json` | Superseded general-panel CTCF correlations (Table S6) |
| S8 | `full_panel_parameter_sensitivity.json` | 53-locus parameter sweep (Table S7) |
| S9 | `multi_locus_mannwhitney_robustness.csv` | Welch and Mann-Whitney p-values, 53 loci (Table S9) |
| S10 | `genomewide_full_panel_results.csv` | All 184 loci (Figure 5, Table S10) |
| S11 | `meanfield_exact.csv` | Closed-form dwell times on both landscapes, 184 loci (Figures 2, 5C, S5) |
| S12 | `perworker_interp_locus_summary.csv`, `perworker_sparse_locus_summary.csv` | Per-locus dwell-time differences with 95% CIs on both landscapes (Table S12) |
| S13 | `accessibility_v2_tests.csv`, `accessibility_v2_summary.json`, `followup_window_scale.csv` | Accessibility tests, positive control, window scale (Figure 6, Table S11) |
| S14 | `wgbs_replicates_locus.csv`, `followup_replicate_tau.csv` | WGBS replicate analysis (Table S13) |
| S15 | `ctcf_anchored_scan.csv`, `ctcf_anchored_sim.csv` | CTCF-site scan and simulations (Table S14) |
| S16 | `coverage_robustness_loci.csv` | Exact dwell times with every CpG and with >=5 or >=10 reads (Table S15) |
| S17 | `ctcf_closed_form_sites.csv`, `closed_form_checks_summary.json` | Exact local occupancy at all 2,093 CTCF sites (Tables S15-S16) |
| S18 | `ctcf_scale_sites.csv`, `ctcf_scale_profile.csv`, `ctcf_scale_summary.json` | CTCF scale profile: per-site differences at every half-width and the correlations (Figure 4, Table S17) |
| S19 | `strengthening_kit_results.zip` | Robustness, extension and demethylation analyses: result files, per-site tables and console output (Section S1.6, Tables S18-S22) |
| S20 | `reactivation_results.zip` | Reactivation test after demethylation: cohort summaries, model results, frozen-model checksums, figure data and console output (Section S1.7, Tables S23-S30, Figure 3); code in `code/reactivation_kit/` (steps R00-R14) and `code/make_fig_reactivation.py` |

## Licence and citation

MIT licence (see `LICENSE`). Please cite the article above; `CITATION.cff` holds the metadata Zenodo uses.

Prepared 2026-12-08.
