# strengthening_kit

Robustness, extension and demethylation analyses of the CTCF result and of the gene-versus-control
comparison: Supplementary Section S1.6, Supplementary Tables S18-S22 and Supplementary Data S19
(`data/strengthening_kit_results.zip`, which holds the result files, per-site tables and console
output of the reported runs).

The scripts import the modules of the main analysis (`myc_facilitated_diffusion.py`,
`closed_form_checks.py`, `ctcf_anchored_panel.py`, ...), so landscapes, closed forms and statistics are
the same. Put this folder next to the main scripts and run from there:

```
python3 strengthening_kit/00_check_setup.py      # packages, input files, disk and network
bash strengthening_kit/run_all.sh                # steps 00-11
bash strengthening_kit/run_followups.sh          # steps 12, 09 again (with the domain annotation) and 13
```

Downloads go to `sk_data/` (8-12 GB; downloads resume after an interruption), results to `sk_out/`,
console output to `sk_logs/` and `sk_out/reports/`. The scripts use at most 10 processes
(`SK_MAX_PROCS` lowers this) and pin BLAS to one thread. `pyBigWig` is needed for the bigWig steps.

The reproduction checks of steps 03-05 compare against outputs of the main analysis
(`ctcf_anchored_scan.csv`, `ctcf_scale_summary.json` and the WGBS extracts the main scripts write), so run
the main analysis first or put those files next to the scripts. All four checks reproduced the published
analysis exactly.

| Script | What it does | Reported in |
| --- | --- | --- |
| `00_check_setup.py` | packages, input files, disk and network | |
| `01_provenance.py` | laboratory, protocol and processing pipeline of every ENCODE file used, from the ENCODE portal | Methods, Section S1.6 |
| `02_fetch_data.py` | downloads: ENCODE peaks, fold-change bigWigs, WGBS replicate 2, WGBS and CTCF ChIP-seq of HepG2, A549 and H1, NRF1 ChIP-seq, Genome in a Bottle and dbSNP variants, hg38 sequence (UCSC), JASPAR matrices, partially methylated domain annotation (Zhou et al. 2018) | |
| `03_scan_sites.py` | peak unions and motif scans for every comparison; check against the published scan | Section S1.6 |
| `04_extract_wgbs_and_snps.py` | one pass over each WGBS file, 100-kb bins, bases at known variants; check against the published extraction | Section S1.6 |
| `05_ctcf_robustness.py` | single-laboratory ChIP-seq pairs, fold-change occupancy, read depth, genetic variants, measurement precision, motifs without a CpG, half-width chosen on half of the chromosomes, copy number; check against Table S17 | Table S18 |
| `06_kinetic_readouts.py` | exact search time to each motif (sparse linear solve of the backward equation), checked against the analytic result and stochastic simulation | Table S20 |
| `07_other_cell_lines.py` | CTCF analysis and closed-form panel analysis for every pair of five cell lines | Table S19 |
| `08_nrf1.py` | the CTCF analysis for NRF1 | Table S19 |
| `09_genome_wide_offset.py` | K562-minus-GM12878 methylation in 100-kb bins, its covariates and domains | Results, Section S1.6 |
| `10_hct116_discovery.py` | lists HCT116 DNMT-knockout data sets (not used in the article) | |
| `11_collect_results.py` | writes `sk_out/RESULTS_SUMMARY.txt` | |
| `12_followups.py` | motif position and strand, CpG density, confidence intervals of the search-time comparison, panel loci against their surroundings | Tables S20, S21 |
| `13_demethylation_test.py` | which baseline methylation predicts the change in CTCF binding after 5-aza-2'-deoxycytidine treatment (GEO GSE50610, processed by ChIP-Atlas) | Table S22 |
| `sk_common.py`, `sk_genome.py`, `sk_wgbs.py`, `sk_kinetics.py` | shared helpers | |
| `run_all.sh`, `run_followups.sh` | run the steps in order and keep their logs | |
