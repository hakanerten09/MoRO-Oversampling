# 2026 extension: recent journal oversampling baselines

This directory is the **additive**, publicly reproducible extension to the MoRO benchmark. The existing `benchmark/` and `revision/` scripts in the repository are unchanged. Results here describe the author's runs; raw folds and derived tables are provided for auditing. The supplementary experiments do **not** replace the original 20-dataset benchmark.

## Structure

- `stage3/scripts/run_sota5_experiment.py` and `imbalancekit_bridge.R`: default-parameter recent journal comparator experiments.
- `stage5/scripts/run_extended_diagnostics.py`, `imbalancekit_diagnostics_bridge.R`, `diagnostic_metrics.py`: distributional and geometric checks, sampler-only timings, and one-factor-at-a-time parameter sensitivity.
- `stage5/historical_reference/new_pipeline.py`: frozen historical implementation used to check MoRO-G fold parity; preserved for reproducibility, not a replacement of `benchmark/`.
- `stage5/scripts/audit_leao_vertebra.py`: targeted LEAO/Vertebra Column investigation.
- `analysis/unified_analysis.py`: reconstructs matched performance, stability, ranks, and tests from fold-level CSVs, without fitting models.
- `results/raw_inputs/`: source fold reports and diagnostic/sensitivity files used in the results package.
- `results/tables_csv/`, `results/tables_tex/`, `results/figures/`: released derived manuscript tables and figures.

## Methods and scope

The primary extension evaluates **MCSMOTE** (Applied Soft Computing, 2025), **VS-SMOTE / VSSMOTE** (Neurocomputing, 2025), **GQEO** (Neural Networks, 2025) and **LEAO** (Neurocomputing, 2026) using R `imbalanceKit` 0.2.0 and its Python CSV adapter. These implementations are package implementations; they are not guaranteed to be byte-identical to the original authors' repositories.

There are **10 numeric OpenML datasets × 5 folds × 3 downstream classifiers** for each of these four algorithms. A fifth method, **UGO**, is evaluated only on **6 binary numeric datasets × 5 folds × (LR, RF)**. UGO is classifier-specific; the tested R internal classifiers (`LogReg` / `RF`) are the corresponding families, not necessarily identical to the scikit-learn hyperparameters. UGO was not evaluated with an unverified LinearSVC surrogate or on multiclass data in these matched studies. A skipped row is not a failure or zero F1.

Do not infer behavior on mixed categorical/numeric data from these numeric experiments. MoRO-Mix is covered by the original benchmark, not the new SOTA extension.

## Exact numeric OpenML IDs

`1462` (Banknote Authentication), `37` (Diabetes), `40671` (Ecoli), `41` (Glass), `53` (Heart Statlog), `30` (Page Blocks), `1488` (Parkinsons), `54` (Vehicle), `1524` (Vertebra Column), `1510` (WDBC).

Data are downloaded from OpenML by the sampling scripts (or loaded from local data with `--data-dir` in Stage 5). OpenML 40671 yielded 327 observations/5 target classes in these experiment runs; OpenML 41 yielded 214 observations/6 target classes; OpenML 1524 was treated as the 310-observation/2-class dataset. Other variants of similarly named datasets must not be substituted silently.

## Environment and running the experiments

Python 3.13 was used for the reference runs (standard packages: NumPy, pandas, SciPy, scikit-learn, imbalanced-learn and OpenML client). R 4.6.2 with **imbalanceKit 0.2.0** was used for the new samplers. Install packages into your own Python/R environments; the original run metadata and code are the authoritative specifications.

From the repository root (PowerShell; substitute your `python` and `Rscript` locations):

```powershell
python revision/sota2026/stage3/scripts/run_sota5_experiment.py --help
python revision/sota2026/stage5/scripts/run_extended_diagnostics.py --help
```

Running Stage 3 produces `sota5_raw_folds.csv` and the matching no-resampling control CSV under its own timestamped output folder. The Stage 5 run validates the matching control before computing diagnostics or sensitivity. Use the existing released control CSV at `results/raw_inputs/sota5_no_resampling_control(1).csv` if regenerating the exact reference partitions. Note that the R adapter logs may include implementation-specific timings; do not compare R subprocess startup time with Python in-process sample time as if these were the same measurement boundary.

Reference diagnostics (PowerShell):

```powershell
python revision/sota2026/stage5/scripts/run_extended_diagnostics.py --mode pilot --experiment diagnostics --control 'revision/sota2026/results/raw_inputs/sota5_no_resampling_control(1).csv'
python revision/sota2026/stage5/scripts/run_extended_diagnostics.py --mode full --experiment diagnostics --control 'revision/sota2026/results/raw_inputs/sota5_no_resampling_control(1).csv' --historical 'revision/sota2026/results/raw_inputs/results_raw_folds(20260903-202647).csv'
python revision/sota2026/stage5/scripts/run_extended_diagnostics.py --mode full --experiment sensitivity --methods MCSMOTE VSSMOTE GQEO LEAO UGO --control 'revision/sota2026/results/raw_inputs/sota5_no_resampling_control(1).csv'
```

Run the sensitivity experiment only after the diagnostics parity gate passes. Pilot output is a smoke test, **not publication evidence**.

## Recompute historical and SOTA comparisons (no R/OpenML required)

```powershell
python revision/sota2026/analysis/unified_analysis.py --input-dir revision/sota2026/results/raw_inputs --output-dir local_recomputed_analysis
```

This produces the 30-block/14-method numeric comparison, the 18-block/17-method historical-plus-recent comparison and the separate 12-block UGO pairing. Friedman and Wilcoxon/Holm analyses are computed separately over matched dataset–classifier blocks and over dataset-level aggregates. The latter is more conservative because the three classifiers on the same dataset are not independent datasets.

The `results/tables_csv/` and `results/tables_tex/` reports are **archived outputs** from the final analysis package and cover distributional, geometric risk, runtime, stability, sensitivity and table corrections in addition to the unified comparison. The archival full-table producer relies on unpublished manuscript snippets for legacy table extraction; those manuscript snippets are intentionally not part of this source-code release. This `unified_analysis.py` is independently runnable with the CSV inputs supplied here.

## Validation and interpretation notes

- New Stage 3: 660 completed method–fold–classifier evaluations; 90 intentionally skipped UGO combinations; no failures. For the no-resampling parity check, all 150 control records matched the historical folds.
- Stage 5: 280 top-level diagnostics configurations with no failures; 800 top-level sensitivity configurations with no failures. Distinguish top-level configurations from UGO internal-classifier rows and downstream model scores.
- Default Stage 3 and Stage 5 sensitivity scoring results match for 660 F1, Accuracy, AP, and generated-count observations.
- **The highest mean F1-macro in the five-method 30-block numeric comparison was MoRO-G (0.824114)**. In a dataset-level five-method Friedman test, p=0.23731, so this does **not** establish a significant difference from all four modern competitors.
- UGO produced no additional synthetic examples in 28 of 60 inner model/fold runs. Do not interpret these as oversampling gains.
- Some historical manuscript global-average-rank entries differ from the original average-rank source file. The verified source-based values are preserved in the released `T05`/`D07` CSV reports; old figures have not been overwritten.
- On Vertebra Column, the LEAO reference implementation generated 440 synthetic rows over five folds, of which **52/440 (11.82%)** fell outside the respective training-fold feature ranges, and **44/440 (10.00%)** contained at least one standardized feature with |z|>5. This is observed dataset/implementation-specific behavior, **not proof of a general algorithm failure or source-code defect**. See the audit CSV files.
- Reported runtime figures are implementation-level, based on different language environments and timing boundaries. They must not be presented as language-neutral algorithm speed rankings.
- Do not retune defaults from test-fold results; the parameter sweeps are sensitivity diagnostics, not a post hoc selection procedure for the primary comparison.

## Scientific provenance

This folder is an additive revision result set. Preserve historical scripts and the inputs, do not mix across applicability scopes, and do not replace original results with any sensitivity setting selected after observing test performance. The public results come from numeric, publicly available OpenML data, not private patient/personnel data.

Please cite the MoRO manuscript once bibliographic details are available. See repository root for licensing.
