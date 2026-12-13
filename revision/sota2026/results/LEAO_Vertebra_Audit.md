# LEAO / Vertebra Column: targeted reproducibility audit (2026-12-13)

Using the unmodified R adapter and the original five OpenML-1524 train folds, 440 synthetic rows (88/fold) were generated. Independent regeneration exactly matched the archived `StdShiftAbs` per-fold records. Across folds, **52/440 (11.82%)** synthetic rows had at least one value beyond the training fold's min/max and **44/440 (10.00%)** had at least one standardized absolute feature value >5. The largest observed |z| was **241.77** (fold 3).

Per-fold `StdShiftAbs`: 5.092620, 3.294318, 8.545472, 5.142204, 1.449567. Out-of-range synthetic rows: 11, 7, 12, 18, 4 respectively. Out-of-range features were predominantly V1 (48), V2 (46), V4 (44), plus V6 (1), with observations counted per feature and potentially counted in more than one feature.

The abnormal distribution statistics arise from real extreme synthetic coordinates in this implementation and dataset, not an averaging error. The source of the extreme values **inside the LEAO algorithm** has not been established; do not attribute this to a confirmed algorithm bug. Main default-method performance results remain unchanged.

Source: targeted audit input files from the recorded experiment; see `results/LEAO_Vertebra_*_Evidence.csv`.
