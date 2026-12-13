"""Compare Stage-3 no-resampling controls against original benchmark fold results.

Usage:
python check_historical_fold_match.py --old "/path/results_raw_folds(...).csv" \
    --control "/path/sota5_no_resampling_control.csv"
"""
from __future__ import annotations
import argparse
import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--old', required=True, help='Original benchmark fold-level results CSV')
    ap.add_argument('--control', required=True, help='Stage-3 no-resampling control CSV')
    ap.add_argument('--tol', type=float, default=1e-6)
    args = ap.parse_args()
    old = pd.read_csv(args.old, keep_default_na=True)
    control = pd.read_csv(args.control)
    cols = ['dataset','fold','classifier']
    old_none = old.loc[old['sampler'].isna() | old['sampler'].astype('string').str.lower().isin(['none','noresampling','no resampling']).fillna(False)].copy()
    if old_none.empty:
        raise ValueError('Could not identify no-resampling sampler in original CSV')
    if control.duplicated(cols).any() or old_none.duplicated(cols).any():
        raise ValueError('Duplicate dataset-fold-classifier keys')
    merge = control.merge(old_none[cols+['f1_macro','accuracy']], on=cols, how='left', suffixes=('_new','_old'), indicator=True, validate='one_to_one')
    merge['abs_d_f1'] = (merge.f1_macro_new-merge.f1_macro_old).abs()
    merge['abs_d_accuracy'] = (merge.accuracy_new-merge.accuracy_old).abs()
    bad = merge[merge['_merge'].ne('both') | (merge.abs_d_f1 > args.tol) | (merge.abs_d_accuracy > args.tol) |
                merge.f1_macro_old.isna() | merge.f1_macro_new.isna()]
    print(f'Compared {len(merge)} no-resampling dataset-fold-classifier blocks')
    print('Largest absolute F1 difference:',merge.abs_d_f1.max())
    print('Largest absolute accuracy difference:',merge.abs_d_accuracy.max())
    if len(bad):
        print('\nMISMATCHED BLOCKS:')
        print(bad[cols+['f1_macro_new','f1_macro_old','accuracy_new','accuracy_old','abs_d_f1','abs_d_accuracy','_merge']].to_string(index=False))
        raise SystemExit('FAILED: benchmark parity is not established; do not merge experiment results')
    print('PASSED: all new no-resampling scores match the historical values within tolerance')


if __name__ == '__main__':
    main()
