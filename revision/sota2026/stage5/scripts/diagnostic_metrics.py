"""Pure, testable diagnostics for numeric oversampling results.

Mean/std convention matches the historical _distribution_snapshot in
new_pipeline.py: ddof=0 featurewise summaries, averaged across augmented
classes and then features. Each generated synthetic sample is compared with
ORIGINAL training-fold observations only (no synthetic-to-synthetic leakage).
"""
from __future__ import annotations
import numpy as np
from sklearn.neighbors import NearestNeighbors


def distribution_snapshot(x_before, y_before, x_after, y_after):
    x_before = np.asarray(x_before, dtype=float)
    y_before = np.asarray(y_before)
    x_after = np.asarray(x_after, dtype=float)
    y_after = np.asarray(y_after)
    classes, counts = np.unique(y_before, return_counts=True)
    max_n = int(max(counts))
    target = [c for c, n in zip(classes, counts) if n < max_n]
    metrics = dict(BeforeMean=[], AfterMean=[], BeforeStd=[], AfterStd=[],
                   MeanShiftAbs=[], StdShiftAbs=[], GeneratedCount=[])
    for c in target:
        xb, xa = x_before[y_before==c], x_after[y_after==c]
        if len(xb)==0 or len(xa)==0:
            continue
        mb, ma = xb.mean(axis=0), xa.mean(axis=0)
        sb, sa = xb.std(axis=0,ddof=0), xa.std(axis=0,ddof=0)
        for key, value in {
            'BeforeMean': float(mb.mean()), 'AfterMean': float(ma.mean()),
            'BeforeStd': float(sb.mean()), 'AfterStd': float(sa.mean()),
            'MeanShiftAbs': float(np.abs(ma-mb).mean()),
            'StdShiftAbs': float(np.abs(sa-sb).mean()),
            'GeneratedCount': float(len(xa)-len(xb)),
        }.items():
            metrics[key].append(value)
    return {k: float(np.mean(v)) if v else float('nan') for k,v in metrics.items()} | {
        'AugmentedClasses': len(metrics['BeforeMean'])
    }


def boundary_snapshot(x_before, y_before, x_syn, y_syn, k=5, max_ref=2000, seed=42):
    """Independent shared metric, NOT the internal MoRO gate trace.

    Use means of distances to up to k same-class / other-class original
    training samples; competing class reference cap matches MoRO setting.
    This is diagnostic geometry, not a claim about test-set generalization.
    """
    xb = np.asarray(x_before,dtype=float)
    yb = np.asarray(y_before)
    xs = np.asarray(x_syn,dtype=float)
    ys = np.asarray(y_syn)
    out = {'SynN': len(ys), 'SynDm': float('nan'), 'SynDo': float('nan'),
           'SynSeparation': float('nan'), 'SynRiskFraction': float('nan'),
           'SynNearestWrongFraction': float('nan')}
    if len(ys) == 0:
        return out
    rng = np.random.RandomState(seed)
    dm = np.zeros(len(ys)); do = np.zeros(len(ys))
    for c in np.unique(ys):
        mask = ys == c
        same = xb[yb == c]
        other = xb[yb != c]
        if len(same)==0 or len(other)==0:
            raise ValueError('Synthetic label has no training-class references')
        if len(other) > max_ref:
            # Fixed seed for deterministic reference selection, not random test-data use
            other = other[rng.choice(len(other),max_ref,replace=False)]
        km, ko = min(k,len(same)), min(k,len(other))
        # KD tree can be memory efficient for large datasets, using Euclidean space.
        nn_same = NearestNeighbors(n_neighbors=km,metric='euclidean').fit(same)
        nn_other = NearestNeighbors(n_neighbors=ko,metric='euclidean').fit(other)
        dm[mask] = nn_same.kneighbors(xs[mask])[0].mean(axis=1)
        do[mask] = nn_other.kneighbors(xs[mask])[0].mean(axis=1)
    out.update(SynDm=float(dm.mean()), SynDo=float(do.mean()),
               SynSeparation=float(np.mean(do-dm)),
               SynRiskFraction=float(np.mean(do<=dm)),
               SynNearestWrongFraction=float(np.mean(do<dm)))
    return out


def verify_synthetic(x_before,y_before,x_after,y_after,x_syn,y_syn,tol=1e-8):
    """Validate x_new = originals plus synthetic (multiset, label-aware).

    At the baseline 1e-8 scale values are already standardized. A rounding
    tolerance is used only for export fidelity validation; failed validation
    must never silently pass as valid diagnostic output.
    """
    from collections import Counter
    xb = np.asarray(x_before,dtype=float); xa=np.asarray(x_after,dtype=float)
    xs = np.asarray(x_syn,dtype=float)
    yb=np.asarray(y_before); ya=np.asarray(y_after); ys=np.asarray(y_syn)
    if xa.shape[1] != xb.shape[1] or xs.shape[1] != xb.shape[1]:
        raise ValueError('Feature dimension differs from original')
    if len(xa)!=len(xb)+len(xs) or len(ya)!=len(yb)+len(ys):
        raise ValueError('Augmented vs original + synthetic size mismatch')
    if not (np.isfinite(xa).all() and np.isfinite(xs).all()):
        raise ValueError('Nonfinite features')
    if not set(np.unique(ya)).issubset(set(np.unique(yb))):
        raise ValueError('Unexpected class')
    if not set(np.unique(ys)).issubset(set(np.unique(yb))):
        raise ValueError('Unexpected synthetic class')
    def fingerprint(x,y):
        rounded = np.rint(np.asarray(x)/tol).astype(np.int64)
        return Counter((int(c),*map(int,row)) for row,c in zip(rounded,y))
    actual=fingerprint(xa,ya)
    expected=fingerprint(np.vstack([xb,xs]), np.concatenate([yb,ys]))
    if actual != expected:
        raise ValueError('Returned original+synthetic multiset mismatch')
    return True
