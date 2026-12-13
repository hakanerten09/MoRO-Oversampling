import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
from diagnostic_metrics import verify_synthetic,distribution_snapshot,boundary_snapshot


def test_synthetic_reordered_and_unchanged_originals():
    xb=np.array([[0.,0.],[0.25,0.3],[2.,2.],[3.,3.],[3.2,3.2]])
    yb=np.array([0,0,1,1,1])
    xs=np.array([[0.1,0.1],[0.2,0.2]])
    ys=np.array([0,0])
    xa=np.vstack([xb,xs])[[6,0,2,4,1,3,5]]
    ya=np.concatenate([yb,ys])[[6,0,2,4,1,3,5]]
    assert verify_synthetic(xb,yb,xa,ya,xs,ys)
    dist=distribution_snapshot(xb,yb,xa,ya)
    assert dist['GeneratedCount']==2
    bound=boundary_snapshot(xb,yb,xs,ys,k=2)
    assert bound['SynN']==2
    assert bound['SynDo']>bound['SynDm']
    assert bound['SynRiskFraction']==0


def test_zero_synthesis():
    xb=np.array([[0.,0.],[1.,1.],[2.,2.]])
    yb=np.array([0,1,1])
    xs=np.zeros((0,2))
    ys=np.array([],dtype=int)
    assert verify_synthetic(xb,yb,xb.copy(),yb.copy(),xs,ys)
    out=boundary_snapshot(xb,yb,xs,ys)
    assert out['SynN']==0 and np.isnan(out['SynDm'])


def test_bad_augmentation_rejected():
    xb=np.array([[0.,0.],[1.,1.],[2.,2.]])
    yb=np.array([0,1,1])
    try:
        verify_synthetic(xb,yb,xb.copy(),yb.copy(),np.array([[0.1,0.2]]),np.array([0]))
    except ValueError:
        pass
    else:
        raise AssertionError('Mismatch must be rejected')
