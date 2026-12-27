"""Analytic Gaussian fixed-fold null precision planning; no simulation or inference.

Freeze observed folds for this approximation only. Under an M2 mean and spherical
errors, the added-predictor CV SSE contrast is a quadratic form. Its variance is
2 sigma^4 tr(A^2), using expected null SSE as a fixed denominator approximation.
This does not account for outcome-adaptive folds, model misspecification, or
heteroskedasticity; it supplies a planning SD, never a confidence bound.
"""
import json
import numpy as np
import pandas as pd
from scipy import stats
from analysis_common import *
from prediction_core import design
if __name__=='__main__':
 d,m=load_data();roi='Left-Hippocampus';vol=m.set_index('roi_name').loc[roi,'structural_variable'];rows=[]
 for o in OUTCOMES:
  sub=d.loc[eligibility(d,roi,vol,o,prediction=True)];n=len(sub);y=sub[o].to_numpy()
  X,_,_=design(sub,sub,['Age','Education','eTIV_mm3',vol]);mu=X@np.linalg.lstsq(X,y,rcond=None)[0];sigma2=np.sum((y-mu)**2)/(n-X.shape[1]);A=np.zeros((n,n))
  for rep in range(20):
   f=constrained_folds(y,sub.model,17000+rep);Ar=np.zeros((n,n));den=0
   for k in range(5):
    train=np.flatnonzero(f!=k);test=np.flatnonzero(f==k)
    Z,T,_=design(sub.iloc[train],sub.iloc[test],['Age','Education','eTIV_mm3',vol]);pinv=np.linalg.pinv(Z)
    x=sub[roi].to_numpy();gamma=pinv@x[train];res=x[train]-Z@gamma;u=x[test]-T@gamma
    aa=np.zeros(n);aa[train]=res/(res@res)
    vv=np.zeros(n);vv[test]=u;vv[train]=-pinv.T@(T.T@u)
    Ar+=np.outer(vv,aa)+np.outer(aa,vv)-(u@u)*np.outer(aa,aa)
    den+=np.sum((mu[test]-mu[train].mean())**2)+len(test)*sigma2*(1+1/len(train))
   A+=Ar/den/20
  mean=sigma2*np.trace(A);sd=np.sqrt(2*sigma2**2*np.sum(A*A))
  # Check M2 mean annihilation and symmetry of the quadratic contrast.
  assert np.allclose(A,A.T,atol=1e-12) and np.linalg.norm(A@mu)<1e-8
  rows.append(dict(outcome=o,roi=roi,N=n,conditional_null_mean_delta=mean,conditional_null_SD_delta=sd,Gaussian_95pct_upper_planning_location=mean+stats.norm.ppf(.95)*sd,valid_confidence_bound=False))
 write_tsv(pd.DataFrame(rows),ROOT/'results/validation/conditional_cv_precision.tsv')
 print(pd.DataFrame(rows).to_string(index=False))
