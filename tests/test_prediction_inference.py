"""Algebra checks only; these do not validate a permutation scheme."""
import numpy as np

def test_rank_one_sse_contrast_identity():
 # Analytically specified arrays; not a Monte Carlo calibration run.
 t=np.arange(30.);Z=np.column_stack([np.ones(20),t[:20]]);T=np.column_stack([np.ones(10),t[20:]])
 x=np.sin(t);y=np.cos(t*.7)+t*.1
 pinv=np.linalg.pinv(Z);gamma=pinv@x[:20];r=x[:20]-Z@gamma;u=x[20:]-T@gamma
 a=np.zeros(30);a[:20]=r/(r@r);v=np.zeros(30);v[20:]=u;v[:20]=-pinv.T@(T.T@u)
 A=np.outer(v,a)+np.outer(a,v)-(u@u)*np.outer(a,a)
 p2=T@pinv@y[:20];p4=np.column_stack([T,x[20:]])@np.linalg.lstsq(np.column_stack([Z,x[:20]]),y[:20],rcond=None)[0]
 assert np.isclose(y@A@y,np.sum((y[20:]-p2)**2)-np.sum((y[20:]-p4)**2))
