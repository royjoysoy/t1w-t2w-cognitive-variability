import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
import pandas as pd
from permutation_candidate import operators,statistic,matrix

def example():
 t=np.arange(50.)
 d=pd.DataFrame({'Age':t,'Education':np.sin(t),'eTIV_mm3':np.cos(t*.7),'volume':np.sin(t*.37),'ratio':np.cos(t*.29),'Sex':['F','M']*25,'model':['a']*40+['b']*10})
 y=1+.1*t+np.sin(t*.23)
 return d,y

def test_operator_matches_direct_training_refits():
 d,y=example();plans=operators(d,y);direct=[]
 for rep in plans:
  delta=0.;den=0.
  for tr,te,pinv,T,u,a in rep:
   X,T0=matrix(d,tr,te);xt=d.ratio.to_numpy()
   p2=T0@np.linalg.lstsq(X,y[tr],rcond=None)[0]
   p4=np.column_stack([T0,xt[te]])@np.linalg.lstsq(np.column_stack([X,xt[tr]]),y[tr],rcond=None)[0]
   delta+=np.sum((y[te]-p2)**2)-np.sum((y[te]-p4)**2)
   den+=np.sum((y[te]-y[tr].mean())**2)
  direct.append(delta/den)
 assert np.isclose(statistic(plans,y)[0],np.mean(direct),atol=1e-10,rtol=1e-10)

def test_heldout_outcome_cannot_change_training_coefficients():
 d,y=example();tr,te,pinv,T,u,a=operators(d,y)[0][0]
 changed=y.copy();changed[te]+=10000
 assert np.array_equal(pinv@y[tr],pinv@changed[tr])
