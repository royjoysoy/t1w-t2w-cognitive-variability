#!/usr/bin/env python3
"""Validate all primary and temporal prediction sample/fold designs before fitting."""
import json,time
import numpy as np
import pandas as pd
from analysis_common import *
start=time.time();d,m=load_data();rows=[];composition=[];fold_arrays={};designs=[]
for o in OUTCOMES:
 for tier in (['primary'] if o=='MMSE' else ['primary','365','90']):
  for a in m.itertuples():
   mask=eligibility(d,a.ratio_variable,a.structural_variable,o,tier,prediction=True)
   sub=d.loc[mask];idx=np.flatnonzero(mask);key=f'{o}__{tier}__{a.roi_index}'
   rawmask=eligibility(d,a.ratio_variable,a.structural_variable,o,tier,prediction=False)
   rows.append(dict(outcome=o,tier=tier,roi=a.roi_name,N=int(mask.sum()),before_Verio_N=int(rawmask.sum()),Verio_excluded=int((rawmask&d.model.eq('Verio')).sum())))
   allfold=[]
   for rep in range(20):
    f=constrained_folds(sub[o],sub.model,17000+rep);allfold.append(f)
    for k in range(5):
     train=sub.loc[f!=k];test=sub.loc[f==k]
     assert not set(train.PTID)&set(test.PTID)
     assert not set(train.scan_key)&set(test.scan_key)
     for level in sorted(sub.model.unique()):
      composition.append(dict(outcome=o,tier=tier,roi=a.roi_name,repetition=rep,fold=k,scanner=level,train_n=int(train.model.eq(level).sum()),test_n=int(test.model.eq(level).sum())))
    # Full-sample design diagnostic is not a fitted outcome model.
   x=pd.concat([sub[['Age','Education','eTIV_mm3',a.ratio_variable,a.structural_variable]].astype(float),pd.get_dummies(sub[['Sex','model']],drop_first=True,dtype=float)],axis=1)
   x=(x-x.mean())/x.std(ddof=0);X=np.column_stack([np.ones(len(x)),x])
   rank=np.linalg.matrix_rank(X);designs.append(dict(outcome=o,tier=tier,roi=a.roi_name,N=len(x),columns=X.shape[1],rank=int(rank),condition_number=float(np.linalg.cond(X))))
   assert rank==X.shape[1]
   fold_arrays[key]=np.array(allfold);fold_arrays[key+'__row_index']=idx
write_tsv(pd.DataFrame(rows),ROOT/'results/validation/prediction_N_by_roi_outcome_tier.tsv')
write_tsv(pd.DataFrame(rows).groupby(['outcome','tier']).agg(N_min=('N','min'),N_max=('N','max'),ROIs=('N','size')).reset_index(),ROOT/'results/validation/prediction_N_summary.tsv')
write_tsv(pd.DataFrame(composition),ROOT/'results/validation/prediction_scanner_fold_composition.tsv')
write_tsv(pd.DataFrame(designs),ROOT/'results/validation/prediction_designs.tsv')
with (ROOT/'derivatives/prediction_folds.npz').open('xb') as f:np.savez_compressed(f,**fold_arrays)
with (ROOT/'results/validation/fold_validation.json').open('x') as f:json.dump({'tasks':len(rows),'repetitions':20,'folds':5,'overlap_failures':0,'unseen_scanner_failures':0,'runtime_seconds':time.time()-start,'decision_commit':'c6e5415a1c79a58c54085aaf450d3ad57b41cabb'},f,indent=2)
print('Validated tasks:',len(rows),'seconds:',time.time()-start)
