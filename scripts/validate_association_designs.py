"""Outcome-model design diagnostics without cognitive coefficients or fits."""
from analysis_common import *
import numpy as np
import pandas as pd
if __name__=='__main__':
 d,m=load_data();g=np.load(ROOT/'derivatives/global_covariates.npz');c=pd.read_csv(ROOT/'config/centering_constants.tsv',sep='\t').set_index('variable')['mean'];rows=[]
 for o in OUTCOMES:
  for tier in (['primary'] if o=='MMSE' else ['primary','365','90']):
   for j,a in enumerate(m.itertuples()):
    base=pd.DataFrame({'ratio':d[a.ratio_variable]-c[a.ratio_variable],'Age':d.Age-c.Age,'Education':d.Education-c.Education,'eTIV':d.eTIV_mm3-c.eTIV_mm3,'volume':d[a.structural_variable]-c[a.structural_variable],'global':g['ordinary'][:,j]})
    base['interaction']=base.ratio*base.volume
    eligible=d[o].notna()
    if tier!='primary':eligible &= d.gap_days.abs()<=int(tier)
    for name,terms in [('A',['ratio']),('B',['ratio','global']),('C',['ratio','volume']),('interaction',['ratio','volume','interaction'])]:
     numeric=terms+['Age','Education','eTIV'];mask=eligible&base[numeric].notna().all(axis=1)
     z=pd.concat([base.loc[mask,numeric],pd.get_dummies(d.loc[mask,['Sex','model']],drop_first=True,dtype=float)],axis=1)
     Z=(z-z.mean())/z.std(ddof=0);X=np.column_stack([np.ones(len(z)),Z]);rank=np.linalg.matrix_rank(X)
     assert rank==X.shape[1]
     inv=np.linalg.inv(X.T@X);vif=float(inv[1,1]*len(z))
     rows.append(dict(outcome=o,tier=tier,roi=a.roi_name,model=name,N=int(mask.sum()),columns=X.shape[1],rank=int(rank),condition_number_standardized=float(np.linalg.cond(X)),ratio_VIF=vif,Verio_retained_n=int((mask&d.model.eq('Verio')).sum())))
 write_tsv(pd.DataFrame(rows),ROOT/'results/validation/association_interaction_designs.tsv')
 print('Validated',len(rows),'designs; no cognitive coefficients fitted.')
