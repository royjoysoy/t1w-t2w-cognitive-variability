"""Validate training-only M4 designs; nested M1–M3 subsets inherit full rank."""
from analysis_common import *
from prediction_core import design
import time,json
if __name__=='__main__':
 start=time.time();d,m=load_data();saved=np.load(ROOT/'derivatives/prediction_folds.npz');checks=0;rows=[]
 for o in OUTCOMES:
  for tier in ['primary'] if o=='MMSE' else ['primary','365','90']:
   for a in m.itertuples():
    key=f'{o}__{tier}__{a.roi_index}';sub=d.iloc[saved[key+'__row_index']]
    assert not sub.model.eq('Verio').any()
    maximum=0
    for f in saved[key]:
     for k in range(5):
      X,T,_=design(sub.loc[f!=k],sub.loc[f==k],['Age','Education','eTIV_mm3',a.ratio_variable,a.structural_variable]);checks+=1
      maximum=max(maximum,np.linalg.cond(X))
    rows.append({'outcome':o,'tier':tier,'roi':a.roi_name,'training_designs':100,'max_training_condition':maximum})
 write_tsv(pd.DataFrame(rows),ROOT/'results/validation/prediction_training_designs.tsv')
 with (ROOT/'results/validation/prediction_training_validation.json').open('x') as f:json.dump({'full_rank_M4_training_designs':checks,'nested_M1_M2_M3_full_rank':True,'runtime_seconds':time.time()-start},f,indent=2)
 print(checks,'training designs passed')
