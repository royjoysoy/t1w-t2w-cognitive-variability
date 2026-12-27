"""Summarize realized held-out size/outcome-quantile balance for frozen folds."""
from analysis_common import *
if __name__=='__main__':
 d,m=load_data();saved=np.load(ROOT/'derivatives/prediction_folds.npz');rows=[]
 for key in saved.files:
  if key.endswith('__row_index'):continue
  o,t,r=key.split('__');sub=d.iloc[saved[key+'__row_index']];q=np.minimum(4,pd.Series(sub[o].to_numpy()).rank(method='first').to_numpy().astype(int)*5//(len(sub)+1))
  for rep,f in enumerate(saved[key]):
   size=np.bincount(f,minlength=5)
   counts=np.array([np.bincount(f[q==j],minlength=5) for j in range(5)])
   rows.append(dict(outcome=o,tier=t,roi_index=int(r),repetition=rep,min_test_N=int(size.min()),max_test_N=int(size.max()),max_outcome_quantile_fold_count_spread=int(np.ptp(counts,axis=1).max())))
 write_tsv(pd.DataFrame(rows),ROOT/'results/validation/fold_balance.tsv')
 print(pd.DataFrame(rows)[['min_test_N','max_test_N','max_outcome_quantile_fold_count_spread']].agg(['min','max']).to_string())
