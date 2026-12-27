#!/usr/bin/env python3
"""Primary-only site CV design validation; no cognition coefficient fitting."""
import argparse,json,time,hashlib
import numpy as np
import pandas as pd
from analysis_common import *

def site_design(sub,fold,ratio,volume):
    numeric=sub[['Age','Education','eTIV_mm3',ratio,volume]].to_numpy(float)
    summaries=[]
    for k in range(5):
        tr=fold!=k;te=~tr
        assert not set(sub.index[tr])&set(sub.index[te])
        for col in ['site','model','Sex']:
            assert set(sub.loc[te,col]).issubset(set(sub.loc[tr,col]))
        mu=numeric[tr].mean(axis=0);sd=numeric[tr].std(axis=0);assert np.all(sd>0)
        cols=[np.ones((tr.sum(),1)),(numeric[tr]-mu)/sd]
        for col in ['Sex','site']:
            levels=np.unique(sub.loc[tr,col])
            cols.append(np.column_stack([(sub.loc[tr,col].to_numpy()==level).astype(float) for level in levels[1:]]))
        X=np.column_stack(cols);R=np.linalg.qr(X,mode='reduced')[1]
        singular=np.linalg.svd(R,compute_uv=False);rank=int(np.sum(singular>singular[0]*max(X.shape)*np.finfo(float).eps))
        assert rank==X.shape[1]
        summaries.append({'fold':k,'train_N':int(tr.sum()),'test_N':int(te.sum()),'rank':rank,'columns':X.shape[1],'condition_number':float(singular[0]/singular[-1])})
    return summaries

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    start=time.time();d,m=load_data();rows=[];diag=[];folds_out={};composition=[];cache={}
    for o in OUTCOMES[:1] if args.smoke else OUTCOMES:
      for a in m.iloc[:1].itertuples() if args.smoke else m.itertuples():
        mask=eligibility(d,a.ratio_variable,a.structural_variable,o,prediction=True,adjustment='site');sub=d.loc[mask]
        assert sub.site.value_counts().min()>=2
        key=(o,tuple(sub.index));new=key not in cache
        if new:cache[key]=[constrained_folds(sub[o],sub.site,17000+r) for r in range(2 if args.smoke else 20)]
        folds=cache[key]
        for rep,fold in enumerate(folds):
          for item in site_design(sub,fold,a.ratio_variable,a.structural_variable):diag.append(dict(outcome=o,roi=a.roi_name,repetition=rep,**item))
          # Scanner and site counts by fold; no participant identifiers.
          for col in ['site','model']:
            levels=np.unique(sub[col]);cat=sub[col].to_numpy()
            for k in range(5):
              for level in levels:
                composition.append(dict(outcome=o,roi=a.roi_name,repetition=rep,fold=k,dimension=col,level=level,train_n=int(np.sum((fold!=k)&(cat==level))),test_n=int(np.sum((fold==k)&(cat==level)))))
        before=eligibility(d,a.ratio_variable,a.structural_variable,o,prediction=True)
        rows.append(dict(outcome=o,tier='primary',adjustment='site',roi=a.roi_name,N=int(mask.sum()),scanner_primary_N=int(before.sum()),fixed_site_exclusions=int(before.sum()-mask.sum())))
        task=f'{o}__{a.roi_index}';folds_out[task]=np.array(folds);folds_out[task+'__row_index']=sub.index.to_numpy()
    report=dict(specification_version=4,primary_site_tasks=len(rows),training_designs=len(diag),all_training_designs_full_rank=True,unseen_site_failures=0,unseen_scanner_failures=0,identity_overlap_failures=0,crossed_temporal_site_tasks_in_scope=0,crossed_audit_is_gate=False,runtime_seconds=time.time()-start,smoke=args.smoke)
    if not args.smoke:
      write_tsv(pd.DataFrame(rows),ROOT/'results/validation/primary_site_prediction_N.tsv')
      write_tsv(pd.DataFrame(rows).groupby('outcome').agg(N_min=('N','min'),N_max=('N','max'),ROIs=('N','size')).reset_index(),ROOT/'results/validation/primary_site_prediction_N_summary.tsv')
      write_tsv(pd.DataFrame(diag),ROOT/'results/validation/primary_site_training_designs.tsv')
      write_tsv(pd.DataFrame(composition),ROOT/'results/validation/primary_site_fold_composition.tsv')
      with (ROOT/'derivatives/primary_site_prediction_folds.npz').open('xb') as f:np.savez_compressed(f,**folds_out)
      # This gate also verifies prior model-B and primary scanner design checks.
      report['model_B_gate_passed']=json.loads((ROOT/'results/validation/global_validation.json').read_text())['gate_passed']
      report['primary_scanner_training_designs_verified']=json.loads((ROOT/'results/validation/prediction_training_validation.json').read_text())['full_rank_M4_training_designs']==110500
      report['stage3_allowed']=report['model_B_gate_passed'] and report['primary_scanner_training_designs_verified'] and len(rows)==425 and len(diag)==42500
      with (ROOT/'results/validation/primary_site_stage2_gate.json').open('x') as f:json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))
