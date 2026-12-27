#!/usr/bin/env python3
"""Descriptive repeated-CV M1–M4 with one-factor sensitivity grids."""
import argparse,json,hashlib,time,subprocess
import numpy as np
import pandas as pd
from analysis_common import ROOT,OUTCOMES,load_data,eligibility,constrained_folds,write_tsv
from prediction_core import design

def task_grid(mapping):
 rows=[]
 for outcome in OUTCOMES:
  for tier in ['primary'] if outcome=='MMSE' else ['primary','365','90']:
   for a in mapping.itertuples():rows.append((outcome,tier,'scanner',a))
 for sensitivity in ['site','exclude_NKI_TrioTim']:
  for outcome in OUTCOMES:
   for a in mapping.itertuples():rows.append((outcome,'primary',sensitivity,a))
 return rows

def performance(d,outcome,ratio,volume,folds,adjustment):
 y=d[outcome].to_numpy(float);results=[]
 for rep,f in enumerate(folds):
  predictions=np.full((len(d),4),np.nan);null=np.full(len(d),np.nan)
  for k in range(5):
   tr=f!=k;te=~tr
   assert not set(d.index[tr])&set(d.index[te])
   X,T,_=design(d.loc[tr],d.loc[te],['Age','Education','eTIV_mm3',volume,ratio],categorical=('Sex','site' if adjustment=='site' else 'model'))
   cols=np.arange(X.shape[1]);sets=[cols[~np.isin(cols,[4,5])],cols[cols!=5],cols[cols!=4],cols]
   for j,c in enumerate(sets):
    beta,_,rank,_=np.linalg.lstsq(X[:,c],y[tr],rcond=None);assert rank==len(c)
    predictions[te,j]=T[:,c]@beta
   null[te]=y[tr].mean()
  den=float(np.sum((y-null)**2));assert den>0
  for j in range(4):
   sse=float(np.sum((y-predictions[:,j])**2));r2=1-sse/den;assert np.isfinite(r2)
   results.append(dict(repetition=rep,model='M'+str(j+1),R2_CV=r2,pooled_test_SSE=sse,pooled_null_SSE=den))
 return pd.DataFrame(results)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--chunk-id',type=int,default=1);p.add_argument('--chunk-size',type=int,default=25);p.add_argument('--out',required=True);p.add_argument('--smoke',action='store_true');args=p.parse_args()
 d,m=load_data();grid=task_grid(m);out=ROOT/args.out;out.mkdir(parents=True,exist_ok=True)
 old=np.load(ROOT/'derivatives/prediction_folds.npz');site=np.load(ROOT/'derivatives/primary_site_prediction_folds.npz');start=(args.chunk_id-1)*args.chunk_size;end=min(start+(1 if args.smoke else args.chunk_size),len(grid));assert start<end
 timer=time.time();taskmeta=[]
 provenance={'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'input_manifest_sha256':hashlib.sha256((ROOT/'config/input_hashes.sha256').read_bytes()).hexdigest(),'centering_sha256':hashlib.sha256((ROOT/'config/centering_constants.tsv').read_bytes()).hexdigest()}
 for task in range(start,end):
  outcome,tier,sensitivity,a=grid[task];mask=eligibility(d,a.ratio_variable,a.structural_variable,outcome,tier,True,adjustment='site' if sensitivity=='site' else 'scanner')
  if sensitivity=='exclude_NKI_TrioTim':mask &= ~((d.model=='TrioTim')&d.site.eq('Nathan Kline Institute for Psychiatric Research'))
  sub=d.loc[mask];indices=np.flatnonzero(mask)
  if sensitivity=='scanner':key=f'{outcome}__{tier}__{a.roi_index}';assert np.array_equal(indices,old[key+'__row_index']);folds=old[key]
  elif sensitivity=='site':key=f'{outcome}__{a.roi_index}';assert np.array_equal(indices,site[key+'__row_index']);folds=site[key]
  else:folds=np.array([constrained_folds(sub[outcome],sub.model,17000+r) for r in range(20)])
  composition=[]
  for rep,f in enumerate(folds):
   for k in range(5):
    for level in sorted(sub['site' if sensitivity=='site' else 'model'].unique()):
     cat=sub['site' if sensitivity=='site' else 'model'].to_numpy()==level
     composition.append(dict(repetition=rep,fold=k,level=level,training_N=int((cat&(f!=k)).sum()),test_N=int((cat&(f==k)).sum())))
  assert all(z['training_N']>0 for z in composition)
  result=performance(sub,outcome,a.ratio_variable,a.structural_variable,folds,sensitivity)
  means=result.groupby('model').R2_CV.mean();pivot=result.pivot(index='repetition',columns='model',values='R2_CV');contrasts={}
  for name,full,reduced in [('M4-M2','M4','M2'),('M4-M3','M4','M3'),('M2-M1','M2','M1'),('M3-M1','M3','M1')]:
   v=pivot[full]-pivot[reduced];contrasts[name]={'delta_R2':float(v.mean()),'repetition_min':float(v.min()),'repetition_max':float(v.max()),'repetition_SD_stability_only':float(v.std(ddof=1)),'positive_repetitions_stability_only':int(v.gt(0).sum()),'below_001_point_estimate':bool(v.mean()<.01),'below_0005_point_estimate':bool(v.mean()<.005)}
  meta={**provenance,'fold_sha256':hashlib.sha256(folds.tobytes()).hexdigest(),'task':task+1,'outcome':outcome,'tier':tier,'sensitivity':sensitivity,'roi':a.roi_name,'N':len(sub),'models':means.to_dict(),'contrasts':contrasts,'repetitions':20,'folds':5,'inference':'descriptive_only','SESOI_comparison':'point_estimates_only_not_negligibility_inference','complete':True}
  stem=f'task_{task+1:04d}';write_tsv(pd.DataFrame(composition),out/(stem+'_fold_composition.tsv'));write_tsv(result,out/(stem+'_repetitions.tsv'))
  with (out/(stem+'.json')).open('x') as f:json.dump(meta,f,indent=2)
  taskmeta.append(task+1)
 with (out/f'chunk_{args.chunk_id:03d}.json').open('x') as f:json.dump({'chunk':args.chunk_id,'tasks':taskmeta,'complete':True,'runtime_seconds':time.time()-timer,'smoke':args.smoke},f,indent=2)
 print('Completed prediction tasks',taskmeta,'seconds',time.time()-timer)
