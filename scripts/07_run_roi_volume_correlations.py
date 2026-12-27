#!/usr/bin/env python3
"""Exploratory outcome-free raw and nuisance-rank-adjusted partial correlations."""
import hashlib,json
import numpy as np
import pandas as pd
from scipy import stats
from analysis_common import *

def inference(r,n,k=0):
    df=n-k-2;t=r*np.sqrt(df/(1-r*r))
    ci=np.tanh(np.arctanh(r)+np.array([-1,1])*stats.norm.ppf(.975)/np.sqrt(n-k-3))
    return float(2*stats.t.sf(abs(t),df)),ci,df

def bh(p):
    p=np.asarray(p);order=np.argsort(p);out=np.empty(len(p));out[order]=np.minimum(1,np.minimum.accumulate((p[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]);return out

def partial(x,y,Z):
    Q=np.linalg.qr(Z,mode='reduced')[0];ex=x-Q@(Q.T@x);ey=y-Q@(Q.T@y)
    return float(np.corrcoef(ex,ey)[0,1]),ex,ey,np.sum(Q*Q,axis=1)

if __name__=='__main__':
 d,m=load_data();rows=[];diagnostics={}
 for a in m.itertuples():
    cols=['Age','Sex','model','eTIV_mm3',a.ratio_variable,a.structural_variable]
    sub=d.dropna(subset=cols);x=sub[a.ratio_variable].to_numpy();y=sub[a.structural_variable].to_numpy()
    numeric=sub[['Age','eTIV_mm3']];numeric=(numeric-numeric.mean())/numeric.std(ddof=0)
    Z=np.column_stack([np.ones(len(sub)),numeric,pd.get_dummies(sub[['Sex','model']],drop_first=True,dtype=float)])
    rank=np.linalg.matrix_rank(Z);assert rank==Z.shape[1];k=rank-1
    raw=float(stats.pearsonr(x,y).statistic);pr,ci,df=inference(raw,len(x));r,ex,ey,h=partial(x,y,Z);p,pci,pdf=inference(r,len(x),k)
    # Independent precision-matrix identity on scaled variables.
    W=np.column_stack([x,y,Z[:,1:]]);P=np.linalg.inv(np.cov(W,rowvar=False));reference=-P[0,1]/np.sqrt(P[0,0]*P[1,1]);assert np.isclose(r,reference,atol=1e-9)
    rows.append(dict(roi=a.roi_name,N=len(x),raw_r=raw,raw_ci_low=ci[0],raw_ci_high=ci[1],raw_p=pr,spearman_r=stats.spearmanr(x,y).statistic,partial_r=r,partial_ci_low=pci[0],partial_ci_high=pci[1],partial_p=p,nuisance_rank=rank,k=k,partial_df=pdf,unit_leverage_n=int(np.sum(h>=1-1e-10))))
    for name,e in [('ratio',ex),('volume',ey)]:
     mse=e@e/(len(e)-rank);cook=np.full(len(e),np.nan);valid=h<1-1e-10;cook[valid]=e[valid]**2/(rank*mse)*h[valid]/(1-h[valid])**2
     diagnostics[f'{a.roi_index}_{name}_cook']=cook
    diagnostics[f'{a.roi_index}_leverage']=h;diagnostics[f'{a.roi_index}_row_index']=sub.index.to_numpy()
 result=pd.DataFrame(rows);result['raw_q']=bh(result.raw_p);result['partial_q']=bh(result.partial_p)
 path=ROOT/'results/correlations/roi85_raw_partial_correlations.tsv';write_tsv(result,path)
 with (ROOT/'derivatives/correlation_influence.npz').open('xb') as f:np.savez_compressed(f,**diagnostics)
 with (ROOT/'config/frozen_partial_correlations.sha256').open('x') as f:f.write(hashlib.sha256(path.read_bytes()).hexdigest()+'  results/correlations/'+path.name+'\n')
 print('85 ROIs; Verio retained; inverse-covariance reference agrees; nuisance rank accounted for.')
