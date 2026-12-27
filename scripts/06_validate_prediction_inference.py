#!/usr/bin/env python3
"""Staged candidate validation. Requires a committed numerical specification."""
import argparse,hashlib,json,os,subprocess,time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from analysis_common import ROOT,load_data,eligibility
from permutation_candidate import operators,statistic,candidate,matrix

SOURCE_FILES=['scripts/06_validate_prediction_inference.py','scripts/permutation_candidate.py','scripts/evaluate_prediction_calibration.py','docs/PREDICTION_INFERENCE.md','config/prediction_calibration_spec_v1.yaml']

def check_spec(commit):
    for file in SOURCE_FILES:
        frozen=subprocess.check_output(['git','show',f'{commit}:{file}'],cwd=ROOT)
        assert frozen==(ROOT/file).read_bytes(),f'Spec/source drift: {file}'
    import yaml
    spec=yaml.safe_load((ROOT/'config/prediction_calibration_spec_v1.yaml').read_text())
    gate=json.loads((ROOT/'results/validation/primary_site_stage2_gate.json').read_text())
    assert gate['stage3_allowed']
    return spec

def scaffold():
    d,m=load_data();corr=ROOT/'results/correlations/roi85_raw_partial_correlations.tsv'
    h,name=(ROOT/'config/frozen_partial_correlations.sha256').read_text().strip().split('  ',1)
    assert hashlib.sha256(corr.read_bytes()).hexdigest()==h
    table=pd.read_csv(corr,sep='\t');a=table.loc[table.partial_r.abs().idxmax()];volume=m.set_index('roi_name').loc[a.roi,'structural_variable']
    # Simulation scaffold follows primary scanner prediction, never the five-site list.
    d=d.loc[eligibility(d,a.roi,volume,'PHC_MEM',prediction=True)].copy().reset_index(drop=True)
    d['volume']=d[volume];n=len(d);rho=float(a.partial_r)
    znum=d[['Age','eTIV_mm3']].to_numpy();znum=(znum-znum.mean(0))/znum.std(0)
    Z=np.column_stack([np.ones(n),znum,pd.get_dummies(d[['Sex','model']],drop_first=True,dtype=float)])
    Q=np.linalg.qr(Z,mode='reduced')[0];v=d.volume.to_numpy();v=v-Q@(Q.T@v);v/=np.linalg.norm(v)
    e=np.random.default_rng(881700).normal(size=n);e=e-Q@(Q.T@e);e-=v*(v@e);e/=np.linalg.norm(e)
    d['ratio']=(rho*v+np.sqrt(1-rho*rho)*e)*np.sqrt(n)
    check=np.corrcoef(d.ratio-Q@(Q.T@d.ratio),v)[0,1];assert np.isclose(check,rho,atol=1e-12)
    def z(c):x=d[c].to_numpy(float);return (x-x.mean())/x.std()
    labels=pd.Categorical(d.model).codes
    mu=.35*z('Age')+.3*z('Education')+.6*z('volume')+.15*z('eTIV_mm3')+.1*d.Sex.eq('F').to_numpy()+.04*labels
    ids=np.arange(n);X,_=matrix(d,ids,ids);qx=np.linalg.qr(X,mode='reduced')[0];r=d.ratio.to_numpy()-qx@(qx.T@d.ratio);r/=r.std()
    return d,mu,r,rho,str(a.roi)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--spec-commit',required=True);p.add_argument('--task',type=int,required=True);p.add_argument('--out',required=True);p.add_argument('--smoke',action='store_true');args=p.parse_args()
    spec=check_spec(args.spec_commit);start=time.time();task=args.task;assert 1<=task<=200
    scenario=(task-1)//100;replicate=(task-1)%100;d,mu,r,rho,roi=scaffold();n=len(d)
    sigma=np.ones(n) if scenario==0 else np.sqrt(.25+.75*r*r)
    sigma/=np.sqrt(np.mean(sigma*sigma));seed=770000+task*10000
    rng=np.random.default_rng(seed);y=mu+sigma*rng.normal(size=n)
    B=9 if args.smoke else 199;mc_n=1 if args.smoke else 10
    obs,perm,pvalue,maxh=candidate(d,y,seed+1,B)
    mc=[]
    for k in range(mc_n):
        yy=mu+sigma*np.random.default_rng(99000000+task*100+k).normal(size=n)
        mc.append(statistic(operators(d,yy),yy)[0])
    # Residual variance diagnostics assess exchangeability without claiming to fix it.
    ids=np.arange(n);X,_=matrix(d,ids,ids);res=y-X@np.linalg.lstsq(X,y,rcond=None)[0]
    bins=pd.qcut(r,4,labels=False);variances=[float(np.var(res[bins==k],ddof=1)) for k in range(4)]
    out=ROOT/args.out;out.mkdir(parents=True,exist_ok=True);stem=f'task_{task:04d}'
    with (out/(stem+'.npz')).open('xb') as f:np.savez_compressed(f,observed=obs,permutation_statistics=perm,pvalue=pvalue,monte_carlo_statistics=np.array(mc),specification_commit=np.array(args.spec_commit))
    metadata={'specification_commit':args.spec_commit,'task':task,'scenario':['homoskedastic_actual_scanners','heteroskedastic_actual_scanners'][scenario],'replicate':replicate,'N':n,'target_roi':roi,'frozen_partial_correlation_target':rho,'seed':seed,'permutations':B,'valid_permutations':B,'invalid_permutations':0,'independent_MC_draws':mc_n,'max_leverage':maxh,'residual_variance_by_predictor_quartile':variances,'runtime_seconds':time.time()-start,'numpy_version':np.__version__,'smoke':args.smoke,'complete':True}
    with (out/(stem+'.json')).open('x') as f:json.dump(metadata,f,indent=2)
    print(json.dumps(metadata,indent=2))
