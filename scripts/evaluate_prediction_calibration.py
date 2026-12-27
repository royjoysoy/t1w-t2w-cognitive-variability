#!/usr/bin/env python3
"""Apply immutable calibration-v1 criteria; no threshold changes after simulation."""
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analysis_common import ROOT

def interval(k,n,tail):
 return [float(stats.beta.ppf(tail,k,n-k+1)) if k else 0.,float(stats.beta.ppf(1-tail,k+1,n-k)) if k<n else 1.]

def metrics(a,b):
 return np.array([a.var(ddof=1)/b.var(ddof=1),np.quantile(a,.95)-np.quantile(b,.95),np.quantile(a,.99)-np.quantile(b,.99),a.mean()-b.mean()])

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--output',required=True);args=p.parse_args()
 start=time.time();source=ROOT/args.input;out=ROOT/args.output;out.mkdir(parents=True,exist_ok=False)
 files=sorted(source.glob('task_*.npz'));assert len(files)==200
 reports=[];commits=set();task_rows=[]
 for scenario in range(2):
  block=[];reference=[];pv=[];observed=[]
  for task in range(scenario*100+1,(scenario+1)*100+1):
   z=np.load(source/f'task_{task:04d}.npz');meta=json.loads((source/f'task_{task:04d}.json').read_text());commits.add(meta['specification_commit'])
   assert meta['task']==task and meta['complete'] and not meta['smoke'] and meta['valid_permutations']==199 and meta['invalid_permutations']==0
   assert len(z['permutation_statistics'])==199 and len(z['monte_carlo_statistics'])==10
   assert str(z['specification_commit'])==meta['specification_commit']
   block.append(z['permutation_statistics']);reference.extend(z['monte_carlo_statistics']);pv.append(float(z['pvalue']));observed.append(float(z['observed']));task_rows.append(meta)
  block=np.array(block);ref=np.array(reference);pv=np.array(pv);flat=block.ravel();N=len(pv)
  assert np.isfinite(block).all() and np.isfinite(ref).all()
  rejection={}
  for alpha in [.05,.01]:
   count=int(np.sum(pv<=alpha));ci=interval(count,N,.025)
   rejection[str(alpha)]={'count':count,'N':N,'rate':count/N,'CI95':ci,'formal_anchor':alpha==.05,'CI_underpowered_for_moderate_inflation':alpha==.01}
  anchor=rejection['0.05']['CI95'][0]<=.05<=rejection['0.05']['CI95'][1]
  counts=np.bincount(np.clip(np.ceil(10*pv).astype(int)-1,0,9),minlength=10)
  histci=[interval(int(k),N,.01/(2*20)) for k in counts]
  histpass=all(lo<=.1<=hi for lo,hi in histci)
  point=metrics(flat,ref);rng=np.random.default_rng(490001+scenario);boot=np.empty((10000,4))
  for b in range(10000):
   groups=rng.integers(N,size=N);within=rng.integers(block.shape[1],size=block.shape)
   sample=block[groups[:,None],within].ravel();mc=ref[rng.integers(len(ref),size=len(ref))]
   boot[b]=metrics(sample,mc)
  tail=.01/(2*8);lo,hi=np.quantile(boot,[tail,1-tail],axis=0);targets=np.array([1.,0.,0.,0.]);passes=(lo<=targets)&(targets<=hi)
  names=['variance_ratio','upper_095_quantile_difference','upper_099_quantile_difference','mean_difference']
  shape={name:{'estimate':float(point[j]),'simultaneous_99pct_interval':[float(lo[j]),float(hi[j])],'compatibility_value':float(targets[j]),'pass':bool(passes[j])} for j,name in enumerate(names)}
  report={'scenario':scenario,'N_null_datasets':N,'permutations_per_dataset':199,'independent_MC_N':len(ref),'rejection':rejection,'alpha005_anchor_pass':bool(anchor),'p_histogram_counts':counts.tolist(),'p_histogram_simultaneous_intervals':histci,'p_histogram_pass':bool(histpass),'null_shape':shape,'pass':bool(anchor and histpass and passes.all())}
  reports.append(report)
  fig,ax=plt.subplots(1,3,figsize=(13,4));ax[0].hist(pv,bins=np.linspace(0,1,11),edgecolor='black');ax[0].axhline(N/10,color='gray',linestyle='--');ax[0].set(xlabel='Permutation p-value',ylabel='Independent null datasets')
  u=(np.arange(N)+.5)/N;ax[1].plot(u,np.sort(pv),'.');ax[1].plot([0,1],[0,1],'k--');ax[1].set(xlabel='Uniform quantile',ylabel='Observed p-value quantile')
  q=np.unique(np.r_[np.linspace(.001,.99,200),.95,.99]);a=np.quantile(ref,q);b=np.quantile(flat,q);ax[2].plot(a,b,'.');lim=[min(a.min(),b.min()),max(a.max(),b.max())];ax[2].plot(lim,lim,'k--');ax[2].set(xlabel='Independent Monte Carlo null ΔR²',ylabel='Permutation null ΔR²')
  fig.suptitle(['Homoskedastic actual-scanner design','Heteroskedastic actual-scanner design'][scenario]);fig.tight_layout();fig.savefig(out/f'calibration_scenario_{scenario}.png',dpi=180);plt.close(fig)
 assert len(commits)==1
 final={'specification_commit':next(iter(commits)),'phase':'development','scenarios':reports,'development_calibration_pass':all(z['pass'] for z in reports),'full_inference_gate_pass':False,'formal_SESOI_inference_available':False,'runtime_seconds':time.time()-start,'later_stages':'not reached until development passes; separate exact reproducibility/leakage checks also required'}
 with (out/'calibration_decision.json').open('x') as f:json.dump(final,f,indent=2)
 with (out/'REPORT.md').open('x') as f:
  f.write('# Development prediction calibration\n\nSpecification commit: '+next(iter(commits))+'\n\n')
  for r in reports:
   f.write(f"Scenario {r['scenario']}: alpha .05 anchor {'PASS' if r['alpha005_anchor_pass'] else 'FAIL'}, p-distribution {'PASS' if r['p_histogram_pass'] else 'FAIL'}.\n\n")
   for name,z in r['null_shape'].items():f.write(f"- {name}: {z['estimate']:.8g}; simultaneous interval {z['simultaneous_99pct_interval']}; {'PASS' if z['pass'] else 'FAIL'}.\n")
   f.write('\nAlpha .01 binomial intervals are descriptive and underpowered; they are not evidence of calibration.\n\n')
  f.write('Development calibration: '+('PASS' if final['development_calibration_pass'] else 'FAIL')+'. No real-data prediction p/q values are authorized by development alone.\n')
 print(json.dumps(final,indent=2))
