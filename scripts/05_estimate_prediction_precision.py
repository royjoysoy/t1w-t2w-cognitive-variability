#!/usr/bin/env python3
"""M2-only precision planning; analytical optimistic benchmark, no margin inference.

The efficient one-added-predictor Gaussian approximation is a lower-bound
planning reference, not a validated variance estimator for repeated CV.
No synthetic datasets or simulation outputs are generated here.
"""
import json
import numpy as np
import pandas as pd
from scipy import stats,optimize
from analysis_common import *
from prediction_core import cv_m2

def planning(n,residual_fraction,delta):
    return np.sqrt(4*delta*residual_fraction/n+2*residual_fraction**2/n**2)

if __name__=='__main__':
 d,m=load_data();records=[]
 # Representative anatomical subset fixed without consulting cognition coefficients.
 selected=['Left-Hippocampus','ctx-lh-precentral','ctx-lh-parahippocampal','Brain-Stem']
 for o in OUTCOMES:
  for roi in selected:
   a=m.loc[m.roi_name==roi].iloc[0];sub=d.loc[eligibility(d,roi,a.structural_variable,o,prediction=True)]
   folds=np.array([constrained_folds(sub[o],sub.model,17000+r) for r in range(20)])
   r2,mse=cv_m2(sub,o,a.structural_variable,folds)
   fraction=float(np.mean(mse)/np.var(sub[o],ddof=0));n=len(sub)
   # Conventional one-sided 5%, 80% power planning equation, optimistic for CV.
   z=stats.norm.ppf(.95)+stats.norm.ppf(.8)
   minimum=optimize.brentq(lambda delta:delta-z*planning(n,fraction,delta),1e-10,1)
   records.append(dict(outcome=o,roi=roi,N=n,M2_R2_CV=r2.mean(),heldout_residual_MSE=mse.mean(),residual_fraction=fraction,optimistic_SD_at_null=planning(n,fraction,0),optimistic_SD_at_SESOI_001=planning(n,fraction,.01),optimistic_detectable_delta_80pct=minimum,optimistic_null_one_sided_upper_bound=stats.norm.ppf(.95)*planning(n,fraction,0),actual_CV_bound_available=False))
 table=pd.DataFrame(records);write_tsv(table,ROOT/'results/validation/prediction_precision_planning.tsv')
 result={'decision_commit':'c6e5415a1c79a58c54085aaf450d3ad57b41cabb','representative_fits':len(records),'simulation_used':False,'optimistic_detectable_delta_min':table.optimistic_detectable_delta_80pct.min(),'optimistic_detectable_delta_max':table.optimistic_detectable_delta_80pct.max(),'valid_CV_uncertainty_estimate':False,'SESOI_inference':'unavailable; descriptive branch','limitation':'Analytical efficient-estimator benchmark is optimistic; actual repeated-CV precision remains unvalidated. This cannot establish reachability or impossibility of the SESOI for CV.'}
 with (ROOT/'results/validation/prediction_precision_planning.json').open('x') as f:json.dump(result,f,indent=2)
 print(json.dumps(result,indent=2))
