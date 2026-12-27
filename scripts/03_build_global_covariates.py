#!/usr/bin/env python3
"""Freeze centering and derive globals without fitting any outcome model."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parents[1];S=R.parent

def complete_global(values, excluded):
    required=np.delete(values,excluded,axis=1)
    count=np.isfinite(required).sum(axis=1)
    result=np.full(len(values),np.nan)
    good=count==required.shape[1]
    result[good]=required[good].mean(axis=1)
    return result,count

if __name__=='__main__':
    m=pd.read_csv(R/'config/roi85_manifest.tsv',sep='\t');rois=m.ratio_variable.tolist()
    ratio=pd.read_csv(S/'inputs/regional/ratios.tsv',sep='\t')
    vol=pd.read_csv(S/'inputs/regional/volumes.tsv',sep='\t')
    cog=pd.read_csv(S/'inputs/cognition.tsv',sep='\t')
    base=pd.read_csv(S/'inputs/cohort.csv').set_index('PTID').loc[ratio.PTID]
    assert np.array_equal(cog.PTID,ratio.PTID)
    def save(d,path):
        with (R/path).open('x') as f:d.to_csv(f,sep='\t',index=False)
    constants=[]
    for frame,cols in [(ratio,rois),(vol,m.structural_variable.tolist()+['eTIV_mm3']),(cog,['Age','Education'])]:
        for col in cols:constants.append(dict(variable=col,mean=frame[col].mean(),sd=frame[col].std(ddof=1),n=frame[col].notna().sum(),tier='primary_unrestricted_644'))
    save(pd.DataFrame(constants),'config/centering_constants.tsv')
    values=ratio[rois].to_numpy(); centered=values-np.nanmean(values,axis=0)
    pairs=pd.read_csv(R/'config/bilateral_roi_pairs.tsv',sep='\t');partner={}
    for a,b in pairs.itertuples(index=False,name=None):partner[a]=b;partner[b]=a
    primary=[];paired=[];counts=[];paircounts=[];rows=[]
    complete=cog[['Age','Sex','Education','model']].notna().all(axis=1)&vol.eTIV_mm3.notna()
    outcomes={'MMSE':base.MMSE.to_numpy(),**{o:cog[o].to_numpy() for o in ['PHC_MEM','PHC_LAN','PHC_EXF','PHC_VSP']}}
    for j,r in enumerate(rois):
        g,n=complete_global(centered,[j]);excluded=[j]+([rois.index(partner[r])] if r in partner else [])
        h,k=complete_global(centered,excluded)
        assert np.all(n[np.isfinite(g)]==84)
        assert np.all(k[np.isfinite(h)]==85-len(excluded))
        primary.append(g);paired.append(h);counts.append(n);paircounts.append(k)
        for o,y in outcomes.items():
            a=complete & np.isfinite(y)&np.isfinite(values[:,j]); b=a&np.isfinite(g)
            rows.append(dict(roi=r,outcome=o,Model_A_N=int(a.sum()),Model_B_N=int(b.sum()),N_ratio=b.sum()/a.sum(),missing_contributors_n=int((a&~np.isfinite(g)).sum())))
    save(pd.DataFrame(rows),'results/validation/model_B_sample_size_gate.tsv')
    miss=np.isnan(values).sum(axis=1)
    save(pd.Series(miss).value_counts().sort_index().rename_axis('missing_ROIs_per_participant').reset_index(name='participants'),'results/validation/participant_missingness_distribution.tsv')
    d=R/'derivatives';d.mkdir(exist_ok=True)
    with (d/'global_covariates.npz').open('xb') as f:
        np.savez_compressed(f,ordinary=np.array(primary).T,pair=np.array(paired).T,n_contributing_observed=np.array(counts).T,pair_n_contributing_observed=np.array(paircounts).T)
    report={'participants_with_missing_ROI':int((miss>0).sum()),'minimum_Model_B_A_ratio':float(min(x['N_ratio'] for x in rows)),'comparisons':len(rows),'gate_passed':all(x['N_ratio']>=.95 for x in rows),'models_fitted':0}
    with (R/'results/validation/global_validation.json').open('x') as f:json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2));assert report['gate_passed']
