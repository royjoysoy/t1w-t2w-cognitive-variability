"""Shared eligibility and deterministic prediction design; no model execution on import."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
OUTCOMES=['MMSE','PHC_MEM','PHC_LAN','PHC_EXF','PHC_VSP']

def load_data():
    for line in (ROOT/'config/input_hashes.sha256').read_text().splitlines():
        h,name=line.split('  ',1)
        assert hashlib.sha256((ROOT.parent/name).read_bytes()).hexdigest()==h,'Input hash drift'
    p=ROOT.parent/'inputs/regional'
    ratio=pd.read_csv(p/'ratios.tsv',sep='\t')
    vol=pd.read_csv(p/'volumes.tsv',sep='\t')
    cog=pd.read_csv(ROOT.parent/'inputs/cognition.tsv',sep='\t')
    base=pd.read_csv(ROOT.parent/'inputs/cohort.csv').set_index('PTID').loc[ratio.PTID]
    assert ratio.PTID.equals(vol.PTID) and ratio.PTID.equals(cog.PTID)
    d=cog.copy();d['MMSE']=base.MMSE.to_numpy()
    for col in ratio.columns[4:]:d[col]=ratio[col]
    d=pd.concat([d,vol.drop(columns=['locked_order','pair_row_id','PTID','scan_key'])],axis=1)
    return d,pd.read_csv(ROOT/'config/roi85_manifest.tsv',sep='\t')

def eligibility(d,roi,volume,outcome,tier='primary',prediction=False,*,adjustment='scanner'):
    cols=['Age','Sex','Education','model','eTIV_mm3',roi,volume,outcome]
    mask=d[cols].notna().all(axis=1)
    if tier!='primary':
        if outcome=='MMSE':raise ValueError('MMSE has no temporal sensitivity')
        mask &= d.gap_days.abs()<=int(tier)
    if prediction:
        mask &= d.model.ne('Verio')
        if adjustment=='site':
            if tier!='primary':raise ValueError('Site-adjusted temporal prediction is out of scope')
            mask &= d.site.notna()
            import yaml
            spec=yaml.safe_load((ROOT/'config/analysis_spec.yaml').read_text())['site_prediction_sensitivity']
            path=ROOT/spec['fixed_roster_private_path']
            assert hashlib.sha256(path.read_bytes()).hexdigest()==spec['fixed_roster_sha256'],'Fixed site roster drift'
            roster=pd.read_csv(path,sep='\t')
            assert len(roster)==roster.PTID.nunique()==spec['fixed_roster_n']==5
            mask &= ~d.PTID.isin(roster.PTID)
        elif adjustment!='scanner':raise ValueError('Unknown prediction adjustment')
    return mask

def constrained_folds(y,scanner,seed,nfold=5):
    """Outcome-rank blocks within scanner; greedy global quantile and size balance.

    First two members of every scanner are forced into distinct test folds.
    Thus no scanner can disappear from any training set, including size-two levels.
    """
    y=np.asarray(y);scanner=np.asarray(scanner);rng=np.random.default_rng(seed)
    levels,counts=np.unique(scanner,return_counts=True)
    if counts.min()<2:raise ValueError('Singleton scanner requires eligibility resolution')
    quantiles=np.minimum(4,pd.Series(y).rank(method='first').to_numpy().astype(int)*5//(len(y)+1))
    sizes=np.zeros(nfold,int);qcounts=np.zeros((nfold,5),int);fold=np.full(len(y),-1,int)
    for level in levels[np.argsort(counts,kind='stable')]:
        ids=np.flatnonzero(scanner==level)
        ids=ids[np.lexsort((rng.random(len(ids)),y[ids]))]
        scount=np.zeros(nfold,int)
        for start in range(0,len(ids),nfold):
            block=ids[start:start+nfold].copy();rng.shuffle(block);used=set()
            for i in block:
                choices=[f for f in range(nfold) if f not in used]
                costs=[(scount[f],qcounts[f,quantiles[i]],sizes[f],rng.random()) for f in choices]
                f=choices[min(range(len(choices)),key=lambda k:costs[k])]
                fold[i]=f;scount[f]+=1;sizes[f]+=1;qcounts[f,quantiles[i]]+=1;used.add(f)
    assert np.all(fold>=0)
    for f in range(nfold):
        assert set(scanner[fold!=f])==set(levels)
        assert not set(np.flatnonzero(fold==f))&set(np.flatnonzero(fold!=f))
    return fold

def write_tsv(df,path):
    with Path(path).open('x') as f:df.to_csv(f,sep='\t',index=False)
