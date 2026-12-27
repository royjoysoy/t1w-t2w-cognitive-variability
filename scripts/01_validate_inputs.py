#!/usr/bin/env python3
"""Read-only input audit. Outputs are exclusive-create and contain aggregates only."""
from pathlib import Path
import hashlib, json, time, os
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parent
OUT = ROOT / 'results/validation'

def save(df, name):
    with (OUT/name).open('x') as f:
        df.to_csv(f, sep='\t', index=False)

def read(name):
    p=SOURCE/name
    hashes.append((hashlib.sha256(p.read_bytes()).hexdigest(),name))
    return pd.read_csv(p,sep='\t' if p.suffix=='.tsv' else ',')

if __name__=='__main__':
    start=time.time(); hashes=[]; checks=[]
    def check(name, ok):
        checks.append({'check':name,'pass':bool(ok)})
    lock=read('inputs/manifest.tsv')
    prefix='inputs/regional/'
    ratio=read(prefix+'ratios.tsv')
    volume=read(prefix+'volumes.tsv')
    mapping=read(prefix+'mapping.tsv')
    added=read(prefix+'additional.tsv')
    cog=read('inputs/cognition.tsv')
    base=read('inputs/cohort.csv')
    phc=read('inputs/phc.csv')
    matched=read('inputs/matched.csv')
    check('frozen_manifest_hash',hashes[0][0]==os.environ['FROZEN_MANIFEST_SHA256'])
    check('corrected_ratio_hash',hashes[1][0]==os.environ['FROZEN_RATIO_SHA256'])
    for name,df in [('lock',lock),('ratio',ratio),('volume',volume),('added',added),('cognition',cog)]:
        check(name+'_644_rows',len(df)==644)
        for k in ['PTID','scan_key','pair_row_id']:
            check(name+'_'+k+'_unique',df[k].notna().all() and df[k].nunique()==644)
            check(name+'_'+k+'_order',df[k].equals(lock[k]))
    rois=mapping.ratio_variable.tolist(); vols=mapping.structural_variable.tolist()
    check('85_unique_mappings',len(rois)==len(set(rois))==len(set(vols))==85)
    check('exact_ratio_columns',list(ratio.columns[4:])==rois)
    missing=[]
    for r,v in zip(rois,vols):
        a=pd.to_numeric(ratio[r],errors='raise'); b=pd.to_numeric(volume[v],errors='raise')
        check(r+'_finite_or_missing',not np.isinf(a).any() and not np.isinf(b).any())
        missing.append(dict(roi=r,volume_column=v,ratio_observed=int(a.notna().sum()),ratio_missing=int(a.isna().sum()),volume_observed=int(b.notna().sum()),volume_missing=int(b.isna().sum())))
    save(pd.DataFrame(missing),'roi85_missingness.tsv')
    check('18_added_complete',len(added.columns[4:])==18 and added.iloc[:,4:].notna().all().all())
    for col in added.columns[4:]:
        check(col+'_added_equal',np.array_equal(added[col],ratio[col],equal_nan=True))
    for keys in [['model'],['site'],['model','site']]:
        save(cog.groupby(keys,dropna=False).size().reset_index(name='n'),'frequency_'+'_'.join(keys)+'.tsv')
    base=base.set_index('PTID').loc[lock.PTID].reset_index()
    for c in ['Age','Sex','Education','Group']:
        check(c+'_source_equal',base[c].fillna('MISSING').equals(cog[c].fillna('MISSING')))
    phc['date']=pd.to_datetime(phc.EXAMDATE,errors='raise')
    matched=matched.set_index('PTID').loc[lock.PTID].reset_index()
    outcomes=['PHC_MEM','PHC_LAN','PHC_EXF','PHC_VSP']
    date_bad=score_bad=ambiguous=0
    for i,row in cog.iterrows():
        candidates=phc.loc[phc.PTID==row.PTID].copy()
        if candidates.empty:
            date_bad+=int(pd.notna(row.cog_examdate)); continue
        candidates['gap']=(candidates.date-pd.Timestamp(row.scan_date)).abs()
        candidates=candidates.sort_values(['gap','date'],ascending=[True,False])
        chosen=candidates.iloc[0]
        tied=candidates.loc[(candidates.gap==chosen.gap)&(candidates.date==chosen.date)]
        ambiguous+=int(len(tied[outcomes].drop_duplicates())>1)
        date_bad+=int(chosen.date!=pd.to_datetime(row.cog_examdate))
        for o in outcomes:
            score_bad+=int(not np.isclose(chosen[o],row[o],equal_nan=True))
    check('PHC_nearest_later_tie_dates',date_bad==0)
    check('PHC_reproduced_scores',score_bad==0)
    check('PHC_no_conflicting_ties',ambiguous==0)
    counts=[]
    for o in outcomes:
        for tier,window in [('primary',np.inf),('365',365),('90',90)]:
            mask=cog[o].notna() & (cog.gap_days.abs()<=window)
            counts.append(dict(outcome=o,tier=tier,n=int(mask.sum())))
    counts.append(dict(outcome='MMSE',tier='primary',n=int(base.MMSE.notna().sum())))
    save(pd.DataFrame(counts),'outcome_availability.tsv')
    save(pd.DataFrame(checks),'input_checks.tsv')
    with (ROOT/'config/input_hashes.sha256').open('x') as f:
        f.writelines(f'{h}  {p}\n' for h,p in hashes)
    summary=dict(passed=sum(x['pass'] for x in checks),failed=[x['check'] for x in checks if not x['pass']],phc_date_mismatches=date_bad,phc_score_mismatches=score_bad,conflicting_phc_ties=ambiguous,runtime_seconds=time.time()-start)
    with (OUT/'input_validation.json').open('x') as f: json.dump(summary,f,indent=2)
    print(json.dumps(summary,indent=2))
    raise SystemExit(bool(summary['failed']))
