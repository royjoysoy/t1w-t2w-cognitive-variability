#!/usr/bin/env python3
"""Freeze or verify the outcome-independent primary-site-only prediction roster.

Reuses the already completed private roster without overwriting it. Crossed site
and temporal prediction is outside the approved analysis scope.
"""
import hashlib,json
import pandas as pd
import yaml
from analysis_common import ROOT,load_data,write_tsv
if __name__=='__main__':
 d,_=load_data();meta=d.loc[d.model.ne('Verio')];counts=meta.site.value_counts();sites=counts.index[counts.eq(1)]
 expected=meta.loc[meta.site.isin(sites),['PTID','scan_key','site','model']].sort_values('site').reset_index(drop=True)
 assert len(expected)==expected.PTID.nunique()==expected.site.nunique()==5
 spec=yaml.safe_load((ROOT/'config/analysis_spec.yaml').read_text())['site_prediction_sensitivity'];path=ROOT/spec['fixed_roster_private_path']
 if path.exists():
  saved=pd.read_csv(path,sep='\t');assert saved.equals(expected)
 else:write_tsv(expected,path);path.chmod(0o600)
 digest=hashlib.sha256(path.read_bytes()).hexdigest();assert digest==spec['fixed_roster_sha256']
 print(json.dumps({'fixed_roster_n':5,'sha256':digest,'scope':'primary_no_window_site_prediction_only','outcome_independent':True},indent=2))
