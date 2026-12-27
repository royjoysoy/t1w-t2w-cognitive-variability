#!/usr/bin/env python3
"""Validate and summarize the shared M1–M4 performance and sensitivity dispatcher."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from analysis_common import ROOT,write_tsv
source=ROOT/'results/prediction/performance_v1';files=sorted(source.glob('task_*.json'));assert len(files)==1955
rows=[]
for task,p in enumerate(files,1):
 d=json.loads(p.read_text());assert d['complete'] and d['task']==task and d['repetitions']==20
 assert d['sensitivity']!='site' or d['tier']=='primary'
 reps=pd.read_csv(source/f'task_{task:04d}_repetitions.tsv',sep='\t');assert len(reps)==80 and reps.R2_CV.notna().all()
 pivot=reps.pivot(index='repetition',columns='model',values='R2_CV')
 assert np.allclose(pivot.mean().sort_index().to_numpy(),np.array([d['models'][k] for k in sorted(d['models'])]))
 for contrast,z in d['contrasts'].items():
  full,reduced=contrast.split('-');assert np.isclose(z['delta_R2'],(pivot[full]-pivot[reduced]).mean())
  rows.append(dict(task=task,outcome=d['outcome'],tier=d['tier'],sensitivity=d['sensitivity'],roi=d['roi'],N=d['N'],contrast=contrast,**d['models'],**z,inference='descriptive_only'))
table=pd.DataFrame(rows);write_tsv(table,ROOT/'results/prediction/performance_all_contrasts.tsv')
write_tsv(table.loc[table.sensitivity.ne('scanner')|table.tier.ne('primary')],ROOT/'results/sensitivities/prediction_sensitivities.tsv')
with (ROOT/'results/validation/stage6_prediction_validation.json').open('x') as f:json.dump({'tasks':1955,'contrast_rows':len(table),'models_per_task':4,'site_temporal_crossings':0,'prediction_p_or_q_computed':False,'complete':True},f,indent=2)
print('Validated 1955 tasks and',len(table),'contrast rows.')
