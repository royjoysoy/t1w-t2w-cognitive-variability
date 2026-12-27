#!/usr/bin/env python3
"""Validate anatomical source values and freeze an explicitly reviewed ROI map."""
from pathlib import Path
import hashlib,json
import pandas as pd
import numpy as np
R=Path(__file__).resolve().parents[1]; S=R.parent
p=S/'inputs/regional'
m=pd.read_csv(p/'mapping.tsv',sep='\t')
v=pd.read_csv(p/'volumes.tsv',sep='\t')
# Reviewed anatomical pairs: 8 deep nuclei, 3 white-matter/cerebellar pairs,
# 31 DKT cortical homologs; Brain-Stem has no contralateral counterpart.
deep=['Thalamus','Caudate','Putamen','Pallidum','Hippocampus','Amygdala','Accumbens','VentralDC','Cerebral-White-Matter','Cerebellum-White-Matter','Cerebellum-Cortex']
cortex=['caudalanteriorcingulate','caudalmiddlefrontal','entorhinal','fusiform','inferiortemporal','isthmuscingulate','lateralorbitofrontal','medialorbitofrontal','middletemporal','parahippocampal','parsopercularis','parsorbitalis','parstriangularis','postcentral','posteriorcingulate','precentral','rostralanteriorcingulate','rostralmiddlefrontal','superiorfrontal','superiortemporal','transversetemporal','insula','cuneus','inferiorparietal','lateraloccipital','lingual','paracentral','pericalcarine','precuneus','superiorparietal','supramarginal']
pairs=[('Left-'+s,'Right-'+s) for s in deep]+[('ctx-lh-'+s,'ctx-rh-'+s) for s in cortex]
assert len(pairs)==42 and set(sum(([a,b] for a,b in pairs),[]))==set(m.roi_name)-{'Brain-Stem'}
with (R/'config/bilateral_roi_pairs.tsv').open('x') as f:pd.DataFrame(pairs,columns=['left_roi','right_roi']).to_csv(f,sep='\t',index=False)
with (R/'config/roi85_manifest.tsv').open('x') as f:m.to_csv(f,sep='\t',index=False)
source_hashes=[]; mismatches=[]
for i,row in v.iterrows():
    d=S/'inputs/segmentation'/row.scan_key/'stats'; tables={}; measures={}
    for filename in ['aseg.stats','lh.aparc.DKTatlas.stats','rh.aparc.DKTatlas.stats']:
        file=d/filename; raw=file.read_bytes(); source_hashes.append(hashlib.sha256(raw).hexdigest())
        table={}
        for line in raw.decode().splitlines():
            if line.startswith('# Measure '):
                q=[t.strip() for t in line[10:].split(',')]
                if len(q)>=5:measures[q[1]]=float(q[3])
            elif line and not line.startswith('#'):
                q=line.split()
                if len(q)>=5:table[q[4] if filename=='aseg.stats' else q[0]]=float(q[3])
        tables[filename]=table
    for _,a in m.iterrows():
        table=measures if a.source_type=='aseg Measure' else tables['lh.aparc.DKTatlas.stats' if a.roi_name.startswith('ctx-lh-') else 'rh.aparc.DKTatlas.stats' if a.roi_name.startswith('ctx-rh-') else 'aseg.stats']
        x=table.get(a.exact_structural_source_name,np.nan)
        if not np.isclose(x,row[a.structural_variable],rtol=1e-12,atol=1e-10,equal_nan=True):mismatches.append((i,a.roi_name))
    if not np.isclose(measures['eTIV'],row.eTIV_mm3,rtol=1e-12):mismatches.append((i,'eTIV'))
report={'source_files_read':len(source_hashes),'source_hash_sequence_sha256':hashlib.sha256('\n'.join(source_hashes).encode()).hexdigest(),'volume_cells_checked':644*85,'eTIV_cells_checked':644,'mismatch_count':len(mismatches),'bilateral_pairs':42,'unpaired_rois':['Brain-Stem']}
with (R/'results/validation/structural_source_validation.json').open('x') as f:json.dump(report,f,indent=2)
print(json.dumps(report,indent=2));assert not mismatches,'Source volume mismatch: stop'
