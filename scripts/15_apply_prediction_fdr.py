#!/usr/bin/env python3
"""Do not manufacture prediction q-values when validated p-values are absent."""
import json
from pathlib import Path
R=Path(__file__).resolve().parents[1]
z=json.loads((R/'results/prediction/real_data_inference_not_run.json').read_text());assert z['real_data_prediction_pvalues']==0
with (R/'results/prediction/prediction_FDR_not_run.json').open('x') as f:json.dump({'status':'not_run','reason':'no validated prediction p-values','q_values_calculated':0},f,indent=2)
print('Prediction FDR not run: no validated prediction p-values.')
