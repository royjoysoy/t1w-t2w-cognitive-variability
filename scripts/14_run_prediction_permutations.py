#!/usr/bin/env python3
"""Enforce the failed calibration gate: no real-data permutations are authorized."""
import json
from pathlib import Path
R=Path(__file__).resolve().parents[1]
p=R/'results/prediction/calibration_development_evaluation_v1/calibration_decision.json';decision=json.loads(p.read_text())
if not decision['full_inference_gate_pass']:
 result={'status':'not_run','reason':'prespecified prediction calibration failed; no validated primary inference','real_data_permutations':0,'valid_real_data_permutations':0,'real_data_prediction_pvalues':0,'SGE_jobs':[],'calibration_specification_commit':decision['specification_commit']}
 with (R/'results/prediction/real_data_inference_not_run.json').open('x') as f:json.dump(result,f,indent=2)
 print(json.dumps(result,indent=2))
else:raise RuntimeError('A fully validated implementation and frozen 10,000-index manifest are required before any real-data permutation execution')
