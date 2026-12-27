#!/usr/bin/env python3
"""Exact binomial design calculation; no random sampling or cognitive fitting."""
from pathlib import Path
import json
from scipy.stats import binom
R=Path(__file__).resolve().parents[1]
rows=[]
for alpha,inflated in [(.05,.065),(.01,.013)]:
 for n in range(100,20001):
  critical=int(binom.ppf(.95,n,alpha))+1
  power=float(binom.sf(critical-1,n,inflated))
  if power>=.8:break
 reference=1500;refcrit=int(binom.ppf(.95,reference,alpha))+1
 rows.append({'null_rate':alpha,'inflated_rate':inflated,'one_sided_size':.05,'target_power':.8,'smallest_exact_n':n,'critical_count':critical,'achieved_power':power,'power_at_1500':float(binom.sf(refcrit-1,reference,inflated))})
with (R/'results/validation/calibration_binomial_precision.json').open('x') as f:json.dump(rows,f,indent=2)
print(json.dumps(rows,indent=2))
