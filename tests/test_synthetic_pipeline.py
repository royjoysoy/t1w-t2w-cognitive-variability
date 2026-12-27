"""Deterministic known-answer pipeline check, not simulation calibration."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
import pandas as pd
from analysis_common import constrained_folds
from prediction_core import cv_m2

def test_exact_linear_prediction_known_answer():
 t=np.arange(40.)
 d=pd.DataFrame({'Age':t,'Education':np.sin(t),'eTIV_mm3':np.cos(t*.7),'volume':np.sin(t*.37),'Sex':['F','M']*20,'model':['a']*38+['b']*2})
 d['outcome']=2+.1*d.Age+.3*d.Education-.4*d.eTIV_mm3+.6*d.volume
 f=np.array([constrained_folds(d.outcome,d.model,s) for s in [17000,17001]])
 r2,mse=cv_m2(d,'outcome','volume',f)
 assert np.allclose(r2,1,atol=1e-12) and np.all(mse<1e-20)
