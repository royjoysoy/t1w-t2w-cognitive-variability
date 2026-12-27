"""Validate NumPy solver against statsmodels on deterministic nonclinical data."""
import json
import numpy as np
import statsmodels.api as sm
from analysis_common import ROOT
n=100;t=np.arange(n,dtype=float);X=np.column_stack([np.ones(n),t/100,np.sin(t),np.cos(t*.7)]);y=X@np.array([1.,2.,3.,-1.])+np.sin(t*.37)
a=np.linalg.lstsq(X,y,rcond=None)[0];b=sm.OLS(y,X).fit().params
assert np.allclose(a,b,rtol=1e-12,atol=1e-12)
with (ROOT/'results/validation/numpy_statsmodels_reference.json').open('x') as f:json.dump({'maximum_coefficient_difference':float(np.max(np.abs(a-b))),'numpy':np.__version__,'statsmodels':sm.__version__,'participant_data_used':False},f,indent=2)
print('NumPy/statsmodels reference passed.')
