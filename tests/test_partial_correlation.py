import importlib.util
from pathlib import Path
import numpy as np
from scipy import stats
p=Path(__file__).resolve().parents[1]/'scripts/07_run_roi_volume_correlations.py'
s=importlib.util.spec_from_file_location('partial',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
def test_analytic_orthogonal_example():
 n=50;t=np.arange(n);z=np.cos(2*np.pi*t/n);a=np.sin(2*np.pi*t/n);b=np.cos(4*np.pi*t/n)
 r,_,_,_=m.partial(4*z+a,2*z+.6*a+.8*b,np.column_stack([np.ones(n),z]))
 assert np.isclose(r,.6)
 p,ci,df=m.inference(r,n,1)
 assert df==47
 assert np.isclose(p,2*stats.t.sf(.6*np.sqrt(47/.64),47))
 assert np.allclose(ci,np.tanh(np.arctanh(.6)+np.array([-1,1])*stats.norm.ppf(.975)/np.sqrt(46)))
