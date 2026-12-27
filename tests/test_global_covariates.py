import importlib.util
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parents[1]/'scripts/03_build_global_covariates.py'
s=importlib.util.spec_from_file_location('globals',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
def test_missing_contributor_is_not_imputed():
    a=np.ones((3,85));a[0,0]=np.nan;a[1,1]=np.nan
    g,n=m.complete_global(a,[0])
    assert np.isfinite(g[0]) and np.isnan(g[1]) and g[2]==1
    assert list(n)==[84,83,84]
def test_pair_and_ordinary_are_distinct():
    a=np.ones((1,85));a[0,1]=np.nan
    g,_=m.complete_global(a,[0]);h,n=m.complete_global(a,[0,1])
    assert np.isnan(g[0]) and h[0]==1 and n[0]==83
