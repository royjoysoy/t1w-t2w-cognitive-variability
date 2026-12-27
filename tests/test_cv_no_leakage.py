import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
import pandas as pd
from prediction_core import design

def test_test_changes_do_not_change_fitted_preprocessing():
 r=np.random.default_rng(19);d=pd.DataFrame({'x':r.normal(size=30),'Sex':['F','M']*15,'model':['a']*30})
 train=d.iloc[:20];test=d.iloc[20:].copy()
 X,T,p=design(train,test,['x']);test['x']+=10000
 X2,T2,p2=design(train,test,['x'])
 assert np.array_equal(X,X2) and np.array_equal(p['mean'],p2['mean'])
 assert not np.array_equal(T,T2)
