import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from analysis_common import constrained_folds
import numpy as np
import pytest

def test_singleton_rejected():
 with pytest.raises(ValueError,match='Singleton'):constrained_folds(np.arange(21),['a']*20+['b'],1)
def test_two_members_separate_and_reproducible():
 s=np.array(['a']*100+['b']*2+['c']*10);y=np.arange(len(s))
 f=constrained_folds(y,s,18)
 assert np.array_equal(f,constrained_folds(y,s,18))
 assert f[100]!=f[101]
 for k in range(5):assert set(s[f!=k])==set(s)
 assert max(np.bincount(f))-min(np.bincount(f))<=3
