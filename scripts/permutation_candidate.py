"""Candidate HC2 Freedman–Lane CV inference; validity is NOT assumed.

Full-sample nuisance fitting is used only in null construction. The actual CV
models always use training outcomes and training-fitted preprocessing.
"""
import numpy as np
from analysis_common import constrained_folds

NUMERIC=['Age','Education','eTIV_mm3','volume']

def matrix(d,train,test):
    a=d[NUMERIC].to_numpy(float);mu=a[train].mean(0);sd=a[train].std(0)
    assert np.all(sd>0)
    X=[np.ones((len(train),1)),(a[train]-mu)/sd];T=[np.ones((len(test),1)),(a[test]-mu)/sd]
    for name in ['Sex','model']:
        levels=np.unique(d.iloc[train][name]);values=d[name].to_numpy()
        assert set(values[test]).issubset(levels)
        for level in levels[1:]:X.append((values[train]==level)[:,None]);T.append((values[test]==level)[:,None])
    return np.column_stack(X),np.column_stack(T)

def operators(d,y):
    output=[];n=len(d);x=d.ratio.to_numpy(float)
    for rep in range(20):
        f=constrained_folds(y,d.model,17000+rep);plans=[]
        for k in range(5):
            train=np.flatnonzero(f!=k);test=np.flatnonzero(f==k)
            assert not np.intersect1d(train,test).size
            X,T=matrix(d,train,test);Q,R=np.linalg.qr(X,mode='reduced')
            assert np.linalg.matrix_rank(R)==R.shape[1]
            inverse=np.linalg.solve(R,Q.T)
            mean=x[train].mean();sd=x[train].std();assert sd>0
            xx=(x[train]-mean)/sd;xt=(x[test]-mean)/sd
            gamma=inverse@xx;res=xx-X@gamma;ss=res@res;assert ss>1e-10
            u=xt-T@gamma;a=res/ss
            plans.append((train,test,inverse,T,u,a))
        output.append(plans)
    return output

def statistic(plans,Y):
    Y=np.asarray(Y,float)
    if Y.ndim==1:Y=Y[:,None]
    ans=np.zeros(Y.shape[1])
    for rep in plans:
        numerator=np.zeros(Y.shape[1]);denominator=np.zeros(Y.shape[1])
        for train,test,inverse,T,u,a in rep:
            train_y=Y[train];test_y=Y[test]
            p2=T@(inverse@train_y);increment=u[:,None]*(a@train_y)[None,:]
            e2=test_y-p2
            numerator+=np.sum(2*e2*increment-increment**2,axis=0)
            denominator+=np.sum((test_y-train_y.mean(axis=0))**2,axis=0)
        assert np.all(denominator>0)
        ans+=numerator/denominator/len(plans)
    assert np.isfinite(ans).all()
    return ans

def candidate(d,y,seed,permutations=199):
    ids=np.arange(len(d));X,_=matrix(d,ids,ids);Q,R=np.linalg.qr(X,mode='reduced')
    mu=Q@(Q.T@y);res=y-mu;h=np.sum(Q*Q,axis=1);assert np.all(h<1-1e-10)
    hc2=res/np.sqrt(1-h);scanner=d.model.to_numpy();groups=[np.flatnonzero(scanner==s) for s in np.unique(scanner)]
    for g in groups:hc2[g]-=hc2[g].mean()
    rng=np.random.default_rng(seed);seen=set();Y=np.empty((len(y),permutations+1));Y[:,0]=y
    for b in range(permutations):
        p=ids.copy()
        for g in groups:p[g]=rng.permutation(g)
        token=p.tobytes();assert token not in seen;seen.add(token)
        Y[:,b+1]=mu+hc2[p]
    # Observed outcome-balanced folds are frozen for all null permutations.
    plans=operators(d,y);values=statistic(plans,Y)
    pvalue=(1+np.count_nonzero(values[1:]>=values[0]))/(1+permutations)
    return values[0],values[1:],pvalue,float(h.max())
