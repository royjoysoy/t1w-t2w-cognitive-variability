"""Training-fitted preprocessing and pooled held-out prediction statistics."""
import numpy as np

def design(train,test,numeric,categorical=('Sex','model')):
    tr=train[list(numeric)].to_numpy(float);te=test[list(numeric)].to_numpy(float)
    mean=tr.mean(axis=0);scale=tr.std(axis=0)
    if np.any(scale==0):raise ValueError('Zero training variance')
    A=[np.ones((len(tr),1)),(tr-mean)/scale];B=[np.ones((len(te),1)),(te-mean)/scale]
    for c in categorical:
        levels=sorted(train[c].unique())
        if not set(test[c]).issubset(levels):raise ValueError('Unseen test category')
        for level in levels[1:]:
            A.append((train[c].to_numpy()==level).astype(float)[:,None]);B.append((test[c].to_numpy()==level).astype(float)[:,None])
    X=np.column_stack(A);T=np.column_stack(B)
    if np.linalg.matrix_rank(X)!=X.shape[1]:raise ValueError('Training design rank deficient')
    return X,T,{'mean':mean,'scale':scale}

def cv_m2(sub,outcome,volume,folds):
    y=sub[outcome].to_numpy(float);rs=[];ss=[]
    for f in folds:
        pred=np.full(len(sub),np.nan);null=np.full(len(sub),np.nan)
        for k in range(5):
            train=f!=k;test=~train
            X,T,_=design(sub.loc[train],sub.loc[test],['Age','Education','eTIV_mm3',volume])
            beta=np.linalg.lstsq(X,y[train],rcond=None)[0]
            pred[test]=T@beta;null[test]=y[train].mean()
        sse=np.sum((y-pred)**2);den=np.sum((y-null)**2)
        rs.append(1-sse/den);ss.append(sse/len(y))
    return np.array(rs),np.array(ss)
