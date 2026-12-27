"""Independent-observation OLS association/interaction models and diagnostics."""
import json
import numpy as np
import pandas as pd
import statsmodels.api as sm
from analysis_common import ROOT,OUTCOMES,load_data,write_tsv

def bh(p):
 p=np.asarray(p);s=np.argsort(p);q=np.empty(len(p));q[s]=np.minimum(1,np.minimum.accumulate((p[s]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]);return q

def run(out,interaction=False,smoke=False,tier='primary',adjustment='model',exclude_trio=False,pair=False):
 d,m=load_data();constants=pd.read_csv(ROOT/'config/centering_constants.tsv',sep='\t').set_index('variable');g=np.load(ROOT/'derivatives/global_covariates.npz');rows=[];influence={}
 outcomes=OUTCOMES if tier=='primary' else OUTCOMES[1:]
 for o in outcomes[:1] if smoke else outcomes:
  for j,a in enumerate(m.iloc[:1].itertuples() if smoke else m.itertuples()):
   numeric=pd.DataFrame({'ratio':d[a.ratio_variable]-constants.loc[a.ratio_variable,'mean'],'volume':d[a.structural_variable]-constants.loc[a.structural_variable,'mean'],'age':d.Age-constants.loc['Age','mean'],'education':d.Education-constants.loc['Education','mean'],'eTIV':d.eTIV_mm3-constants.loc['eTIV_mm3','mean'],'sex_F':d.Sex.eq('F').astype(float),'global':g['pair' if pair else 'ordinary'][:,j]})
   numeric['ratio_x_volume']=numeric.ratio*numeric.volume
   eligible=d[o].notna()
   if tier!='primary':eligible &= d.gap_days.abs()<=int(tier)
   if exclude_trio:eligible &= ~((d.model=='TrioTim')&d.site.eq('Nathan Kline Institute for Psychiatric Research'))
   models=[('interaction',['ratio','volume','ratio_x_volume'])] if interaction else [('B_pair',['ratio','global'])] if pair else [('A',['ratio']),('B',['ratio','global']),('C',['ratio','volume'])]
   if pair and a.roi_name=='Brain-Stem':continue
   for name,terms in models:
    cols=terms+['age','sex_F','education','eTIV'];mask=eligible&numeric[cols].notna().all(axis=1)&d[adjustment].notna()
    nums=numeric.loc[mask,cols];levels=sorted(d.loc[mask,adjustment].unique())
    X=pd.concat([pd.Series(1.,index=nums.index,name='intercept'),nums,pd.get_dummies(d.loc[mask,adjustment],prefix=adjustment,drop_first=True,dtype=float)],axis=1).astype(float);y=d.loc[mask,o]
    Z=X.copy();Z.iloc[:,1:]=(Z.iloc[:,1:]-Z.iloc[:,1:].mean())/Z.iloc[:,1:].std(ddof=0)
    assert np.linalg.matrix_rank(Z)==X.shape[1]
    fit=sm.OLS(y,X).fit(method='qr');target='ratio_x_volume' if interaction else 'ratio';ci=fit.conf_int().loc[target];n=len(y);p=X.shape[1]
    Q=np.linalg.qr(X,mode='reduced')[0];h=np.sum(Q*Q,axis=1);cook=np.full(n,np.nan);good=h<1-1e-10
    residual=fit.resid.to_numpy();cook[good]=(residual[good]**2/(p*fit.mse_resid))*h[good]/(1-h[good])**2
    inv=np.linalg.inv(Z.to_numpy().T@Z.to_numpy());target_index=list(X.columns).index(target)
    row=dict(outcome=o,roi=a.roi_name,model=name,tier=tier,adjustment=adjustment,N=n,formula=f"{o} ~ "+' + '.join(cols)+f' + C({adjustment}, reference={levels[0]})',coefficient=float(fit.params[target]),standard_error=float(fit.bse[target]),test_statistic=float(fit.tvalues[target]),p=float(fit.pvalues[target]),CI_low=float(ci.iloc[0]),CI_high=float(ci.iloc[1]),standardized_effect=float(fit.params[target]*X[target].std(ddof=1)/y.std(ddof=1)),R2=float(fit.rsquared),adjusted_R2=float(fit.rsquared_adj),design_rank=int(fit.model.rank),design_columns=p,condition_number=float(np.linalg.cond(X)),condition_number_standardized=float(np.linalg.cond(Z)),VIF=float(inv[target_index,target_index]*n),ratio_VIF=float(inv[list(X.columns).index('ratio'),list(X.columns).index('ratio')]*n),excluded_from_frozen_cohort=644-n,missing_outcome_n=int(d[o].isna().sum()),max_leverage=float(h.max()),unit_leverage_n=int((~good).sum()),max_finite_Cooks_distance=float(np.nanmax(cook)),Verio_retained_n=int(d.loc[mask,'model'].eq('Verio').sum()))
    if name.startswith('B'):
     count=g['pair_n_contributing_observed' if pair else 'n_contributing_observed'][mask,j];row.update(n_contributing_observed_min=int(count.min()),n_contributing_observed_max=int(count.max()))
    if interaction:
     cov=fit.cov_params();row.update(ratio_main=float(fit.params['ratio']),volume_main=float(fit.params['volume']),intercept=float(fit.params['intercept']),ratio_main_variance=float(cov.loc['ratio','ratio']),interaction_variance=float(cov.loc[target,target]),ratio_interaction_covariance=float(cov.loc['ratio',target]),primary_volume_SD=float(constants.loc[a.structural_variable,'sd']))
    assert np.isfinite([row['coefficient'],row['standard_error'],row['p'],row['CI_low'],row['CI_high']]).all()
    rows.append(row);key=f'{o}__{a.roi_index}__{name}';influence[key+'__residual']=residual;influence[key+'__leverage']=h;influence[key+'__cook']=cook;influence[key+'__row_index']=np.flatnonzero(mask)
 out=ROOT/out;out.parent.mkdir(parents=True,exist_ok=True);write_tsv(pd.DataFrame(rows),out)
 tag=out.parent.name+'__'+out.stem
 with (ROOT/'derivatives'/f'{tag}_influence.npz').open('xb') as f:np.savez_compressed(f,**influence)
 print(json.dumps({'rows':len(rows),'output':str(out.relative_to(ROOT)),'interaction':interaction,'smoke':smoke,'min_N':min(r['N'] for r in rows),'max_N':max(r['N'] for r in rows)},indent=2))

def apply_fdr(source,out):
 d=pd.read_csv(ROOT/source,sep='\t');d['q']=np.nan
 for key,z in d.groupby(['model','outcome']):
  assert len(z)==85 and z.roi.nunique()==85 and z.p.notna().all()
  d.loc[z.index,'q']=bh(z.p)
 write_tsv(d,ROOT/out);print('FDR rows',len(d),'families',d.groupby(['model','outcome']).ngroups)
