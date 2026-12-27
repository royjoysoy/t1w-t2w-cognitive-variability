#!/usr/bin/env python3
"""Post hoc sensitivity analysis: gated STEP 1 NumPy primary-C reproduction.

Primary pipeline files are read only. No diagnosis-adjusted models run in STEP 1.
Design construction below is copied from association_core.run(), with Model C
selected and its primary defaults fixed. Importing bh also imports that module's
dependencies; all fitting in this script uses NumPy only.
"""
import contextlib
import hashlib
import json
import platform
import sys

import numpy as np
import pandas as pd
import scipy
from scipy import stats

from analysis_common import ROOT, OUTCOMES, load_data, write_tsv
from association_core import bh


LABEL = 'Post hoc sensitivity analysis — STEP 1 primary Model C reproduction'


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, value):
        for stream in self.streams:
            stream.write(value)
            stream.flush()
        return len(value)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def designs(d, m, constants, g):
    """Verbatim primary construction statements; primary C branch only."""
    pair=False;adjustment='model'
    for o in OUTCOMES:
        for j,a in enumerate(m.itertuples()):
            numeric=pd.DataFrame({'ratio':d[a.ratio_variable]-constants.loc[a.ratio_variable,'mean'],'volume':d[a.structural_variable]-constants.loc[a.structural_variable,'mean'],'age':d.Age-constants.loc['Age','mean'],'education':d.Education-constants.loc['Education','mean'],'eTIV':d.eTIV_mm3-constants.loc['eTIV_mm3','mean'],'sex_F':d.Sex.eq('F').astype(float),'global':g['pair' if pair else 'ordinary'][:,j]})
            numeric['ratio_x_volume']=numeric.ratio*numeric.volume
            eligible=d[o].notna()
            name,terms='C',['ratio','volume']
            cols=terms+['age','sex_F','education','eTIV'];mask=eligible&numeric[cols].notna().all(axis=1)&d[adjustment].notna()
            nums=numeric.loc[mask,cols];levels=sorted(d.loc[mask,adjustment].unique())
            X=pd.concat([pd.Series(1.,index=nums.index,name='intercept'),nums,pd.get_dummies(d.loc[mask,adjustment],prefix=adjustment,drop_first=True,dtype=float)],axis=1).astype(float);y=d.loc[mask,o]
            Z=X.copy();Z.iloc[:,1:]=(Z.iloc[:,1:]-Z.iloc[:,1:].mean())/Z.iloc[:,1:].std(ddof=0)
            assert np.linalg.matrix_rank(Z)==X.shape[1]
            yield o, a, mask, levels, X, y


def numpy_qr_fit(X, y):
    """Nonrobust QR OLS with the covariance convention of primary QR fitting."""
    x = X.to_numpy()
    yy = y.to_numpy()
    Q, R = np.linalg.qr(x)
    rank = np.linalg.matrix_rank(R)
    assert rank == x.shape[1]
    coef = np.linalg.solve(R, Q.T @ yy)
    residual = yy - x @ coef
    rss = np.dot(residual, residual)
    df_resid = len(yy) - rank
    sigma2 = rss / df_resid
    covariance = np.linalg.inv(R.T @ R) * sigma2
    se = np.sqrt(np.diag(covariance))
    t = coef / se
    p = stats.t.sf(np.abs(t), df_resid) * 2
    half_ci = stats.t.ppf(.975, df_resid) * se
    r2 = 1 - rss / np.sum((yy - yy.mean()) ** 2)
    # Exactly the primary threshold and undefined-Cook handling at unit leverage.
    h = np.sum(Q * Q, axis=1)
    good = h < 1 - 1e-10
    cook = np.full(len(yy), np.nan)
    cook[good] = (residual[good] ** 2 / (x.shape[1] * sigma2)) * h[good] / (1 - h[good]) ** 2
    return dict(coef=coef, se=se, t=t, p=p, low=coef-half_ci,
                high=coef+half_ci, R2=r2, rank=rank, df_resid=df_resid,
                residual=residual, leverage=h, cook=cook, good=good)


def step1(out):
    print(LABEL)
    print('Versions:', json.dumps(dict(Python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__)))
    print('Script:', 'scripts/20_modelC_dx_sensitivity.py')
    protected = [ROOT/'scripts/association_core.py', ROOT/'scripts/analysis_common.py', ROOT/'results/association/primary_fdr.tsv']
    before = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    d, m = load_data()
    primary = pd.read_csv(ROOT/'results/association/primary_fdr.tsv', sep='\t')
    saved = primary.loc[primary.model.eq('C')].set_index(['outcome','roi'])
    constants = pd.read_csv(ROOT/'config/centering_constants.tsv', sep='\t').set_index('variable')
    g = np.load(ROOT/'derivatives/global_covariates.npz')
    influence = np.load(ROOT/'derivatives/association__primary_raw_influence.npz')
    print('Input rows:', json.dumps(dict(analysis=len(d), roi_manifest=len(m), primary_fdr=len(primary), primary_C=len(saved))))
    print('Analysis columns:', d.columns.tolist())
    print('Saved result columns:', primary.columns.tolist())
    print('Diagnosis counts:', d.Group.value_counts(dropna=False).to_dict())
    scanner_levels = sorted(d.model.unique())
    print('Scanner levels:', scanner_levels)
    assert len(scanner_levels) == 11
    print('Diagnosis x scanner:\n'+pd.crosstab(d.model,d.Group).reindex(columns=['CN','MCI','AD']).to_string())
    assert len(d) == 644 and len(m) == 85 and len(saved) == 425
    assert d.Group.value_counts().to_dict() == {'CN':377,'MCI':201,'AD':66}
    # Verify and print every sample before any fitting, using saved primary indices.
    for o in OUTCOMES:
        print('Outcome', o, 'saved per-ROI N counts:', saved.loc[o,'N'].value_counts().sort_index().to_dict())
        for a in m.itertuples():
            ids = influence[f'{o}__{a.roi_index}__C__row_index']
            assert len(ids) == saved.loc[(o,a.roi_name),'N']
            assert d.iloc[ids].Group.notna().all()
            print('PRE-FIT',o,a.roi_name,'N='+str(len(ids)),'missing_diagnosis=0')
    rows=[]; diagnostics=[]
    for o,a,mask,levels,X,y in designs(d,m,constants,g):
        ids = influence[f'{o}__{a.roi_index}__C__row_index']
        assert np.array_equal(np.flatnonzero(mask), ids)
        assert levels == scanner_levels
        fit = numpy_qr_fit(X,y)
        k = list(X.columns).index('ratio')
        coefficient = fit['coef'][k]
        rows.append(dict(analysis_label=LABEL,outcome=o,roi=a.roi_name,model='C',N=len(y),
                         coefficient=coefficient,standard_error=fit['se'][k],test_statistic=fit['t'][k],
                         p=fit['p'][k],CI_low=fit['low'][k],CI_high=fit['high'][k],
                         standardized_effect=float(coefficient*X['ratio'].std(ddof=1)/y.std(ddof=1)),
                         R2=fit['R2'],design_rank=fit['rank'],df_resid=fit['df_resid']))
        key=f'{o}__{a.roi_index}__C'
        old_h = influence[key+'__leverage']
        old_cook = influence[key+'__cook']
        verio = d.loc[mask,'model'].eq('Verio').to_numpy()
        ref = saved.loc[(o,a.roi_name)]
        assert np.array_equal(~fit['good'], old_h >= 1-1e-10)
        assert np.array_equal(np.isnan(fit['cook']), np.isnan(old_cook))
        assert int((~fit['good']).sum()) == ref.unit_leverage_n
        assert int(verio.sum()) == ref.Verio_retained_n == 1
        assert (~fit['good'])[verio].all() and np.isnan(fit['cook'][verio]).all()
        diagnostics.append(dict(analysis_label=LABEL,outcome=o,roi=a.roi_name,N=len(y),
                                Verio_retained_n=int(verio.sum()),unit_leverage_n=int((~fit['good']).sum()),
                                unit_leverage_mask_matches=True,Cooks_nan_mask_matches=True,
                                max_leverage_error=float(np.max(np.abs(fit['leverage']-old_h))),
                                max_residual_error=float(np.max(np.abs(fit['residual']-influence[key+'__residual'])))))
    results=pd.DataFrame(rows);results['q']=np.nan
    for o,z in results.groupby('outcome'):
        assert len(z)==85 and z.roi.nunique()==85
        results.loc[z.index,'q']=bh(z.p)
    aligned=results.set_index(['outcome','roi']).loc[saved.index]
    fields=['coefficient','standard_error','test_statistic','p','CI_low','CI_high','standardized_effect','R2','q']
    errors={col:float((aligned[col]-saved[col]).abs().max()) for col in fields}
    support={}
    for o in OUTCOMES:
        old=set(saved.loc[o].index[saved.loc[o,'q']<.05]);new=set(aligned.loc[o].index[aligned.loc[o,'q']<.05])
        support[o]=dict(primary_count=len(old),numpy_count=len(new),exact_match=old==new)
    passed=all(v<=1e-12 for v in errors.values()) and all(v['exact_match'] and v['primary_count']==(16 if o=='MMSE' else 0) for o,v in support.items())
    summary=dict(analysis_label=LABEL,status='PASS' if passed else 'FAIL',models=425,
                 max_absolute_differences=errors,FDR_supported_sets=support,
                 all_samples_identical=True,scanner_levels=scanner_levels,
                 Verio=dict(retained_in_all_425_models=True,unit_leverage_in_all_425_models=True,
                            Cooks_distance_undefined_as_primary=True,excluded_from_fits=False),
                 primary_source_hashes=before)
    for p in protected:
        assert hashlib.sha256(p.read_bytes()).hexdigest()==before[str(p.relative_to(ROOT))]
    write_tsv(results,out/'step1_primary_C_numpy_reproduction.tsv')
    write_tsv(pd.DataFrame(diagnostics),out/'step1_primary_C_leverage_checks.tsv')
    with (out/'step1_reproduction_summary.json').open('x') as f:
        json.dump(summary,f,indent=2);f.write('\n')
    print(json.dumps(summary,indent=2))
    print('STOP: STEP 1 gate. No diagnosis-adjusted models fitted.')
    if not passed:
        raise SystemExit('STEP 1 reproduction failed; do not proceed.')


if __name__ == '__main__':
    out=ROOT/'results/association/modelC_dx_sensitivity'
    out.mkdir(exist_ok=False)
    with (out/'step1_run_log.txt').open('x') as log:
        with contextlib.redirect_stdout(Tee(sys.stdout,log)):
            step1(out)
