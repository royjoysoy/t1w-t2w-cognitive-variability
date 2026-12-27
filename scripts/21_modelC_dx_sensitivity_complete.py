#!/usr/bin/env python3
"""Post hoc sensitivity analysis: unattended STEPS 2–5; exclusive new writes.

Imports the unchanged STEP 1 NumPy QR and primary design construction. Only two
CN-reference diagnosis columns are appended. No primary files are modified.
"""
import hashlib
import importlib.util
import json
import os
import platform
import subprocess
import tempfile
import traceback

import numpy as np
import pandas as pd
import scipy

from analysis_common import ROOT, OUTCOMES, load_data, write_tsv
from association_core import bh

spec = importlib.util.spec_from_file_location('validated_step1', ROOT/'scripts/20_modelC_dx_sensitivity.py')
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)
OUT = ROOT/'results/association/modelC_dx_sensitivity'
LABEL = 'Post hoc sensitivity analysis'
ORDER_SOURCE = ROOT/'config/figure_order.tsv'
NOTES = (
    'Diagnosis may partly mediate, or be a consequence of, cognition-related variation. '
    'Attenuation after adjustment is expected and does not by itself show that primary '
    'associations are artifacts of group differences. Persistence indicates an association '
    'is not fully explained by diagnostic group membership; it does not establish a '
    'within-group effect. AD n=66; no group-specific patterns are interpreted. '
    'Primary results and their selection are unchanged. Descriptive counts only.'
)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def text_file(name, text):
    with (OUT/name).open('x') as f:
        f.write(LABEL+'\n'+text.rstrip()+'\n')


def table(name, frame):
    frame = frame.copy()
    if 'analysis_label' not in frame:
        frame.insert(0, 'analysis_label', LABEL)
    write_tsv(frame, OUT/name)


def add_diagnosis(X, d):
    X = X.copy()
    assert d.loc[X.index,'Group'].notna().all()
    assert d.loc[X.index,'Group'].isin(['CN','MCI','AD']).all()
    X['diagnosis_MCI'] = d.loc[X.index,'Group'].eq('MCI').astype(float)
    X['diagnosis_AD'] = d.loc[X.index,'Group'].eq('AD').astype(float)
    return X


def ranks(X):
    Z = X.copy()
    Z.iloc[:,1:] = (Z.iloc[:,1:]-Z.iloc[:,1:].mean())/Z.iloc[:,1:].std(ddof=0)
    return int(np.linalg.matrix_rank(Z)), int(np.linalg.matrix_rank(np.linalg.qr(X.to_numpy())[1]))


def model_row(o, a, X, y, fit, baseline_r2):
    names = list(X.columns)
    k = names.index('ratio'); v = names.index('volume')
    scale = X['ratio'].std(ddof=1)/y.std(ddof=1)
    Z = X.copy()
    Z.iloc[:,1:] = (Z.iloc[:,1:]-Z.iloc[:,1:].mean())/Z.iloc[:,1:].std(ddof=0)
    inv = np.linalg.inv(Z.to_numpy().T@Z.to_numpy())
    n = len(y)
    row = dict(outcome=o,roi=a.roi_name,N=n,model='C_plus_diagnosis',
               formula=f'{o} ~ ratio + volume + age + sex_F + education + eTIV + C(model, reference={sorted(Xc for Xc in SCANNERS)[0]}) + C(diagnosis, reference=CN)',
               ratio_variable=a.ratio_variable,volume_variable=a.structural_variable,
               coefficient=fit['coef'][k],standard_error=fit['se'][k],test_statistic=fit['t'][k],
               p=fit['p'][k],CI_low=fit['low'][k],CI_high=fit['high'][k],
               standardized_effect=fit['coef'][k]*scale,
               standardized_CI_low=fit['low'][k]*scale,standardized_CI_high=fit['high'][k]*scale,
               ratio_SD=X['ratio'].std(ddof=1),volume_SD=X['volume'].std(ddof=1),outcome_SD=y.std(ddof=1),
               volume_coefficient=fit['coef'][v],volume_standardized_effect=fit['coef'][v]*X['volume'].std(ddof=1)/y.std(ddof=1),
               volume_standard_error=fit['se'][v],volume_p=fit['p'][v],
               R2=fit['R2'],adjusted_R2=1-(1-fit['R2'])*(n-1)/fit['df_resid'],
               design_rank=fit['rank'],design_columns=X.shape[1],df_resid=fit['df_resid'],
               condition_number=np.linalg.cond(X),condition_number_standardized=np.linalg.cond(Z),
               ratio_VIF=inv[k,k]*n,volume_VIF=inv[v,v]*n,
               primary_C_same_sample_R2=baseline_r2,delta_R2=fit['R2']-baseline_r2,
               unit_leverage_n=int((~fit['good']).sum()),q=np.nan,
               fdr_family='post hoc; 85 ROIs within outcome; C_plus_diagnosis')
    for dx in ['MCI','AD']:
        j = names.index('diagnosis_'+dx)
        row.update({f'diagnosis_{dx}_coefficient':fit['coef'][j],
                    f'diagnosis_{dx}_standard_error':fit['se'][j],f'diagnosis_{dx}_p':fit['p'][j]})
    return row


def smoke(d, m, constants):
    rng = np.random.default_rng(6442026)
    n = 644
    # Same column structure, entirely synthetic values; no real identifiers copied.
    s = pd.DataFrame(rng.normal(size=(n,len(d.columns))),columns=d.columns)
    groups = np.array(['CN']*377+['MCI']*201+['AD']*66)
    rng.shuffle(groups);s['Group']=groups
    s['model']=rng.choice(['MAGNETOM Prisma','Prisma','Skyra'],n)
    s['Sex']=rng.choice(['F','M'],n)
    for name,sd in [('Age',8),('Education',3),('eTIV_mm3',150000)]:
        s[name]=constants.loc[name,'mean']+rng.normal(0,sd,n)
    a=next(m.itertuples())
    s[a.ratio_variable]=constants.loc[a.ratio_variable,'mean']+rng.normal(0,1,n)
    s[a.structural_variable]=constants.loc[a.structural_variable,'mean']+rng.normal(0,1000,n)
    for o in OUTCOMES:s[o]=rng.normal(size=n)
    g={'ordinary':np.zeros((n,1))}
    o,a,mask,levels,X,y=next(core.designs(s,m.iloc[:1],constants,g))
    X=add_diagnosis(X,s)
    print('STEP 2 PRE-FIT synthetic N=644; CN=377; MCI=201; AD=66; columns='+str(X.columns.tolist()),flush=True)
    planted=pd.Series(0.,index=X.columns)
    planted['intercept']=10.;planted['ratio']=.8;planted['volume']=.0002
    planted['age']=.03;planted['sex_F']=.15;planted['education']=.04;planted['eTIV']=1e-6
    planted['diagnosis_MCI']=-1.2;planted['diagnosis_AD']=-2.1
    planted.loc[planted.index.str.startswith('model_')]=.25
    y=pd.Series(X.to_numpy()@planted.to_numpy()+rng.normal(0,.3,n),index=X.index)
    rank_z,rank_qr=ranks(X)
    assert rank_z==rank_qr==X.shape[1], 'Synthetic design rank deficient'
    fit=core.numpy_qr_fit(X,y)
    recovery=[]
    for name in ['ratio','diagnosis_MCI','diagnosis_AD']:
        j=list(X.columns).index(name)
        err=fit['coef'][j]-planted[name]
        recovery.append(dict(term=name,planted=planted[name],recovered=fit['coef'][j],
                             standard_error=fit['se'][j],error_in_SE=err/fit['se'][j],
                             within_three_SE=bool(abs(err)<=3*fit['se'][j])))
    table('step02_synthetic_recovery.tsv',pd.DataFrame(recovery))
    assert all(r['within_three_SE'] for r in recovery), 'Planted effect not recovered within three sampling SE'
    assert (X.loc[s.Group.eq('CN'),['diagnosis_MCI','diagnosis_AD']]==0).all().all()
    assert np.array_equal(X.diagnosis_MCI,s.Group.eq('MCI').astype(float))
    assert np.array_equal(X.diagnosis_AD,s.Group.eq('AD').astype(float))
    assert np.array_equal(X.iloc[:,:-2].to_numpy(),next(core.designs(s,m.iloc[:1],constants,g))[4].to_numpy())
    baseline=core.numpy_qr_fit(X.iloc[:,:-2],y)
    schema=pd.DataFrame([model_row(o,a,X,y,fit,baseline['R2'])])
    schema['q']=bh(schema.p)
    # Single synthetic row checks schema only; never a real-data FDR family.
    schema['fdr_family']='synthetic schema check only; not inferential results'
    table('step02_synthetic_output_schema.tsv',schema)
    loaded=pd.read_csv(OUT/'step02_synthetic_output_schema.tsv',sep='\t')
    assert set(schema.columns)|{'analysis_label'}==set(loaded.columns)
    assert loaded.N.iloc[0]==644 and loaded.design_rank.iloc[0]==X.shape[1]
    report=f'STEP 2 PASS\nSeed: 6442026; N=644; CN=377, MCI=201, AD=66; scanner levels=3.\nRank={rank_qr}/{X.shape[1]}; CN dummy coding verified.\nRecovery criterion: absolute error <= 3 estimated sampling SE, fixed before fitting.\n'+pd.DataFrame(recovery).to_string(index=False)+'\nOutput schema round-trip PASS. No real-data sensitivity fits in STEP 2.'
    text_file('step02_report.txt',report)
    print(LABEL+' — STEP 2 PASS',flush=True)
    return list(schema.columns)


def real_models(d,m,constants,g,saved,schema):
    influence=np.load(ROOT/'derivatives/association__primary_raw_influence.npz')
    jobs=[];checks=[]
    # Preflight every real design before fitting any model.
    for o,a,mask,levels,X,y in core.designs(d,m,constants,g):
        expected=int(saved.loc[(o,a.roi_name),'N'])
        assert len(y)==expected, f'Analytic N mismatch: {o}/{a.roi_name}: {len(y)} vs {expected}'
        assert np.array_equal(np.flatnonzero(mask),influence[f'{o}__{a.roi_index}__C__row_index']), f'Sample mismatch: {o}/{a.roi_name}'
        assert levels==SCANNERS, f'Scanner levels changed: {o}/{a.roi_name}'
        Xdx=add_diagnosis(X,d)
        rank_z,rank_qr=ranks(Xdx)
        assert rank_z==rank_qr==Xdx.shape[1], f'Rank deficiency: {o}/{a.roi_name}; standardized={rank_z}; QR={rank_qr}; columns={Xdx.shape[1]}'
        assert np.array_equal(Xdx.iloc[:,:-2],X)
        checks.append(dict(outcome=o,roi=a.roi_name,N=len(y),primary_N=expected,
                           diagnosis_missing_n=int(d.loc[mask,'Group'].isna().sum()),
                           sample_identical=True,design_rank=rank_qr,design_columns=Xdx.shape[1]))
        print('STEP 3 PRE-FIT',o,a.roi_name,'N='+str(len(y)),'primary_N='+str(expected),'rank='+str(rank_qr),flush=True)
        jobs.append((o,a,X,y,Xdx))
    for o in OUTCOMES:
        print('STEP 3',o,'analytic N counts:',pd.DataFrame(checks).query('outcome == @o').N.value_counts().sort_index().to_dict(),flush=True)
    rows=[]
    for o,a,X,y,Xdx in jobs:
        baseline=core.numpy_qr_fit(X,y)
        fit=core.numpy_qr_fit(Xdx,y)
        row=model_row(o,a,Xdx,y,fit,baseline['R2'])
        assert set(row)==set(schema)
        assert row['delta_R2']>=-1e-12
        rows.append(row)
    result=pd.DataFrame(rows)
    for o,z in result.groupby('outcome'):
        assert len(z)==85 and z.roi.nunique()==85
        result.loc[z.index,'q']=bh(z.p)
    assert len(result)==425 and result.N.notna().all()
    assert np.isfinite(result.select_dtypes(include='number')).all().all()
    table('modelC_dx_all_models.tsv',result)
    table('step03_sample_rank_checks.tsv',pd.DataFrame(checks))
    ns=pd.DataFrame(checks).groupby(['outcome','N']).size().to_string()
    text_file('step03_report.txt','STEP 3 PASS\n425 models; all samples identical to primary.\nAll designs full rank; 19 columns; original 11 scanner levels unchanged.\nTwo diagnosis columns appended, CN reference.\nNumPy QR unchanged from validated STEP 1.\nBH-FDR: five separate post hoc families, 85 ROIs each.\nPer-outcome N / ROI counts:\n'+ns+'\n'+NOTES)
    print(LABEL+' — STEP 3 PASS',flush=True)
    return result


def compare(result,saved):
    c=saved.reset_index()
    keep=['outcome','roi','N','coefficient','standard_error','CI_low','CI_high','standardized_effect','q','R2']
    comp=c[keep].merge(result,on=['outcome','roi'],suffixes=('_C','_dx'),validate='one_to_one')
    assert len(comp)==425 and (comp.N_C==comp.N_dx).all()
    comp['standardized_CI_low_C']=comp.CI_low_C*comp.ratio_SD/comp.outcome_SD
    comp['standardized_CI_high_C']=comp.CI_high_C*comp.ratio_SD/comp.outcome_SD
    comp['absolute_change']=abs(comp.standardized_effect_dx-comp.standardized_effect_C)
    comp['signed_change']=comp.standardized_effect_dx-comp.standardized_effect_C
    assert comp.standardized_effect_C.ne(0).all()
    comp['percent_change']=100*comp.signed_change/comp.standardized_effect_C
    comp['sign_retained']=np.where(np.sign(comp.standardized_effect_dx)==np.sign(comp.standardized_effect_C),'yes','no')
    comp['primary_FDR_supported']=np.where(comp.q_C<.05,'yes','no')
    comp['dx_FDR_supported']=np.where(comp.q_dx<.05,'yes','no')
    comp['dx_CI_excludes_zero']=np.where((comp.CI_low_dx>0)|(comp.CI_high_dx<0),'yes','no')
    table('modelC_vs_modelC_dx_comparison.tsv',comp)
    mm=comp.loc[comp.outcome.eq('MMSE') & comp.primary_FDR_supported.eq('yes')]
    assert len(mm)==16
    hippocampi=['Left-Hippocampus','Right-Hippocampus']
    groups={'all_16':mm,'non_hippocampal_14':mm.loc[~mm.roi.isin(hippocampi)]}
    groups.update({r:mm.loc[mm.roi.eq(r)] for r in hippocampi})
    counts=[]
    for name,z in groups.items():
        counts.append(dict(subset=name,N_ROIs=len(z),sign_retained=int(z.sign_retained.eq('yes').sum()),
                           dx_FDR_supported=int(z.dx_FDR_supported.eq('yes').sum()),
                           percent_change_median=z.percent_change.median(),percent_change_min=z.percent_change.min(),percent_change_max=z.percent_change.max()))
    counts=pd.DataFrame(counts)
    table('step04_mmse_primary16_counts.tsv',counts)
    new=comp.loc[comp.outcome.eq('MMSE') & comp.primary_FDR_supported.eq('no') & comp.dx_FDR_supported.eq('yes')]
    table('step04_mmse_newly_supported_posthoc.tsv',new)
    phc=comp.loc[comp.outcome.ne('MMSE')].groupby('outcome').agg(primary_supported=('primary_FDR_supported',lambda x:int(x.eq('yes').sum())),dx_supported=('dx_FDR_supported',lambda x:int(x.eq('yes').sum()))).reset_index()
    table('step04_phc_counts.tsv',phc)
    summary='STEP 4 descriptive summary\nPercent change = 100 × (standardized beta_dx − standardized beta_C) / standardized beta_C.\n'+counts.to_string(index=False)+'\nMMSE newly supported ROIs (post hoc, not new findings): '+(', '.join(new.roi) if len(new) else 'none')+'\n'+phc.to_string(index=False)+'\n'+NOTES
    text_file('step04_report.txt',summary)
    print(LABEL+'\n'+summary,flush=True)
    return comp,summary


def outputs(comp,summary,d,m,saved,protected):
    order=pd.read_csv(ORDER_SOURCE,sep='\t')
    mm=comp.loc[comp.outcome.eq('MMSE') & comp.primary_FDR_supported.eq('yes')].set_index('roi')
    assert len(order)==16 and set(order.roi)==set(mm.index)
    mm=mm.loc[order.roi].reset_index()
    names=order.display_name.tolist()
    def qfmt(q):return '<.001' if q<.001 else f'{q:.3f}'
    display=pd.DataFrame({'ROI':names,'ROI_variable':mm.roi,
                          'beta_C_95CI':[f'{r.standardized_effect_C:.3f} [{r.standardized_CI_low_C:.3f}, {r.standardized_CI_high_C:.3f}]' for r in mm.itertuples()],
                          'q_C':[qfmt(x) for x in mm.q_C],
                          'beta_dx_95CI':[f'{r.standardized_effect_dx:.3f} [{r.standardized_CI_low:.3f}, {r.standardized_CI_high:.3f}]' for r in mm.itertuples()],
                          'q_dx':[qfmt(x) for x in mm.q_dx],
                          'percent_change':[f'{x:.3f}' for x in mm.percent_change]})
    table('supp_table_mmse_16roi.tsv',display)
    plot=mm[['roi','standardized_effect_C','standardized_CI_low_C','standardized_CI_high_C','standardized_effect_dx','standardized_CI_low','standardized_CI_high']].copy()
    plot['display_name']=names;plot['plot_order']=np.arange(1,17)
    table('forest_mmse_16roi_plot_data.tsv',plot)
    os.environ['MPLCONFIGDIR']=tempfile.mkdtemp(prefix='modelC_dx_mpl_')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,8))
    pos=np.arange(16)
    for est,lo,hi,offset,color,label in [
        ('standardized_effect_C','standardized_CI_low_C','standardized_CI_high_C',-.16,'#285F8F','Primary Model C'),
        ('standardized_effect_dx','standardized_CI_low','standardized_CI_high',.16,'#C06B25','Model C + diagnosis (post hoc)')]:
        point=mm[est].to_numpy();lower=mm[lo].to_numpy();upper=mm[hi].to_numpy()
        ax.errorbar(point,pos+offset,xerr=np.vstack([point-lower,upper-point]),fmt='o',ms=4,capsize=2,color=color,label=label)
    ax.axvline(0,color='gray',linewidth=.8)
    ax.set_yticks(pos,names);ax.invert_yaxis()
    ax.set_xlabel('Standardized ROI T1w/T2w coefficient (95% CI)')
    ax.set_title('Post hoc sensitivity analysis\n16 primary-supported MMSE ROIs')
    ax.legend(loc='lower right',fontsize=8)
    fig.tight_layout()
    for suffix in ['png','pdf']:
        with (OUT/f'forest_mmse_16roi.{suffix}').open('xb') as f:
            fig.savefig(f,format=suffix,dpi=300,metadata={'Title':LABEL} if suffix=='pdf' else {'Title':LABEL})
    plt.close(fig)
    reproduction=json.loads((OUT/'step1_reproduction_summary.json').read_text())
    ns=saved.reset_index().groupby(['outcome','N']).size().to_string()
    cross=pd.crosstab(d.model,d.Group).reindex(columns=['CN','MCI','AD'])
    text_file('modelC_dx_summary.txt',summary+'\nPer-outcome analytic N / ROI counts:\n'+ns+'\nDiagnosis x scanner_model (existing model values):\n'+cross.to_string()+'\nSTEP 1 maximum reproduction errors:\n'+json.dumps(reproduction['max_absolute_differences'],indent=2)+'\nOrder source: '+str(ORDER_SOURCE.relative_to(ROOT))+'\nStandardized CIs: raw coefficient CI multiplied by sample SD_x / SD_y.\n')
    # Externally-created matplotlib cache is removed from artifact inventory by
    # keeping it outside the result tree at runtime (see main environment setup).
    for p,h in protected.items():assert digest(p)==h, 'Existing file changed: '+str(p.relative_to(ROOT))
    text_file('step05_report.txt','STEP 5 PASS\nAll 425-row model/comparison tables and 16-row Supplement table/forest data written.\nPNG and PDF contain 16 paired standardized estimates with 95% CIs.\nOrdering: saved final manuscript Figure 3 forest data (explicit 16-ROI order); no standalone 16-ROI main table was located.\nExisting source files and STEP 1 outputs unchanged (SHA256 verified).\n'+NOTES)


def main():
    assert OUT.is_dir()
    expected=['step02_report.txt','step03_report.txt','step04_report.txt','step05_report.txt','DONE.txt','run_log.txt','modelC_dx_all_models.tsv','modelC_vs_modelC_dx_comparison.tsv']
    assert not any((OUT/f).exists() for f in expected), 'Refusing to overwrite or resume over existing outputs'
    protected={p:digest(p) for p in OUT.iterdir() if p.is_file()}
    for p in [ROOT/'scripts/20_modelC_dx_sensitivity.py',ROOT/'scripts/association_core.py',ROOT/'scripts/analysis_common.py',ROOT/'results/association/primary_fdr.tsv',ORDER_SOURCE]:protected[p]=digest(p)
    assert json.loads((OUT/'step1_reproduction_summary.json').read_text())['status']=='PASS'
    d,m=load_data()
    saved=pd.read_csv(ROOT/'results/association/primary_fdr.tsv',sep='\t').query("model == 'C'").set_index(['outcome','roi'])
    constants=pd.read_csv(ROOT/'config/centering_constants.tsv',sep='\t').set_index('variable')
    g=np.load(ROOT/'derivatives/global_covariates.npz')
    global SCANNERS
    SCANNERS=sorted(d.model.unique())
    assert len(SCANNERS)==11 and d.Group.value_counts().to_dict()=={'CN':377,'MCI':201,'AD':66}
    print(LABEL+'\nRows: analysis=644, ROIs=85, primary C=425\nColumns: '+str(d.columns.tolist())+'\nGroup Ns: '+str(d.Group.value_counts().to_dict()),flush=True)
    current=2
    try:
        schema=smoke(d,m,constants)
        current=3
        result=real_models(d,m,constants,g,saved,schema)
        current=4
        comp,summary=compare(result,saved)
        current=5
        outputs(comp,summary,d,m,saved,protected)
    except Exception:
        name=f'step{current:02d}_report.txt'
        if not (OUT/name).exists():text_file(name,f'STEP {current} HARD STOP / FAILURE\n'+traceback.format_exc())
        raise
    log=[LABEL,'Python '+platform.python_version(),'numpy '+np.__version__,'pandas '+pd.__version__,'scipy '+scipy.__version__,
         'Script: scripts/21_modelC_dx_sensitivity_complete.py',
         'Validated design/QR: scripts/20_modelC_dx_sensitivity.py (unchanged)',
         'OLS: explicit numpy QR, nonrobust covariance; t inference with n-rank df.',
         'BH: existing association_core.bh; importing that module loads its dependencies; no statsmodels fits called.']
    git=subprocess.run(['git','rev-parse','HEAD'],cwd=ROOT,capture_output=True,text=True)
    log.append('Git commit: '+(git.stdout.strip() if git.returncode==0 else 'unavailable'))
    for line in (ROOT/'config/input_hashes.sha256').read_text().splitlines():
        h,name=line.split('  ',1);p=ROOT.parent/name
        rows=len(pd.read_csv(p,sep='\t' if p.suffix=='.tsv' else ','))
        log.append(f'Input: ../{name}; rows={rows}; SHA256={h}')
    for p in [ROOT/'config/roi85_manifest.tsv',ROOT/'config/centering_constants.tsv',ROOT/'results/association/primary_fdr.tsv',ORDER_SOURCE]:
        log.append(f'Input: {p.relative_to(ROOT)}; rows={len(pd.read_csv(p,sep=chr(9)))}; SHA256={digest(p)}')
    log.append('Input: derivatives/global_covariates.npz; shapes='+str({k:g[k].shape for k in g.files}))
    log.append('Input: derivatives/association__primary_raw_influence.npz; saved model sample indices verified for all 425 fits.')
    log.extend(['Existing file checksums unchanged: '+str(len(protected)),NOTES])
    text_file('run_log.txt','\n'.join(log))
    entries=[]
    for p in sorted(OUT.rglob('*')):
        if not p.is_file():continue
        if p.suffix=='.tsv':count=str(len(pd.read_csv(p,sep='\t')));unit='data rows (header excluded)'
        elif p.suffix in ['.png','.pdf']:count='N/A';unit='binary figure; 16 ROIs, 32 estimates'
        else:count=str(len(p.read_text().splitlines()));unit='text lines'
        entries.append(f'{p.relative_to(OUT)}\t{count}\t{unit}')
    # Include DONE itself, with an exact line count.
    done_lines=[LABEL,'COMPLETE: STEPS 2–5','file\trow_count\tcount_definition']+entries
    done_lines.append(f'DONE.txt\t{len(done_lines)+1}\ttext lines (including this entry)')
    with (OUT/'DONE.txt').open('x') as f:f.write('\n'.join(done_lines)+'\n')
    print(LABEL+'\n'+summary+'\nSTEPS 2–5 COMPLETE; DONE.txt written.',flush=True)


if __name__=='__main__':
    main()
