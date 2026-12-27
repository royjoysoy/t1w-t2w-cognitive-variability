# Authorized reproduction

Use a fresh private checkout with approved inputs. The public tests need no data. The commands below describe the historical analysis order with portable input names. They require files held outside this distribution. Do not use optimized Python because the workflow uses assertions for validation.

## Prepare the inputs

Create an inputs directory beside the checkout. Within it, provide the following authorized files using the original schemas and row order.

| Relative name | Contents |
| --- | --- |
| manifest.tsv | Frozen scan manifest |
| regional/ratios.tsv, regional/volumes.tsv | Corrected native-space means and matching structural volumes |
| regional/mapping.tsv, regional/additional.tsv | Structural mapping and additional regional measurements |
| cognition.tsv, cohort.csv | Matched cognition manifest and locked cohort including MMSE |
| phc.csv, matched.csv | Clinical source and matched records required by the shared validation workflow |
| segmentation/ | Per-scan FreeSurfer stats directories as read by script 02 |

Set FROZEN_MANIFEST_SHA256 and FROZEN_RATIO_SHA256 from independently held original checksums. Keep the approved analysis_spec.yaml and figure_order.tsv in the checkout's config directory. The former supplies site_prediction_sensitivity, including the original roster path, count and digest. The latter supplies roi and display_name in the approved figure order. These files are private. Input filenames have changed, so compare digests by logical input against the private records. Verify all inputs and generated configuration against the freeze before fitting.

The environment file is unpinned. The original prediction environment used Python 3.11.2, NumPy 1.24.2, pandas 1.5.3 and SciPy 1.10.1. The association environment used statsmodels 0.15.0. Exact reproduction requires the original environments and frozen inputs.

## Run in a disposable private workspace

Use Bash in the checkout root. Keep derivatives, logs, configuration generated from data, and results private. Stop on any failed check.

```bash
set -eu
umask 077
: "${FROZEN_MANIFEST_SHA256:?}" "${FROZEN_RATIO_SHA256:?}"
test -f config/analysis_spec.yaml
test -f config/figure_order.tsv
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
mkdir -p derivatives logs results/{validation,correlations,association,sensitivities,prediction}
python scripts/01_validate_inputs.py
python scripts/02_build_analysis_cohorts.py
python scripts/03_build_global_covariates.py
python scripts/04_validate_design_matrices.py
python scripts/07_run_roi_volume_correlations.py
python scripts/validate_association_designs.py
python scripts/validate_prediction_training_designs.py
python scripts/validate_fold_balance.py
python scripts/freeze_site_prediction_exclusions.py
python scripts/validate_primary_site_prediction.py
```

After independent verification of the generated inputs, mappings, centering constants, fold definitions and validation reports, continue in the same shell.

```bash
python scripts/08_run_association_models.py --out results/association/primary_raw.tsv
python scripts/09_apply_association_fdr.py
python scripts/20_modelC_dx_sensitivity.py
python scripts/21_modelC_dx_sensitivity_complete.py
for i in {1..79}; do
  python scripts/13_run_prediction_models.py --chunk-id "$i" --chunk-size 25 --out results/prediction/performance_v1
done
python scripts/16_run_prediction_sensitivities.py
```

Check primary_fdr.tsv, modelC_vs_modelC_dx_comparison.tsv and performance_all_contrasts.tsv by region against approved reference results. Script 16 expects all original tasks. The standalone plot from script 21 is an intermediate output.

## Boundaries

The historical calibration gate failed. Script 06 requires the withheld specification document and private historical Git objects. Scripts 14–15 document nonexecution using a private decision record. Do not bypass those checks or run predictive inference. Historical commit strings are provenance references only.

Raw image processing, QC decisions, clinical linkage, demographics, VISTA, final artwork and typesetting require external resources. No end-to-end rerun is possible from this code alone.
