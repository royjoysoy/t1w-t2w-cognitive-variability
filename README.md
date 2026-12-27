# T1w/T2w and Cognitive Variability

Analysis code for regional T1w/T2w, volume and MMSE in ADNI-4. This snapshot starts with privately prepared imaging and clinical inputs. It contains no study datasets, fitted estimates, figures or submission files.

## Run the synthetic checks

From the repository root with Conda installed, run

```bash
conda env create -f environment.yml
conda activate T1_T2_ratio
PYTHONPATH=scripts python -m pytest -q tests
```

The tests cover fold construction, training-only preprocessing, regression, partial correlation, global covariates and permutation calculations. They use synthetic inputs and do not verify the published estimates.

## Locate the analyses

| Manuscript item | Source under scripts/ |
| --- | --- |
| Cohort and Table 1 | 01–04 validate previously selected scans, clinical inputs and regional mappings. The demographic report requires external processing. |
| Table S1 | 07 computes raw and adjusted correlations with separate multiplicity corrections. |
| Table 2, Table S2 and Figure 1A–B | 08–09 and association_core.py fit and correct the primary models. Use MMSE Model C. Scripts 20–21 reproduce that model and add diagnosis. Use standardized intervals. Attenuation is the negative of signed percent change. |
| Table 2, Table S2 and Figure 1C | 13, 16 and prediction_core.py implement repeated cross-validation. Select MMSE, primary tier, scanner adjustment and M4 minus M2. |
| Supplementary prediction methods | 05–06 and the calibration helpers document the procedure. Calibration failed. Prediction is descriptive only. |
| Table S3 | The separate VISTA pipeline and comparison outputs are excluded from this distribution. |

Use unrounded primary q < 0.05 to identify the main table regions. The remaining regions form S2. Each model retains its full 85-region correction family. The shared programs include additional outcomes needed by the original workflow.

See [authorized reproduction](docs/REPRODUCTION.md) for required inputs and limitations. Apply for data access through [ADNI](https://adni.loni.usc.edu/). The [MIT license](LICENSE) covers project code. External tools, data and third-party resources remain subject to their own terms.
