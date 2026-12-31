# Task F1 — Real Wide Data

## Source

- Dataset: **UCI Machine Learning Repository, Breast Cancer Wisconsin (Diagnostic)**.
- Download URL: [https://archive.ics.uci.edu/ml/datasets/Breast+Cancer+Wisconsin+(Diagnostic)](https://archive.ics.uci.edu/ml/datasets/Breast+Cancer+Wisconsin+(Diagnostic)).
- Downloaded: **2026-12-31**.
- Raw files: `data_real/wdbc.data` and `data_real/wdbc.names`.
- Rows: **569**; numeric predictors: **30**; target: diagnosis.

## Audit

- Exact duplicate rows: **0**.
- Repeated ID values: **0**.
- Blank numeric cells: **0**.
- Diagnosis classes: {0: 357, 1: 212}.

The file is complete: no blanks and no operator sentinels were found.
The diagnostic field is binary and the 30 predictors are the mean, 
standard-error, and worst values for 10 base measurements.

## Missingness and imputation

There is no real missingness in WDBC, so mean/median imputation is 
a no-op on the original file. A separate 28-row, 5% artificial 
missingness sensitivity on `area_mean` is reported below.

| strategy      |   n_used |    mean |      sd |      r |   sd_vs_complete |   r_vs_complete |
|:--------------|---------:|--------:|--------:|-------:|-----------------:|----------------:|
| complete-case |      541 | 655.763 | 348.611 | 0.9889 |           1      |          1      |
| mean          |      569 | 655.763 | 339.91  | 0.9657 |           0.975  |          0.9765 |
| median        |      569 | 650.612 | 340.664 | 0.9646 |           0.9772 |          0.9754 |
| regression    |      569 | 654.555 | 347.903 | 0.9894 |           0.998  |          1.0005 |

## Named defect

The strongest pairwise correlation is **radius_mean vs perimeter_mean: r=0.997855**.
In total, **15** feature pairs exceed |r| > 0.95.
This is redundant feature engineering: mean radius/area/perimeter 
families and their worst counterparts measure overlapping geometry.
Using all 30 columns in PCA therefore counts the same morphology 
several times.

## Statistics

Statistics for all 30 predictors are in `partF1_statistics.csv`. The table reports n, mean, median, mode, sd, IQR, min, max, skew, kurtosis and the median/IQR or mean/sd centre rule.

## Four figures

- `partF1_distribution.png`: distribution of mean radius.
- `partF1_relationship.png`: mean radius vs mean area.
- `partF1_heatmap.png`: 30x30 correlation structure.
- `partF1_pca_scree.png`: standardized PCA scree.

## PCA

- Standardized PCA PC1: **44.27%**.
- k for 95% cumulative variance: **10**.
- Elbow candidate: **1**.
- PC1-PC5 cumulative variance: `44.27%, 63.24%, 72.64%, 79.24%, 84.73%`.
- PC1 top five loadings:
  - `concave_points_mean: +0.261`
  - `concavity_mean: +0.258`
  - `concave_points_worst: +0.251`
  - `compactness_mean: +0.239`
  - `perimeter_worst: +0.237`

The 95% rule is used for the stated k because it is directly
interpretable, while the elbow is a sensitivity candidate. On this
real file, both rules would need to be reported rather than treating
PCA as a biological factor with no loadings.
