# Task D — PCA

## D1
See `partD_pca_byhand.md` for the ten-step derivation and three-way implementation comparison.

## D2 — Scale sensitivity

- Raw/mean-centred-only PC1: **99.997%**.
- Raw k for 95%: **1**.
- Raw PC1 largest loading column: **income_household_pkr +1.000000**.
- Income share of raw variance: **99.996760%**.
- Largest/smallest positive raw variance ratio: **1.092e+13**.
- Standardised PC1/PC2/PC3: **17.13% / 11.43% / 10.78%**.
- Standardised k for 80/90/95: **15 / 20 / 23**.
- Standardised PC1 top three loadings: **glucose_mgdl -0.381**, **glucose_mmol -0.381**, **bmi -0.343**.

The memo's 95% claim is a unit artifact: unscaled variance is dominated by rupees. Standardizing makes glucose, BMI and triglycerides compete on comparable scales.

## D3 — Proper 24-column PCA

Kept **24** columns: age_years, activity_score, bmi, sbp_mmhg, dbp_mmhg, pulse_bpm, glucose_mgdl, hba1c_pct, chol_total_mgdl, hdl_mgdl, trig_mgdl, creatinine_mgdl, hb_gdl, wbc_k, platelets_k, alt_u, ast_u, tsh_miu, crp_mgl, vitd_ngml, ferritin_ngml, albumin_gdl, sodium_mmol, potassium_mmol.

- K for 80/90/95: **12 / 17 / 19**.
- Elbow k: **4**.
- K 95% target: **19**.
- Cumulative PC1-PC5: `17.9%, 31.9%, 44.1%, 52.7%, 57.6%`.
- PC1-PC10: `17.9%, 14.0%, 12.2%, 8.6%, 4.9%, 4.3%, 3.7%, 3.6%, 3.3%, 2.9%`.
- Elbow first differences (PC1-PC6 loss): `4.0%, 1.8%, 3.6%, 3.7%, 0.6%, 0.6%; largest drops are 4.0%, 3.6%, and 3.7%`.

I chose the elbow (k=4) because it gives 52.7% of variance with four 
clinically coherent groups. The 95% rule gives k=19 and is too close 
to keeping all 24 columns; Task E will test the model value of k.

## PC1-PC4 loading table

| component   | top_columns                                                                              |   max_abs_loading |   n_above_0.25 |
|:------------|:-----------------------------------------------------------------------------------------|------------------:|---------------:|
| PC1         | glucose_mgdl -0.41, bmi -0.38, trig_mgdl -0.36, hdl_mgdl +0.35, hba1c_pct -0.35          |            0.4105 |              7 |
| PC2         | vitd_ngml +0.43, hb_gdl +0.43, platelets_k +0.42, ferritin_ngml +0.42, albumin_gdl +0.37 |            0.4338 |              6 |
| PC3         | creatinine_mgdl +0.47, ast_u +0.46, alt_u +0.38, potassium_mmol +0.27, wbc_k +0.27       |            0.4734 |              5 |
| PC4         | dbp_mmhg -0.59, sbp_mmhg -0.56, pulse_bpm -0.40, age_years -0.24, trig_mgdl +0.15        |            0.5852 |              3 |

Names:
- PC1: metabolic risk plus protection
- PC2: blood, vitamins and proteins
- PC3: kidney liver and electrolytes
- PC4: blood pressure and pulse
