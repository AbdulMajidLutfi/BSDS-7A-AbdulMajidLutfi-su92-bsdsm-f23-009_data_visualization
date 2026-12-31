# Task C — Figure Set and Findings

## Four figures

1. **Distribution:** `partC_1.png` — CRP histogram, 50 bins, median and IQR fence interior. Supports median + IQR reporting.
2. **Relationship:** `partC_2.png` — activity vs cholesterol, pooled line plus three urbanicity fits. Supports refuting the pooled claim.
3. **Correlation structure:** `partC_3.png` — 24 core measured columns with the upper triangle masked. Derived twins and instrument/nuisance columns are excluded.
4. **Map:** `partC_4.png` — positive-screen rate by district, diagnosed people divided by screened people.

## Reversal

pooled r = +0.252 but the within-urban_rural r = -0.740 — the pooled number is measuring urban_rural.

The figure uses 8,570 complete activity/cholesterol pairs because activity_score has 430 blanks after cleaning.

## Heatmap decision

The heatmap uses cleaned but **un-imputed** HbA1c data and excludes `glucose_mmol`, `ldl_calc_mgdl`, and `egfr` as derived columns. It also excludes instrument housekeeping, income, and outcomes.

## Distribution audit

- CRP skew: 3.36
- IQR fence flags: 520
- z=3 fence flags: 161
- Both: 161; IQR only: 359; z only: 0

## Map counterfactual

- Pooled positive rate: 25.93%
- District rate range: 18.40%–35.16%
- r(diagnosed, population): +0.9766
- r(positive rate, population): -0.0592
- Count top 3: D17, D09, D24
- Rate top 3: D04, D07, D01
- Districts on both lists: 0

A count map would direct the next six clinics to D17, D09, D24 and is effectively a population map. The normalized rate map directs them to D04, D07, D01. It is the denominator I recommend, because it asks where the positive fraction is highest rather than where the largest population happens to live.

The five Jenks edges printed by the map call were:
`0.1840, 0.2164, 0.2595, 0.2780, 0.3042, 0.3516`.
