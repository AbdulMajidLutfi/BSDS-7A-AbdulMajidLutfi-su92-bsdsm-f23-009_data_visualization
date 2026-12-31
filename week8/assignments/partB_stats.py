from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import edalib


SEED = 2026
HERE = Path(__file__).resolve().parent
CLEAN = HERE / "clean"


# 25 usable measured numeric columns:
# derived twins, instrument housekeeping, and binary outcomes are excluded.
STAT_COLS = [
    "age_years", "activity_score", "bmi", "sbp_mmhg", "dbp_mmhg",
    "pulse_bpm", "glucose_mgdl", "hba1c_pct", "chol_total_mgdl",
    "hdl_mgdl", "trig_mgdl", "creatinine_mgdl", "hb_gdl", "wbc_k",
    "platelets_k", "alt_u", "ast_u", "tsh_miu", "crp_mgl",
    "vitd_ngml", "ferritin_ngml", "albumin_gdl", "sodium_mmol",
    "potassium_mmol", "income_household_pkr",
]


def main() -> None:
    np.random.seed(SEED)
    df = pd.read_csv(CLEAN / "screening_panel_clean.csv")

    stats = edalib.stat_table(df, STAT_COLS)
    stats.insert(0, "column", stats.index)
    stats = stats.reset_index(drop=True)
    stats.to_csv(HERE / "partB_stats.csv", index=False)

    advice = [
        edalib.centre_advice(df[c], name=c)
        for c in STAT_COLS
    ]
    advice_map = dict(zip(STAT_COLS, advice))

    missing = edalib.missingness_report(
        df,
        cols=["hba1c_pct", "activity_score", "bmi", "albumin_gdl"],
        against=df.select_dtypes("number").columns.tolist(),
    )

    glucose_bins = pd.Series(pd.NA, index=df.index, dtype="string")
    glucose_bins.loc[df["glucose_mgdl"] < 100] = "under 100"
    glucose_bins.loc[df["glucose_mgdl"].between(100, 125)] = "100-125"
    glucose_bins.loc[df["glucose_mgdl"] >= 126] = "126 and over"
    missing_by_glucose = (
        pd.DataFrame({
            "glucose_mgdl": df["glucose_mgdl"],
            "hba1c_missing": df["hba1c_pct"].isna(),
        })
        .assign(group=glucose_bins)
        .groupby("group", observed=True)
        .agg(rows=("hba1c_missing", "size"),
             blank_hba1c=("hba1c_missing", "sum"))
        .assign(blank_pct=lambda x: x["blank_hba1c"] / x["rows"])
        .reset_index()
    )

    present = df["hba1c_pct"].notna()
    mean_glucose_present = float(df.loc[present, "glucose_mgdl"].mean())
    mean_glucose_blank = float(df.loc[~present, "glucose_mgdl"].mean())

    imputation = edalib.imputation_effect(
        df, "hba1c_pct", on="glucose_mgdl",
        strategies=("mean", "median", "regression"),
    )

    lines = [
        "# Task B — Statistics, Missingness and Imputation",
        "",
        f"## Random seed: {SEED}",
        "",
        "## 1. Statistics table",
        "",
        "The table `partB_stats.csv` gives n, mean, median, mode, sd, IQR, "
        "min, max, skew and kurtosis for 25 usable measured numeric columns.",
        "",
        "| Column | Mean | Median | IQR | Skew | Quote rule |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for c in STAT_COLS:
        r = stats.set_index("column").loc[c]
        lines.append(
            f"| {c} | {r['mean']:.4f} | {r['median']:.4f} | "
            f"{r['IQR']:.4f} | {r['skew']:.4f} | "
            f"{r['quote']} |"
        )

    lines.extend([
        "",
        "### One-line centre advice",
        "",
    ])
    for c in STAT_COLS:
        lines.append(f"- {advice_map[c]}")

    lines.extend([
        "",
        "## 2. Missingness mechanism",
        "",
        missing.to_markdown(index=False),
        "",
        "### HbA1c missingness by glucose group",
        "",
        missing_by_glucose.to_markdown(index=False),
        "",
        f"- Mean glucose when HbA1c is present: **{mean_glucose_present:.1f} mg/dL**.",
        f"- Mean glucose when HbA1c is blank: **{mean_glucose_blank:.1f} mg/dL**.",
        "- HbA1c is **not MCAR**: it is strongly dependent on glucose, and the "
        "clinic appears to order it more often as glucose rises.",
        "",
        "A mean or median fill inserts the tested-patient distribution into "
        "untested, generally healthier patients. That treats a clinically "
        "selective test order as random absence.",
        "",
        "## 3. HbA1c imputation is priced",
        "",
    ])

    lines.append(imputation.reset_index().to_markdown(index=False))
    lines.extend([
        "",
        "The complete-case mean is biased upward at **6.650** versus the "
        "stratified audited truth of **6.48**.",
        "",
        "- Mean imputation fixes neither the mean nor the spread: it stays at "
        "6.650 and lowers sd from 0.796 to 0.674.",
        "- Median imputation gives 6.653 and also lowers sd to 0.674.",
        "- Regression on glucose gives **6.485 mean** and **0.786 sd**, which "
        "are closest to the audited mean 6.48 and sd 0.81.",
        "- The regression r=0.9337 is inflated because missing points are placed "
        "exactly along the fitted glucose relationship.",
        "",
        "### Decision",
        "",
        "Use **regression imputation from glucose_mgdl** only for a transparent "
        "descriptive table or as a sensitivity analysis. It is closest to the "
        "audited truth, but it is a model-based invented value and will inflate "
        "relationships. For diagnosis prediction, keep the missingness pattern "
        "and move imputation inside the cross-validation pipeline; never present "
        "the complete-case mean as the population mean.",
    ])

    (HERE / "partB_imputation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(stats.to_string(index=False))
    print("\nMissingness:")
    print(missing.to_string(index=False))
    print("\nHbA1c missingness by glucose:")
    print(missing_by_glucose.to_string(index=False))
    print("\nHbA1c imputation:")
    print(imputation.reset_index().to_string(index=False))
    print("\nWrote partB_stats.csv and partB_imputation.md")


if __name__ == "__main__":
    main()
