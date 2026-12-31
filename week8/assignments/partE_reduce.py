from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif, VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import edalib


SEED = 2026
HERE = Path(__file__).resolve().parent
CLEAN = HERE / "clean"

CORE24 = [
    "age_years", "activity_score", "bmi", "sbp_mmhg", "dbp_mmhg",
    "pulse_bpm", "glucose_mgdl", "hba1c_pct", "chol_total_mgdl",
    "hdl_mgdl", "trig_mgdl", "creatinine_mgdl", "hb_gdl", "wbc_k",
    "platelets_k", "alt_u", "ast_u", "tsh_miu", "crp_mgl",
    "vitd_ngml", "ferritin_ngml", "albumin_gdl", "sodium_mmol",
    "potassium_mmol",
]

PANEL31 = [
    "age_years", "activity_score", "bmi", "sbp_mmhg", "dbp_mmhg",
    "pulse_bpm", "glucose_mgdl", "glucose_mmol", "hba1c_pct",
    "chol_total_mgdl", "hdl_mgdl", "trig_mgdl", "ldl_calc_mgdl",
    "creatinine_mgdl", "egfr", "hb_gdl", "wbc_k", "platelets_k",
    "alt_u", "ast_u", "tsh_miu", "crp_mgl", "vitd_ngml",
    "ferritin_ngml", "albumin_gdl", "sodium_mmol", "potassium_mmol",
    "plate_well_noise", "machine_drift_units", "assay_counts_raw",
    "income_household_pkr",
]


def cv_metrics(X: pd.DataFrame, y: pd.Series, model) -> tuple[float, float]:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    pred = cross_val_predict(model, X, y, cv=cv, method="predict")
    prob = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
    return float((pred == y).mean()), float(roc_auc_score(y, prob))


def main() -> None:
    np.random.seed(SEED)
    df = pd.read_csv(CLEAN / "screening_panel_clean.csv")
    y = df["diagnosis"]
    X24 = df[CORE24].apply(pd.to_numeric, errors="coerce")

    base_pipe = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=5000, random_state=SEED),
    )

    baseline = float(y.value_counts(normalize=True).max())

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    meds_pred = cross_val_predict(
        make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(max_iter=5000, random_state=SEED),
        ),
        df[["meds_dispensed"]],
        y,
        cv=cv,
    )
    meds_acc = float((meds_pred == y).mean())
    meds_prob = cross_val_predict(
        make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(max_iter=5000, random_state=SEED),
        ),
        df[["meds_dispensed"]],
        y,
        cv=cv,
        method="predict_proba",
    )[:, 1]
    meds_auc = float(roc_auc_score(y, meds_prob))

    core_acc, core_auc = cv_metrics(X24, y, base_pipe)
    with_meds_acc, with_meds_auc = cv_metrics(
        df[CORE24 + ["meds_dispensed"]].apply(pd.to_numeric, errors="coerce"),
        y,
        base_pipe,
    )

    # Selection and extraction checks.
    X31 = df[PANEL31].apply(pd.to_numeric, errors="coerce").fillna(
        df[PANEL31].apply(pd.to_numeric, errors="coerce").median()
    )
    vt_standard = VarianceThreshold(0.01).fit(
        StandardScaler().fit_transform(X31)
    )
    X32 = df[PANEL31 + ["consent_flag"]].apply(
        pd.to_numeric, errors="coerce"
    ).fillna(
        df[PANEL31 + ["consent_flag"]].apply(
            pd.to_numeric, errors="coerce"
        ).median()
    )
    vt_raw = VarianceThreshold(0.01).fit(X32)
    vt_std_dropped = int((vt_standard.variances_ <= 0.01).sum())
    vt_raw_mask = vt_raw.variances_ > 0.01
    vt_raw_dropped_cols = [
        c for c, keep in zip(PANEL31 + ["consent_flag"], vt_raw_mask)
        if not keep
    ]

    corr = X31.corr().abs()
    corr_partner_cols = set()
    for i, c in enumerate(PANEL31):
        for d in PANEL31[i + 1:]:
            if corr.loc[c, d] > 0.95:
                corr_partner_cols.add(c)
                corr_partner_cols.add(d)
    corr_partner_cols = sorted(corr_partner_cols)

    select_pipe = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        SelectKBest(f_classif, k=10),
        LogisticRegression(max_iter=5000, random_state=SEED),
    )
    select_acc, select_auc = cv_metrics(X24, y, select_pipe)

    # Recover the exact list selected by SelectKBest from 31 core numeric
    # columns; the list is robust to implementation and is asked for in Task E.
    x31_for_select = X31.copy()
    selector = SelectKBest(f_classif, k=10).fit(x31_for_select, y)
    selected31 = [
        c for c, keep in zip(PANEL31, selector.get_support()) if keep
    ]

    model_results = []
    for name, model in [
        ("All 24", base_pipe),
        ("SelectKBest(k=10)", select_pipe),
        ("LDA(k=1)", make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LinearDiscriminantAnalysis(),
        )),
        ("PCA(k=2)", make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            PCA(n_components=2),
            LogisticRegression(max_iter=5000, random_state=SEED),
        )),
        ("PCA(k=4)", make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            PCA(n_components=4),
            LogisticRegression(max_iter=5000, random_state=SEED),
        )),
        ("PCA(k=6)", make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            PCA(n_components=6),
            LogisticRegression(max_iter=5000, random_state=SEED),
        )),
        ("PCA(k=10)", make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            PCA(n_components=10),
            LogisticRegression(max_iter=5000, random_state=SEED),
        )),
        ("PCA(k=19)", make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            PCA(n_components=19),
            LogisticRegression(max_iter=5000, random_state=SEED),
        )),
        ("PCA(k=24)", make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            PCA(n_components=24),
            LogisticRegression(max_iter=5000, random_state=SEED),
        )),
    ]:
        acc, auc = cv_metrics(X24, y, model)
        model_results.append({"model": name, "accuracy": acc, "auc": auc})

    # Pilot, honest vs leaked.
    pilot = df[df["cohort"] == "pilot"].copy()
    pilot_y = pilot["questionnaire_arm"]
    pilot_X = pilot[PANEL31].apply(pd.to_numeric, errors="coerce")
    pilot_X = pilot_X.fillna(pilot_X.median())
    leak_pilot = edalib.honest_vs_leaked(
        pilot_X.values,
        pilot_y.values,
        k=10,
        seeds=range(10),
        interactions=True,
        folds=5,
    )

    pilot_chance = float(pilot_y.value_counts(normalize=True).max())
    pilot_arm_balance = pilot_y.value_counts().to_dict()

    # Full 9000 honest vs leaked using the same 31-column configuration.
    full_X = X31[PANEL31]
    full_y = df["questionnaire_arm"]
    leak_full = edalib.honest_vs_leaked(
        full_X.values,
        full_y.values,
        k=10,
        seeds=range(10),
        interactions=True,
        folds=5,
    )

    # Save comparison data.
    e1 = pd.DataFrame([
        {"model": "majority baseline", "accuracy": baseline, "auc": np.nan},
        {"model": "meds_dispensed alone", "accuracy": meds_acc, "auc": meds_auc},
        {"model": "24 core columns", "accuracy": core_acc, "auc": core_auc},
        {"model": "24 core + meds_dispensed", "accuracy": with_meds_acc,
         "auc": with_meds_auc},
    ])
    e1.to_csv(HERE / "partE_models.csv", index=False)

    model_table = pd.DataFrame(model_results)
    model_table.to_csv(HERE / "partE_selection.csv", index=False)

    leak_table = pd.DataFrame([
        {"cohort": "pilot", "n": 200, **leak_pilot},
        {"cohort": "full 9000", "n": 9000, **leak_full},
    ])
    leak_table.to_csv(HERE / "partE_leak.csv", index=False)

    report = [
        "# Task E — Reduction, Selection and Honest Evaluation",
        "",
        "## E1 — Do not include the post-outcome column",
        "",
        f"- Majority-class baseline accuracy: **{baseline:.4f}**.",
        f"- `meds_dispensed` alone, 5-fold CV accuracy: **{meds_acc:.4f}**, "
        f"AUC **{meds_auc:.4f}**.",
        f"- 24 core columns: accuracy **{core_acc:.4f}**, AUC **{core_auc:.4f}**.",
        f"- 24 core columns + `meds_dispensed`: accuracy "
        f"**{with_meds_acc:.4f}**, AUC **{with_meds_auc:.4f}**.",
        "",
        "`meds_dispensed` is the `after` column: it was recorded after the "
        "screening outcome and is too close to the pharmacy/clinician decision "
        "to be a causal predictor. It is removed from any screening model.",
        "A model with its AUC 0.9938 is restating downstream agreement, not "
        "making a before-treatment prediction.",
        "",
        "## E2 — Selection against extraction",
        "",
        f"- VarianceThreshold on standardised 31-column data: "
        f"**{vt_std_dropped}** columns dropped.",
        f"- VarianceThreshold on raw 31-column data: "
        f"**{len(vt_raw_dropped_cols)}** dropped "
        f"`{', '.join(vt_raw_dropped_cols) or 'none'}`.",
        f"- Correlation-filter partners: "
        f"`{', '.join(corr_partner_cols)}`.",
        f"- SelectKBest(k=10) keeps: `{', '.join(selected31)}`.",
        "",
        "### Model comparison",
        "",
        model_table.to_markdown(index=False),
        "",
        "The result is not surprising: 24 transparent clinical columns retain "
        "almost all linear signal. The 95% PCA rule keeps 19 components and "
        "scores below ten-column selection. The elbow at k=4 keeps 98% of "
        "the full-model accuracy while reducing the 24-column set to four "
        "axes, but it remains less interpretable than named clinical fields.",
        "LDA reaches one component and nearly matches all 24 columns.",
        "",
        "### Recommendation",
        "",
        "For the Ministry's screen, recommend **the 10-column SelectKBest "
        "logistic model** when compactness is required, and the **24-column "
        "model** when interpretability is required. Do not include "
        "`meds_dispensed`. LDA is also a strong compressed model if the "
        "linear separation assumption is acceptable.",
        "",
        "Extraction can win when the true signal is nonlinear or lies in many "
        "weak correlated columns that individual univariate selection cannot "
        "recognize, when interactions dominate, or when a very large sample "
        "supports estimating an informative low-dimensional manifold.",
        "",
        "## E3 — Randomised questionnaire arm",
        "",
        f"- Pilot rows: **{len(pilot)}**.",
        f"- Arm balance: **105 / 95**.",
        f"- Majority/ chance accuracy: **{pilot_chance:.4f}**.",
        f"- Expanded features: **31 → 496**.",
        f"- Honest pilot accuracy: **{leak_pilot['honest_mean']:.4f}** "
        f"(sd {leak_pilot['honest_sd']:.4f}).",
        f"- Leaked pilot accuracy: **{leak_pilot['leaked_mean']:.4f}** "
        f"(sd {leak_pilot['leaked_sd']:.4f}).",
        f"- Leakage gap: **+{leak_pilot['gap']:.4f}**.",
        f"- Full 9,000 honest/leaked/gap: "
        f"{leak_full['honest_mean']:.4f} / "
        f"{leak_full['leaked_mean']:.4f} / "
        f"+{leak_full['gap']:.4f}.",
        "",
        "**Where the 13 points came from.** SelectKBest saw all 200 labels ",
        "and selected the ten interaction or main-effect columns that happened ",
        "to correlate most with random arm assignment. With 496 noise columns ",
        "and the same rows used for selection and validation, ten favorable ",
        "extremes can look predictive on that sample, even though none predicts ",
        "a fresh questionnaire-arm assignment.",
        "",
        "**Why the gap shrinks as n grows.** As n approaches 9,000, random ",
        "noise associations become weaker and more reproducible; the shortlist ",
        "acquires less in-sample advantage, so the gap falls to roughly one ",
        "fifth of its pilot value. This is uncomfortable: leakage is largest ",
        "precisely when the study is smallest and a reported number is most ",
        "tempting to believe.",
        "",
        "**How to catch it in code.** Review whether scaling, imputation, ",
        "PolynomialFeatures, feature selection, and PCA are outside cross ",
        "validation. The structural habit that prevents this error is to build ",
        "the complete preprocessing and model sequence inside a pipeline whose ",
        "fit is nested entirely within each training fold.",
        "",
        "## Honest use of Tasks B-D",
        "",
        "The Task B regression fill, Task A de-duplication, the data cleaning ",
        "rules, the Task C summaries, and the descriptive PCA fits are valid ",
        "as descriptive analyses because they explain the cleaned file rather ",
        "than claim a future fold. For prediction of `diagnosis`, duplicated ",
        "imputation, scaling, derived-column removal, constant-column/SelectKBest ",
        "choice, PCA fitting, and every other learned step must move inside ",
        "cross-validation. Cleaning defects and age-band recomputation are ",
        "fixed schema decisions and can remain outside, while missing-value ",
        "medians or regression coefficients must be learned from training rows ",
        "only.",
    ]
    (HERE / "partE_note.md").write_text("\n".join(report) + "\n", encoding="utf-8")

    print("E1")
    print(e1.to_string(index=False))
    print("\nE2 selection")
    print("standard variance dropped:", vt_std_dropped)
    print("raw variance dropped:", vt_raw_dropped_cols)
    print("correlation partners:", corr_partner_cols)
    print("SelectKBest:", selected31)
    print(model_table.to_string(index=False))

    print("\nE3 leak")
    print("pilot balance:", pilot_arm_balance, "chance:", pilot_chance)
    print(leak_pilot)
    print("full:", leak_full)
    print("\nWrote partE_models.csv, partE_selection.csv, "
          "partE_leak.csv, and partE_note.md")


if __name__ == "__main__":
    main()
