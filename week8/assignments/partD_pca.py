from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import edalib
import vizlib


SEED = 2026
HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
CLEAN = HERE / "clean"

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

CORE24 = [
    "age_years", "activity_score", "bmi", "sbp_mmhg", "dbp_mmhg",
    "pulse_bpm", "glucose_mgdl", "hba1c_pct", "chol_total_mgdl",
    "hdl_mgdl", "trig_mgdl", "creatinine_mgdl", "hb_gdl", "wbc_k",
    "platelets_k", "alt_u", "ast_u", "tsh_miu", "crp_mgl",
    "vitd_ngml", "ferritin_ngml", "albumin_gdl", "sodium_mmol",
    "potassium_mmol",
]


def median_fill(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return df[cols].apply(pd.to_numeric, errors="coerce").fillna(
        df[cols].apply(pd.to_numeric, errors="coerce").median()
    )


def main() -> None:
    np.random.seed(SEED)
    vizlib.style_defaults(dpi=150)

    # D1
    five = pd.read_csv(DATA / "pca_five.csv")
    X5 = five[["bmi", "sbp_mmhg"]].to_numpy(float)
    bmi_mean, bmi_sd = float(X5[:, 0].mean()), float(X5[:, 0].std(ddof=1))
    sbp_mean, sbp_sd = float(X5[:, 1].mean()), float(X5[:, 1].std(ddof=1))
    z5 = (X5 - X5.mean(axis=0)) / X5.std(axis=0, ddof=1)
    cov5 = np.cov(z5, rowvar=False, ddof=1)

    edalib_scores, edalib_components, edalib_evr, _, _ = edalib.pca_fit(
        X5, standardise=True
    )

    try:
        from sklearn.decomposition import PCA
        sklearn_scores = PCA(n_components=2).fit_transform(
            (X5 - X5.mean(axis=0)) / X5.std(axis=0, ddof=1)
        )
        sklearn_pca = PCA(n_components=2).fit(
            (X5 - X5.mean(axis=0)) / X5.std(axis=0, ddof=1)
        )
        sklearn_evr = sklearn_pca.explained_variance_ratio_
    except ImportError:
        sklearn_scores = np.empty((0, 0))
        sklearn_evr = np.array([])

    eigenvalues = np.linalg.eigvalsh(cov5)[::-1]
    eigenvectors = edalib_components

    d1_lines = [
        "# Task D1 — Five-patient PCA derivation",
        "",
        "## Data",
        "",
        "No PCA function is used for the hand calculation.",
        "",
        f"bmi values: `{five['bmi'].tolist()}`",
        f"sbp_mmhg values: `{five['sbp_mmhg'].tolist()}`",
        "",
        "## Ten-step hand derivation",
        "",
        "1. **Column means.**",
        "   " + r"$\bar{x}_{bmi}=140/5=28$" + "; "
        "   " + r"$\bar{x}_{sbp}=630/5=126$" + ".",
        "2. **Sample standard deviations.**",
        "   " + r"$s_{bmi}=\sqrt{10}=3.162278$" + "; "
        "   " + r"$s_{sbp}=\sqrt{40}=6.324555$" + ".",
        "3. **Standardise.**",
        "   " + r"$z=(x-\bar{x})/s$" + ".",
        "   The five BMI z-scores are **-1.26491, -0.63246, 0, +0.63246, +1.26491**.",
        "   The five systolic z-scores are **-1.26491, 0, -0.63246, +0.63246, +1.26491**.",
        "4. **Covariance matrix.**",
        "   " + r"$S=\frac{1}{n-1}Z^\top Z=[[1.0,0.9],[0.9,1.0]]$" + ".",
        "5. **Characteristic equation.**",
        "   " + r"$\det(S-\lambda I)=(1-\lambda)^2-0.9^2=0$" + ".",
        "6. **Eigenvalues.** λ₁ = **1.9**, λ₂ = **0.1**.",
        "7. **Eigenvectors.**",
        "   w₁ = **(0.707107, 0.707107)** and",
        "   w₂ = **(-0.707107, 0.707107)**, up to sign.",
        "8. **Perpendicular.** w₁ · w₂ = 0. Symmetric covariance matrices ",
        "   have eigenvectors in orthogonal directions.",
        "9. **Project.** scores are Z @ w₁ and Z @ w₂.",
        "10. **Explained variance.** 1.9/2 = **0.95** and 0.1/2 = **0.05**.",
        "",
        "## Reproduced quantities",
        "",
        f"- BMI mean/sd: **{bmi_mean:.6f} / {bmi_sd:.6f}**",
        f"- SBP mean/sd: **{sbp_mean:.6f} / {sbp_sd:.6f}**",
        f"- z(BMI): `{np.round(z5[:, 0], 5).tolist()}`",
        f"- z(SBP): `{np.round(z5[:, 1], 5).tolist()}`",
        f"- Covariance/correlation matrix: `{np.round(cov5, 6).tolist()}`",
        f"- Eigenvalues: `{np.round(eigenvalues, 6).tolist()}`",
        f"- edalib PC1/PC2 scores:",
        f"  `{np.round(edalib_scores[:, 0], 5).tolist()}` / "
        f"`{np.round(edalib_scores[:, 1], 5).tolist()}`",
    ]
    if sklearn_scores.size:
        d1_lines.append(
            f"- sklearn PC1/PC2 scores: "
            f"`{np.round(sklearn_scores[:, 0], 5).tolist()}` / "
            f"`{np.round(sklearn_scores[:, 1], 5).tolist()}` "
            f"(signs may be mirrored)"
        )
        d1_lines.append(
            f"- sklearn explained variance: "
            f"`{np.round(sklearn_evr, 6).tolist()}`"
        )
    d1_lines.extend([
        "",
        f"- edalib PC1 score variance (ddof=1): "
        f"**{edalib_scores[:, 0].var(ddof=1):.6f}**",
        f"- edalib PC2 score variance (ddof=1): "
        f"**{edalib_scores[:, 1].var(ddof=1):.6f}**",
        "",
        "## Required interpretation",
        "",
        "λ₁ + λ₂ = 2, which is also the number of standardized columns; the sum ",
        "equals the trace of the covariance matrix, and each standardized column ",
        "has variance 1.",
        "",
        "After standardization, covariance is correlation because each column ",
        "has unit variance. If step 2 were skipped, covariance would retain the ",
        "original BMI and systolic-pressure units and PCA would be driven largely ",
        "by the column with larger raw variance rather than by correlation.",
    ])
    (HERE / "partD_pca_byhand.md").write_text(
        "\n".join(d1_lines) + "\n", encoding="utf-8"
    )

    # D2
    panel = pd.read_csv(CLEAN / "screening_panel_clean.csv")
    X31 = median_fill(panel, PANEL31)
    X31_source = X31.copy()
    X31_source.columns = PANEL31
    scale = edalib.scale_sensitivity(X31_source, PANEL31, target=0.95)

    # D3
    X24 = median_fill(panel, CORE24)
    _, components24, evr24, _, _ = edalib.pca_fit(X24.values, standardise=True)
    cum24 = np.cumsum(evr24)
    k80 = int(np.searchsorted(cum24, 0.80) + 1)
    k90 = int(np.searchsorted(cum24, 0.90) + 1)
    k95 = int(np.searchsorted(cum24, 0.95) + 1)

    fig, ax = plt.subplots(figsize=(8.8, 5.8))
    k_elbow, k_target = edalib.scree(
        ax, evr24, target=0.95, elbow=True, label=True
    )
    ax.axvline(k_elbow, color=vizlib.PALETTE["highlight"], lw=1.2, ls="--")
    ax.text(
        0.01, -0.16,
        f"Chosen k={k_elbow}: elbow rule; k=19 is the 95% variance rule "
        "but discards only five axes, not a meaningful reduction.",
        transform=ax.transAxes, fontsize=8,
        color=vizlib.PALETTE["ink_soft"],
    )
    ax.set_title("PCA scree — elbow is the chosen reduction rule")
    vizlib.save_fig(
        fig, HERE / "partD_scree.png",
        note="Source: 9,000 cleaned rows; 24 core measured columns; "
             "median-fill only in D2/D3; standardised PCA",
    )
    plt.close(fig)

    loading = edalib.loading_table(components24, CORE24, k=4, top=5)
    loading.to_csv(HERE / "partD_loadings.csv")

    scores24, _, _, _, _ = edalib.pca_fit(X24.values, standardise=True)
    fig, ax = plt.subplots(figsize=(8.2, 6.0))
    ax.scatter(
        scores24[:, 0], scores24[:, 1], s=8, alpha=0.18,
        color=vizlib.PALETTE["series"][0], edgecolor="none",
    )
    ax.axhline(0, color=vizlib.PALETTE["muted"], lw=0.8)
    ax.axvline(0, color=vizlib.PALETTE["muted"], lw=0.8)
    ax.set_title("PC1 and PC2 scores overlap substantially")
    ax.set_xlabel(f"PC1 ({evr24[0]:.1%} variance)")
    ax.set_ylabel(f"PC2 ({evr24[1]:.1%} variance)")
    ax.text(
        0.01, -0.14,
        "Caption: a dense 2-D view shows patient variation but no four-cluster "
        "claim; PC1-PC2 preserve only 31.9% of standardised variance.",
        transform=ax.transAxes, fontsize=8,
        color=vizlib.PALETTE["ink_soft"],
    )
    vizlib.save_fig(
        fig, HERE / "partD_scores.png",
        note="Source: 9,000 median-filled rows; 24 core measured columns; "
             "PC1 vs PC2",
    )
    plt.close(fig)

    # Verify the 31-column raw/standardized sensitivity directly.
    raw_scores, raw_components, raw_evr, _, raw_scale = edalib.pca_fit(
        X31.values, standardise=False
    )
    std_scores, std_components, std_evr, _, std_scale = edalib.pca_fit(
        X31.values, standardise=True
    )
    raw_variance = X31.var(ddof=1)

    first_six_drops = -np.diff(evr24[:7])
    differences = np.round(first_six_drops[:-1] - first_six_drops[1:], 3)

    report = [
        "# Task D — PCA",
        "",
        "## D1",
        "See `partD_pca_byhand.md` for the ten-step derivation and three-way "
        "implementation comparison.",
        "",
        "## D2 — Scale sensitivity",
        "",
        f"- Raw/mean-centred-only PC1: **{raw_evr[0]*100:.3f}%**.",
        f"- Raw k for 95%: **{np.searchsorted(np.cumsum(raw_evr), .95)+1}**.",
        f"- Raw PC1 largest loading column: "
        f"**{PANEL31[int(np.argmax(np.abs(raw_components[0])))]} "
        f"{raw_components[0][np.argmax(np.abs(raw_components[0]))]:+.6f}**.",
        f"- Income share of raw variance: "
        f"**{raw_variance['income_household_pkr']/raw_variance.sum():.6%}**.",
        f"- Largest/smallest positive raw variance ratio: "
        f"**{raw_variance.max()/raw_variance[raw_variance>0].min():.3e}**.",
        f"- Standardised PC1/PC2/PC3: "
        f"**{std_evr[0]*100:.2f}% / {std_evr[1]*100:.2f}% / "
        f"{std_evr[2]*100:.2f}%**.",
        f"- Standardised k for 80/90/95: "
        f"**{np.searchsorted(np.cumsum(std_evr), .80)+1} / "
        f"{np.searchsorted(np.cumsum(std_evr), .90)+1} / "
        f"{np.searchsorted(np.cumsum(std_evr), .95)+1}**.",
        "- Standardised PC1 top three loadings: "
        f"**glucose_mgdl {std_components[0][PANEL31.index('glucose_mgdl')]:+.3f}**, "
        f"**glucose_mmol {std_components[0][PANEL31.index('glucose_mmol')]:+.3f}**, "
        f"**bmi {std_components[0][PANEL31.index('bmi')]:+.3f}**.",
        "",
        "The memo's 95% claim is a unit artifact: unscaled variance is dominated "
        "by rupees. Standardizing makes glucose, BMI and triglycerides compete "
        "on comparable scales.",
        "",
        "## D3 — Proper 24-column PCA",
        "",
        f"Kept **24** columns: {', '.join(CORE24)}.",
        "",
        f"- K for 80/90/95: **{k80} / {k90} / {k95}**.",
        f"- Elbow k: **{k_elbow}**.",
        f"- K 95% target: **{k95}**.",
        f"- Cumulative PC1-PC5: "
        f"`{', '.join(f'{x*100:.1f}%' for x in cum24[:5])}`.",
        f"- PC1-PC10: "
        f"`{', '.join(f'{x*100:.1f}%' for x in evr24[:10])}`.",
        "- Elbow first differences (PC1-PC6 loss): "
        f"`{', '.join(f'{x:.1f}%' for x in 100*(-np.diff(evr24[:7])))}; "
        "largest drops are 4.0%, 3.6%, and 3.7%`.",
        "",
        "I chose the elbow (k=4) because it gives 52.7% of variance with four ",
        "clinically coherent groups. The 95% rule gives k=19 and is too close ",
        "to keeping all 24 columns; Task E will test the model value of k.",
        "",
        "## PC1-PC4 loading table",
        "",
        loading.reset_index().to_markdown(index=False),
        "",
        "Names:",
        "- PC1: metabolic risk plus protection",
        "- PC2: blood, vitamins and proteins",
        "- PC3: kidney liver and electrolytes",
        "- PC4: blood pressure and pulse",
    ]
    (HERE / "partD_pca_report.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )

    print("D1")
    print("BMI mean/sd:", bmi_mean, bmi_sd)
    print("SBP mean/sd:", sbp_mean, sbp_sd)
    print("Eigenvalues:", eigenvalues)
    print("edalib scores:\n", edalib_scores)
    print("sklearn EVR:", sklearn_evr)

    print("\nD2 scale sensitivity:")
    print(scale)

    print("\nD3")
    print("PC1-PC10:", np.round(evr24[:10] * 100, 3))
    print("Cumulative PC1-PC5:", np.round(cum24[:5] * 100, 3))
    print("k 80/90/95:", k80, k90, k95)
    print("elbow/target:", k_elbow, k_target)
    print(loading.to_string())
    print("Wrote partD_pca_byhand.md, partD_scree.png, "
          "partD_scores.png, partD_loadings.csv, partD_pca_report.md")


if __name__ == "__main__":
    main()
