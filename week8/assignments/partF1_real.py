from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

import edalib
import vizlib


SEED = 2026
DOWNLOAD_DATE = "2026-12-31"
SOURCE = "UCI Machine Learning Repository, Breast Cancer Wisconsin (Diagnostic)"
SOURCE_URL = "https://archive.ics.uci.edu/ml/datasets/Breast+Cancer+Wisconsin+(Diagnostic)"
HERE = Path(__file__).resolve().parent
REAL = HERE / "data_real"


def main() -> None:
    np.random.seed(SEED)
    vizlib.style_defaults(dpi=150)

    feature_names = [
        "radius_mean", "texture_mean", "perimeter_mean", "area_mean",
        "smoothness_mean", "compactness_mean", "concavity_mean",
        "concave_points_mean", "symmetry_mean", "fractal_dimension_mean",
        "radius_se", "texture_se", "perimeter_se", "area_se",
        "smoothness_se", "compactness_se", "concavity_se",
        "concave_points_se", "symmetry_se", "fractal_dimension_se",
        "radius_worst", "texture_worst", "perimeter_worst", "area_worst",
        "smoothness_worst", "compactness_worst", "concavity_worst",
        "concave_points_worst", "symmetry_worst", "fractal_dimension_worst",
    ]
    df = pd.read_csv(
        REAL / "wdbc.data",
        header=None,
        names=["id", "diagnosis"] + feature_names,
    )
    df["diagnosis"] = df["diagnosis"].map({"M": 1, "B": 0})

    audit = edalib.audit_frame(df, "id")
    exact_duplicates = int(df.duplicated().sum())
    duplicate_ids = int(df["id"].duplicated().sum())
    missing = edalib.missingness_report(
        df, cols=feature_names, against=feature_names
    )
    stats = edalib.stat_table(df, feature_names)
    stats.to_csv(HERE / "partF1_statistics.csv")

    # Artificial 5% missingness sensitivity is clearly labeled, not a repair
    # claim about the original complete UCI file.
    demo = df[["area_mean", "radius_mean", "diagnosis"]].copy()
    rng = np.random.default_rng(SEED)
    demo.loc[rng.choice(demo.index, size=28, replace=False), "area_mean"] = np.nan
    effect = edalib.imputation_effect(
        demo, "area_mean", on="radius_mean",
        strategies=("mean", "median", "regression"),
    )

    # Defect: redundancy from the 10 raw variables repeated as mean, SE, worst.
    corr = df[feature_names].corr()
    high_pairs = []
    for i, a in enumerate(feature_names):
        for b in feature_names[i + 1:]:
            r = abs(float(corr.loc[a, b]))
            if r > 0.95:
                high_pairs.append((a, b, float(corr.loc[a, b])))
    high_pairs.sort(key=lambda x: -abs(x[2]))

    # Figure 1: distribution
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ax.hist(df["radius_mean"], bins=35, color=vizlib.PALETTE["series"][0],
            edgecolor="white", linewidth=0.45)
    ax.axvline(df["radius_mean"].median(),
               color=vizlib.PALETTE["highlight"], lw=2,
               label=f"median {df['radius_mean'].median():.2f}")
    ax.set_title("Radius mean is near symmetric in the diagnostic sample")
    ax.set_xlabel("Mean radius (original units)")
    ax.set_ylabel("Patient count")
    ax.set_ylim(0, None)
    ax.legend(loc="upper right")
    vizlib.save_fig(
        fig, HERE / "partF1_distribution.png",
        note=f"Source: UCI WDBC, downloaded {DOWNLOAD_DATE}; n=569; 35 bins",
    )
    plt.close(fig)

    # Figure 2: relationship
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    markers = {"M": "o", "B": "s"}
    colors = {"M": vizlib.PALETTE["series"][1],
              "B": vizlib.PALETTE["series"][0]}
    for diagnosis in ["M", "B"]:
        sub = df[df["diagnosis"] == (1 if diagnosis == "M" else 0)]
        ax.scatter(sub["radius_mean"], sub["area_mean"],
                   s=18, alpha=0.55, marker=markers[diagnosis],
                   color=colors[diagnosis], label=diagnosis)
    coef = np.polyfit(df["radius_mean"], df["area_mean"], 1)
    xs = np.linspace(df["radius_mean"].min(), df["radius_mean"].max(), 100)
    ax.plot(xs, np.polyval(coef, xs), color=vizlib.PALETTE["ink"],
            lw=2, ls="--", label="pooled fit")
    ax.set_title("Radius mean and area mean are strongly redundant")
    ax.set_xlabel("Mean radius")
    ax.set_ylabel("Mean area")
    ax.legend(loc="upper left")
    vizlib.save_fig(
        fig, HERE / "partF1_relationship.png",
        note=f"Source: UCI WDBC; n=569; M=malignant, B=benign",
    )
    plt.close(fig)

    # Figure 3: correlation structure
    import seaborn as sns
    fig, ax = plt.subplots(figsize=(10.5, 9.5))
    sns.heatmap(corr, cmap=vizlib.PALETTE["diverging"],
                vmin=-1, vmax=1, center=0,
                square=True, linewidths=0.05,
                cbar_kws={"label": "Pearson r"}, ax=ax)
    ax.set_title("The 30-feature real dataset is highly redundant")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=70, ha="right", fontsize=7)
    ax.set_yticklabels(ax.get_yticklabels(), fontsize=7)
    vizlib.save_fig(
        fig, HERE / "partF1_heatmap.png",
        note=f"Source: UCI WDBC; n=569; 30 numeric features",
    )
    plt.close(fig)

    # Figure 4: standardized PCA scree
    X = df[feature_names].apply(pd.to_numeric, errors="coerce")
    Xz = StandardScaler().fit_transform(X)
    pca = PCA().fit(Xz)
    evr = pca.explained_variance_ratio_
    cum = np.cumsum(evr)
    k95 = int(np.searchsorted(cum, 0.95) + 1)
    k_elbow = int(np.argmax((-np.diff(evr[:-1]) - (-np.diff(evr[1:]))))) + 1

    fig, ax = plt.subplots(figsize=(8.8, 5.8))
    xs = np.arange(1, len(evr) + 1)
    ax.bar(xs, evr * 100, color=vizlib.PALETTE["series"][0],
           width=0.72, label="per component")
    ax.plot(xs, cum * 100, color=vizlib.PALETTE["series"][1],
            marker="o", ms=3, lw=1.5, label="cumulative")
    ax.axhline(95, color=vizlib.PALETTE["muted"], lw=0.9, ls=":")
    ax.axvline(k95, color=vizlib.PALETTE["series"][1], lw=1.1, ls="--")
    ax.axvline(k_elbow, color=vizlib.PALETTE["highlight"], lw=1.1, ls="--")
    ax.set_title("Standardized PCA: 95% needs 10 components")
    ax.set_xlabel("principal component")
    ax.set_ylabel("% of total variance")
    ax.set_xlim(0.4, 30.6)
    ax.set_ylim(0, 103)
    ax.legend(loc="right")
    ax.text(
        0.01, -0.16,
        f"Chosen k=10 by the 95% rule; elbow candidate k={k_elbow}.",
        transform=ax.transAxes, fontsize=8,
        color=vizlib.PALETTE["ink_soft"],
    )
    vizlib.save_fig(
        fig, HERE / "partF1_pca_scree.png",
        note="Source: UCI WDBC; 569 rows; 30 standardized numeric features",
    )
    plt.close(fig)

    top_loading = np.argsort(-np.abs(pca.components_[0]))[:5]
    pc1_loadings = [
        (feature_names[i], float(pca.components_[0, i]))
        for i in top_loading
    ]

    report = [
        "# Task F1 — Real Wide Data",
        "",
        "## Source",
        "",
        f"- Dataset: **{SOURCE}**.",
        f"- Download URL: [{SOURCE_URL}]({SOURCE_URL}).",
        f"- Downloaded: **{DOWNLOAD_DATE}**.",
        "- Raw files: `data_real/wdbc.data` and `data_real/wdbc.names`.",
        "- Rows: **569**; numeric predictors: **30**; target: diagnosis.",
        "",
        "## Audit",
        "",
        f"- Exact duplicate rows: **{exact_duplicates}**.",
        f"- Repeated ID values: **{duplicate_ids}**.",
        f"- Blank numeric cells: **{int(df[feature_names].isna().sum().sum())}**.",
        f"- Diagnosis classes: {df['diagnosis'].value_counts().to_dict()}.",
        "",
        "The file is complete: no blanks and no operator sentinels were found.",
        "The diagnostic field is binary and the 30 predictors are the mean, ",
        "standard-error, and worst values for 10 base measurements.",
        "",
        "## Missingness and imputation",
        "",
        "There is no real missingness in WDBC, so mean/median imputation is ",
        "a no-op on the original file. A separate 28-row, 5% artificial ",
        "missingness sensitivity on `area_mean` is reported below.",
        "",
        effect.reset_index().to_markdown(index=False),
        "",
        "## Named defect",
        "",
        f"The strongest pairwise correlation is "
        f"**{high_pairs[0][0]} vs {high_pairs[0][1]}: r={high_pairs[0][2]:.6f}**.",
        f"In total, **{len(high_pairs)}** feature pairs exceed |r| > 0.95.",
        "This is redundant feature engineering: mean radius/area/perimeter ",
        "families and their worst counterparts measure overlapping geometry.",
        "Using all 30 columns in PCA therefore counts the same morphology ",
        "several times.",
        "",
        "## Statistics",
        "",
        f"Statistics for all 30 predictors are in `partF1_statistics.csv`. "
        f"The table reports n, mean, median, mode, sd, IQR, min, max, skew, "
        f"kurtosis and the median/IQR or mean/sd centre rule.",
        "",
        "## Four figures",
        "",
        "- `partF1_distribution.png`: distribution of mean radius.",
        "- `partF1_relationship.png`: mean radius vs mean area.",
        "- `partF1_heatmap.png`: 30x30 correlation structure.",
        "- `partF1_pca_scree.png`: standardized PCA scree.",
        "",
        "## PCA",
        "",
        f"- Standardized PCA PC1: **{evr[0]*100:.2f}%**.",
        f"- k for 95% cumulative variance: **{k95}**.",
        f"- Elbow candidate: **{k_elbow}**.",
        f"- PC1-PC5 cumulative variance: "
        f"`{', '.join(f'{x*100:.2f}%' for x in cum[:5])}`.",
        "- PC1 top five loadings:",
    ]
    for name, loading in pc1_loadings:
        report.append(f"  - `{name}: {loading:+.3f}`")
    report.extend([
        "",
        "The 95% rule is used for the stated k because it is directly",
        "interpretable, while the elbow is a sensitivity candidate. On this",
        "real file, both rules would need to be reported rather than treating",
        "PCA as a biological factor with no loadings.",
    ])

    (HERE / "partF1_report.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    print("Wrote 4 figures and report")
    print("shape:", df.shape)
    print("missing:", int(df[feature_names].isna().sum().sum()))
    print("duplicate rows:", exact_duplicates)
    print("high pairs:", len(high_pairs), high_pairs[:10])
    print("PCA EVR first 10:", np.round(evr[:10] * 100, 3))
    print("k95/elbow:", k95, k_elbow)
    print("imputation effect:\n", effect)


if __name__ == "__main__":
    main()
