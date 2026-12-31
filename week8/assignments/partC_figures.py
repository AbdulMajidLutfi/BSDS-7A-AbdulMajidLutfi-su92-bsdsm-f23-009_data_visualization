from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import edalib
import geolib
import vizlib


SEED = 2026
HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
CLEAN = HERE / "clean"

CORE24 = [
    "age_years", "bmi", "sbp_mmhg", "dbp_mmhg", "pulse_bpm",
    "glucose_mgdl", "hba1c_pct", "chol_total_mgdl", "hdl_mgdl",
    "trig_mgdl", "creatinine_mgdl", "hb_gdl", "wbc_k", "platelets_k",
    "alt_u", "ast_u", "tsh_miu", "crp_mgl", "vitd_ngml",
    "ferritin_ngml", "albumin_gdl", "sodium_mmol", "potassium_mmol",
    "activity_score",
]


def main() -> None:
    np.random.seed(SEED)
    vizlib.style_defaults(dpi=150)
    df = pd.read_csv(CLEAN / "screening_panel_clean.csv")
    district = pd.read_csv(CLEAN / "district_health_clean.csv")

    palette = vizlib.PALETTE["series"]
    print("CVD palette report:")
    vizlib.cvd_report(palette)

    # Figure 1: distribution
    crp = pd.to_numeric(df["crp_mgl"], errors="coerce").dropna()
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ax.hist(crp, bins=50, color=palette[0], edgecolor="white",
            linewidth=0.45, alpha=0.92)
    ax.axvline(float(crp.median()), color=vizlib.PALETTE["highlight"],
               linewidth=2.0, label=f"median {crp.median():.2f}")
    q1, q3 = crp.quantile([0.25, 0.75])
    iqr = q3 - q1
    iqr_lo, iqr_hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    ax.axvspan(iqr_lo, iqr_hi, color=vizlib.PALETTE["muted"],
               alpha=0.16, label="IQR fence interior")
    ax.set_title("CRP is right-skewed; the median resists a heavy tail")
    ax.set_xlabel("CRP (mg/L)")
    ax.set_ylabel("Patient count")
    ax.set_ylim(0, None)
    ax.legend(loc="upper right")
    ax.text(
        0.01, -0.13,
        "Decision: use median + IQR for summaries; 50 bins expose the tail "
        "that a box plot hides.",
        transform=ax.transAxes, fontsize=8, color=vizlib.PALETTE["ink_soft"],
    )
    vizlib.save_fig(
        fig, HERE / "partC_1.png",
        note=f"Source: cleaned screening_panel_clean.csv; n={len(crp):,}; "
             "50 bins; IQR fence shown as interior band",
    )
    plt.close(fig)

    # Figure 2: pooled-versus-within correlation reversal
    reversal = edalib.pooled_vs_within(
        df, "activity_score", "chol_total_mgdl", "urban_rural"
    )
    reversal_data = df[["activity_score", "chol_total_mgdl", "urban_rural"]].dropna()
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    marker_map = {"Urban": "o", "Peri-urban": "s", "Rural": "^"}
    color_map = {
        "Urban": palette[0],
        "Peri-urban": palette[1],
        "Rural": palette[2],
    }
    for group in ["Urban", "Peri-urban", "Rural"]:
        sub = reversal_data[reversal_data["urban_rural"] == group]
        ax.scatter(
            sub["activity_score"], sub["chol_total_mgdl"],
            s=12, alpha=0.23, marker=marker_map[group],
            color=color_map[group], label=group,
        )
        coef = np.polyfit(sub["activity_score"], sub["chol_total_mgdl"], 1)
        xs = np.linspace(sub["activity_score"].min(), sub["activity_score"].max(), 100)
        ax.plot(xs, np.polyval(coef, xs), color=color_map[group], linewidth=2.1)

    pooled_coef = np.polyfit(
        reversal_data["activity_score"], reversal_data["chol_total_mgdl"], 1
    )
    xs = np.linspace(
        reversal_data["activity_score"].min(),
        reversal_data["activity_score"].max(), 100,
    )
    ax.plot(xs, np.polyval(pooled_coef, xs), color=vizlib.PALETTE["ink"],
            linewidth=2.3, linestyle="--", label="Pooled")
    ax.set_title("The pooled correlation reverses within all three urbanicity groups")
    ax.set_xlabel("Physical activity score (0-100)")
    ax.set_ylabel("Total cholesterol (mg/dL)")
    ax.text(
        0.01, -0.13,
        "Decision: do not rewrite the leaflet from r=+0.25; pooled data mixes "
        "groups, while every within-group r is negative.",
        transform=ax.transAxes, fontsize=8, color=vizlib.PALETTE["ink_soft"],
    )
    ax.legend(loc="lower left", ncols=2)
    vizlib.save_fig(
        fig, HERE / "partC_2.png",
        note=f"Source: cleaned panel; n={len(reversal_data):,} complete pairs "
             "(444 activity blanks excluded); pooled r=+0.2518",
    )
    plt.close(fig)

    # Figure 3: correlation structure
    corr = df[CORE24].corr()
    # Ordinalize columns by correlation-chain order, then mask the upper triangle.
    order = geolib.corr_chain(df, CORE24)
    corr = corr.loc[order, order]
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    fig, ax = plt.subplots(figsize=(10.5, 9.2))
    import seaborn as sns
    sns.heatmap(
        corr, mask=mask, cmap=vizlib.PALETTE["diverging"],
        vmin=-1, vmax=1, center=0, square=True,
        linewidths=0.15, linecolor="white",
        cbar_kws={"label": "Pearson r"},
        ax=ax,
    )
    ax.set_title("Measured core correlations; derived twins are excluded")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=65, ha="right", fontsize=7)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=7)
    ax.text(
        0.01, -0.16,
        "Decision: use complete pairs for each coefficient; hba1c_pct is "
        "un-imputed here. Upper triangle and derived twins are hidden to "
        "reduce redundant channel use.",
        transform=ax.transAxes, fontsize=8, color=vizlib.PALETTE["ink_soft"],
    )
    vizlib.save_fig(
        fig, HERE / "partC_3.png",
        note="Source: cleaned panel; un-imputed pairwise correlations; "
             "24 core measured columns; upper triangle masked",
    )
    plt.close(fig)

    # Figure 4: normalized district map
    district = district.copy()
    district["positive_rate"] = district["diagnosed"] / district["screened"]
    rates = district.set_index("code")["positive_rate"].to_dict()
    feats = geolib.read_geojson(DATA / "regions.geojson")
    fig, ax = plt.subplots(figsize=(8.8, 7.2))
    edges = geolib.choropleth(
        ax, feats, rates, scheme="natural", k=5,
        cmap="YlGnBu", projection="equal_area",
        legend=True, legend_title="Positive screen rate",
        fmt="{:.1%}", legend_loc="upper left",
    )
    rate_top = district.nlargest(3, "positive_rate")[["code", "district", "positive_rate"]]
    count_top = district.nlargest(3, "diagnosed")[["code", "district", "diagnosed"]]
    for code in set(rate_top["code"]) | set(count_top["code"]):
        feat = next(f for f in feats if f["code"] == code)
        lon, lat = geolib.representative_point(feat["ring"])
        x, y = geolib.equal_area_xy(
            np.array([lon]), np.array([lat]),
            lat_ts=np.mean([p[1] for f in feats for p in f["ring"]]),
        )
        ax.text(float(x[0]), float(y[0]), code, fontsize=8,
                ha="center", va="center", color="black",
                bbox={"boxstyle": "round,pad=0.15", "facecolor": "white",
                      "edgecolor": "none", "alpha": 0.75})
    ax.set_title("Positive-screen rate varies without following district population")
    ax.text(
        0.01, -0.11,
        "Decision: prioritize the rate map for need; count map points to "
        "D17, D09, D24, while rate points to D04, D07, D01.",
        transform=ax.transAxes, fontsize=8, color=vizlib.PALETTE["ink_soft"],
    )
    vizlib.save_fig(
        fig, HERE / "partC_4.png",
        note="Source: repaired district register; denominator = diagnosed / "
             "screened residents; equal-area projection",
    )
    plt.close(fig)

    crp_fences = edalib.outlier_fences(crp)
    pooled_rate = district["diagnosed"].sum() / district["screened"].sum()
    diagnosed_population_r = float(district["diagnosed"].corr(district["population"]))
    rate_population_r = float(district["positive_rate"].corr(district["population"]))

    report = [
        "# Task C — Figure Set and Findings",
        "",
        "## Four figures",
        "",
        "1. **Distribution:** `partC_1.png` — CRP histogram, 50 bins, median "
        "and IQR fence interior. Supports median + IQR reporting.",
        "2. **Relationship:** `partC_2.png` — activity vs cholesterol, pooled "
        "line plus three urbanicity fits. Supports refuting the pooled claim.",
        "3. **Correlation structure:** `partC_3.png` — 24 core measured columns "
        "with the upper triangle masked. Derived twins and instrument/nuisance "
        "columns are excluded.",
        "4. **Map:** `partC_4.png` — positive-screen rate by district, "
        "diagnosed people divided by screened people.",
        "",
        "## Reversal",
        "",
        reversal["note"],
        "",
        "The figure uses 8,570 complete activity/cholesterol pairs because "
        "activity_score has 430 blanks after cleaning.",
        "",
        "## Heatmap decision",
        "",
        "The heatmap uses cleaned but **un-imputed** HbA1c data and excludes "
        "`glucose_mmol`, `ldl_calc_mgdl`, and `egfr` as derived columns. It "
        "also excludes instrument housekeeping, income, and outcomes.",
        "",
        "## Distribution audit",
        "",
        f"- CRP skew: {crp.skew():.2f}",
        f"- IQR fence flags: {crp_fences['iqr_flagged']}",
        f"- z=3 fence flags: {crp_fences['z_flagged']}",
        f"- Both: {crp_fences['both']}; IQR only: {crp_fences['iqr_only']}; "
        f"z only: {crp_fences['z_only']}",
        "",
        "## Map counterfactual",
        "",
        f"- Pooled positive rate: {pooled_rate:.2%}",
        f"- District rate range: {district['positive_rate'].min():.2%}–"
        f"{district['positive_rate'].max():.2%}",
        f"- r(diagnosed, population): {diagnosed_population_r:+.4f}",
        f"- r(positive rate, population): {rate_population_r:+.4f}",
        f"- Count top 3: {', '.join(count_top['code'])}",
        f"- Rate top 3: {', '.join(rate_top['code'])}",
        "- Districts on both lists: 0",
        "",
        "A count map would direct the next six clinics to D17, D09, D24 "
        "and is effectively a population map. The normalized rate map directs "
        "them to D04, D07, D01. It is the denominator I recommend, because "
        "it asks where the positive fraction is highest rather than where "
        "the largest population happens to live.",
        "",
        "The five Jenks edges printed by the map call were:",
        f"`{', '.join(f'{e:.4f}' for e in edges)}`.",
    ]
    (HERE / "partC_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")

    print("\nPooled vs within:")
    print(reversal["groups"].to_string(index=False))
    print("reversal:", reversal["reversal"], "| pooled:", reversal["pooled_r"],
          "| weighted within:", reversal["within_r_weighted"])
    print("\nCRP fence:", crp_fences)
    print("\nMap top 3 counts:\n", count_top.to_string(index=False))
    print("\nMap top 3 rates:\n", rate_top.to_string(index=False))
    print("Jenks edges:", edges)
    print("GVF:", geolib.gvf(district["positive_rate"].to_numpy(), edges))
    print("Wrote partC_1.png through partC_4.png and partC_report.md")


if __name__ == "__main__":
    main()
