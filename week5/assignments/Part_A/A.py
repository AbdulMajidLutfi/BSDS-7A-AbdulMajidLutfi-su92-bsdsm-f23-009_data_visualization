from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.collections import PatchCollection
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
DATA = HERE / "data"
OUT = HERE / "outputs" / "Part_A"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE))
import geolib
import vizlib


def save(fig, name, note):
    vizlib.save_fig(fig, OUT / name, note=note)
    plt.close(fig)


health = pd.read_csv(DATA / "health_indicators.csv")
district = pd.read_csv(DATA / "district_health.csv")
feats = geolib.read_geojson(DATA / "districts.geojson")
five = pd.read_csv(DATA / "case05_flat_rates.csv")
small = pd.read_csv(DATA / "smallarea_cases.csv")
profiles = pd.read_csv(DATA / "region_profiles.csv")
vizlib.style_defaults()


def top3(df, value, code="code"):
    return df.sort_values(value, ascending=False).head(3)[[code, value]].copy()


# 1
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
ax1.scatter(health.gdp_pc, health.healthcare_access,
            s=health.pop_m ** 2, alpha=.65, color=vizlib.PALETTE["series"][0],
            edgecolor="white")
ax1.set_xscale("log")
ax1.set_xlabel("GDP per capita (USD/person/year, log scale)")
ax1.set_ylabel("Healthcare access (0-100)")
ax1.set_title('"Population and access are unrelated"', loc="left")

pop = health.pop_m
sizes = np.sqrt(pop / pop.min()) * 28
ax2.scatter(health.gdp_pc, health.healthcare_access, s=np.pi * sizes ** 2,
            alpha=.65, color=vizlib.PALETTE["series"][0], edgecolor="white")
ax2.set_xscale("log")
ax2.set_xlabel("GDP per capita (USD/person/year, log scale)")
ax2.set_ylabel("Healthcare access (0-100)")
ax2.set_title("Redesign: population by true area", loc="left")
for value in (pop.min(), pop.median(), pop.max()):
    ax2.scatter([], [], s=np.pi * (np.sqrt(value / pop.min()) * 28) ** 2,
                color=vizlib.PALETTE["muted"], label=f"{value:.1f} M")
ax2.legend(title="Population", loc="lower left", frameon=False)
save(fig, "A1.png", "Source: synthetic health_indicators.csv (n=60).")


# 2
district["rate"] = district.cases / district.population * 100000
count_dict = dict(zip(district.code, district.cases))
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
e = geolib.choropleth(ax1, feats, count_dict, "natural", 5,
                      legend_title="Confirmed cases (count)")
geolib.choropleth(ax2, feats, dict(zip(district.code, district.rate)),
                  "natural", 5, legend_title="Cases per 100,000 residents")
for ax in (ax1, ax2):
    ax.set_title("District outbreak", loc="left")
ax1.set_title("Published claim: raw count", loc="left")
ax2.set_title("Redesign: normalized rate", loc="left")
save(fig, "A2.png", "Source: synthetic district_health.csv; 24 districts joined to GeoJSON; failures=0.")


# 3
cols = ["gdp_pc", "healthcare_access", "urban_pct", "median_age", "cases_per_100k"]
scaled = geolib.scale_frame(health, cols, "minmax")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
geolib.pcp(ax1, health, cols, "minmax")
ax1.set_title("Published claim: GDP axis looks flat", loc="left")
rank_order = ["gdp_pc", "healthcare_access", "urban_pct", "median_age", "cases_per_100k"]
geolib.pcp(ax2, health, rank_order, "rank")
ax2.set_title("Redesign: percentile-rank scaling", loc="left")
for ax in (ax1, ax2):
    ax.text(.01, -.14, "Axes min-max scaled" if ax is ax1 else "Axes percentile-ranked",
            transform=ax.transAxes, fontsize=8)
save(fig, "A3.png", "Source: synthetic health_indicators.csv (n=60).")


# 4
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
geolib.pcp(ax1, health, cols, "minmax")
ax1.set_title("Published claim: file-order PCP", loc="left")
chain = geolib.corr_chain(health, cols)
geolib.pcp(ax2, health, chain, "minmax",
           highlight=(health.region == "Andara").to_numpy())
ax2.set_title("Redesign: greedy correlation chain", loc="left")
save(fig, "A4.png", "Source: synthetic health_indicators.csv (n=60).")


# 5
five["rate"] = five.cases / five.population * 100000
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
qedges = geolib.choropleth(ax1, feats, dict(zip(five.code, five.rate)),
                           "quantile", 5, legend_title="Cases/100k; quantile")
nedges = geolib.choropleth(ax2, feats, dict(zip(five.code, five.rate)),
                           "natural", 5, legend_title="Cases/100k; natural breaks")
ax1.set_title("Published claim: five quantile classes", loc="left")
ax2.set_title("Redesign: natural breaks", loc="left")
save(fig, "A5.png",
     "Source: synthetic case05_flat_rates.csv; rate range 31.07-33.40; 24 districts.")


# 6
small["rate"] = small.cases / small.population * 100000
pooled = small.cases.sum() / small.population.sum() * 100000
ranked = small.sort_values("rate", ascending=False)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
ax1.barh(ranked.unit, ranked.rate, color=vizlib.PALETTE["muted"])
ax1.axvline(pooled, color=vizlib.PALETTE["highlight"], lw=2, label=f"Pooled {pooled:.2f}")
ax1.set_title("Published claim: small-area ranking", loc="left")
ax1.set_xlabel("Cases per 100,000")
ax1.legend()
limits = geolib.funnel_limits(small.population, pooled)
ax2.scatter(small.population, small.rate, s=32, color=vizlib.PALETTE["series"][0],
            alpha=.75, edgecolor="white")
ax2.plot(limits.population, limits.lo, color=vizlib.PALETTE["ink_soft"], lw=1)
ax2.plot(limits.population, limits.hi, color=vizlib.PALETTE["ink_soft"], lw=1)
ax2.axhline(pooled, color=vizlib.PALETTE["highlight"], lw=1.5)
ax2.set_xscale("log")
ax2.set_xlabel("Population (log scale)")
ax2.set_ylabel("Cases per 100,000")
ax2.set_title("Redesign: 95% Poisson funnel", loc="left")
save(fig, "A6.png", "Source: synthetic smallarea_cases.csv (n=40); pooled rate 8.72.")


# 7
district["rate"] = district.cases / district.population * 100000
r24 = district.income_pc_usd.corr(district.rate)
zone = district.groupby("zone").agg(cases=("cases","sum"), population=("population","sum"),
                                    income_pc_usd=("income_pc_usd","mean")).reset_index()
zone["rate"] = zone.cases / zone.population * 100000
rz = zone.income_pc_usd.corr(zone.rate)
fig, (axs) = plt.subplots(1, 2, figsize=(12, 5))
axs[0].scatter(district.income_pc_usd, district.rate, color=vizlib.PALETTE["series"][0])
axs[0].set_title(f"District scale: r={r24:.3f}", loc="left")
axs[0].set_xlabel("Income per person (USD)")
axs[0].set_ylabel("Cases per 100,000")
axs[1].scatter(zone.income_pc_usd, zone.rate, s=90,
               color=vizlib.PALETTE["series"][1])
axs[1].set_title(f"Zone scale: r={rz:.3f}", loc="left")
axs[1].set_xlabel("Mean income per person (USD)")
axs[1].set_ylabel("Cases per 100,000")
save(fig, "A7.png", "Source: synthetic district_health.csv (24 districts, 6 zones).")


# 8
pop5 = district.sort_values("population", ascending=False).head(5)
area_share = pop5.area_km2.sum() / district.area_km2.sum()
pop_share = pop5.population.sum() / district.population.sum()
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
geolib.choropleth(ax1, feats, dict(zip(district.code, district.rate)),
                  "natural", 5, legend_title="Cases/100k")
ax1.set_title("Published claim: rural map", loc="left")
top = district.sort_values("population", ascending=False).head(5)
ax2.barh(top.district.iloc[::-1], top.population.iloc[::-1] / 1e6,
         color=vizlib.PALETTE["series"][0])
ax2.set_xlabel("Population (millions)")
ax2.set_title("Redesign: sorted population context", loc="left")
save(fig, "A8.png",
     f"Source: synthetic district_health.csv; 5 largest hold {pop_share:.1%} population but {area_share:.1%} land.")


# 9
ind = profiles.indicator.tolist()
a = profiles.region_a.to_numpy(float)
b = profiles.region_b.to_numpy(float)
angles = np.linspace(0, 2*np.pi, len(ind), endpoint=False).tolist()
aa, bb = a.tolist()+a[:1].tolist(), b.tolist()+b[:1].tolist()
ang2 = angles+[angles[0]]
def polygon_area(vals, thetas):
    x=np.asarray(vals)*np.cos(thetas)
    y=np.asarray(vals)*np.sin(thetas)
    return 0.5*abs(np.dot(x,np.roll(y,1))-np.dot(y,np.roll(x,1)))
area_a = polygon_area(aa, ang2)
area_b = polygon_area(bb, ang2)
fig = plt.figure(figsize=(12, 5))
gs = fig.add_gridspec(1, 2)
ax1 = fig.add_subplot(gs[0, 0], projection="polar")
ax2 = fig.add_subplot(gs[0, 1])
ax1.plot(ang2, aa, color=vizlib.PALETTE["series"][0])
ax1.fill(ang2, aa, color=vizlib.PALETTE["series"][0], alpha=.25)
ax1.plot(ang2, bb, color=vizlib.PALETTE["series"][1])
ax1.fill(ang2, bb, color=vizlib.PALETTE["series"][1], alpha=.18)
ax1.set_thetagrids(np.degrees(angles), ind)
ax1.set_title("Published claim: radar area", loc="left")
ax2.barh(ind[::-1], a[::-1], color=vizlib.PALETTE["muted"], label="Region A")
ax2.barh(ind[::-1], b[::-1], height=.38, color=vizlib.PALETTE["highlight"], label="Region B")
ax2.set_xlim(0,100)
ax2.set_xlabel("0-100 rating")
ax2.legend()
ax2.set_title("Redesign: paired dot/bar view", loc="left")
save(fig, "A9.png", "Source: synthetic region_profiles.csv (6 indicators on 0-100 scale).")


# Nine diagnosis pages in one PDF.
diagnoses = [
("1 — area vs radius",
 "A reader concludes population and healthcare access are unrelated.",
 "A second axis or a regression is absent; large bubbles dominate visually.",
 "The mark size was set to pop_m**2, which makes displayed area proportional to population squared. "
 "The largest mark is 589x the smallest while population should make area 589x only; radius scaling makes the diameter 24.3x.",
 "A9" if False else "A1"),
("2 — raw counts are population",
 "The outbreak is concentrated around the capital.",
 "Top count districts can be large populations, not necessarily high risk.",
 "The map encodes confirmed cases, a count; D17, D13 and D09 are the count top three.",
 "A2"),
("3 — min-max outlier",
 "GDP barely varies across the sample.",
 "GDP might look flat only because scaling is dominated by an extreme.",
 "The 120,219 GDP value is 9.2x the second largest; 58/60 min-max GDP values fall below 0.10.",
 "A3"),
("4 — axis order",
 "Healthcare access and case rate are unrelated.",
 "The apparent pattern may be hidden because adjacent axes show crossings more directly.",
 "The file puts healthcare_access and cases_per_100k three axes apart; correlation is -0.799.",
 "A4"),
("5 — quantile classes over narrow spread",
 "A five-level incidence gradient exists.",
 "The rate range is only 7.2% of the mean, so a gradient may be generated by classification.",
 "Quantile bins force counts into five classes even though rates run only 31.07-33.40.",
 "A5"),
("6 — small denominators",
 "U32 is a five-times national hotspot.",
 "Nine cases can fluctuate strongly at small population.",
 "U32 has 9 cases / 22,000 people = 40.9, 4.7x pooled 8.72.",
 "A6"),
("7 — areal aggregation",
 "Income and case rate are weakly related (r=-0.31).",
 "Correlations at different area scales can change after aggregation.",
 "District r=-0.308; the six-zone aggregation should not be treated as a more defensible national estimate.",
 "A7"),
("8 — land area vs population",
 "The outbreak is rural because much of the map is dark.",
 "Large districts create visual authority, but population and area are separate quantities.",
 "The five largest districts cover 12.6% of land and 59.9% of population.",
 "A8"),
("9 — radar axis order",
 "Region A encloses more area and is stronger.",
 "The six means are nearly equal.",
 "Region means are 62.3 vs 62.0 (0.33 difference); the file-order radar areas are 9,933 and 9,433.",
 "A9"),
]

with PdfPages(OUT / "partA_diagnosis.pdf") as pdf:
    for title, conclusion, decoy, mechanism, img in diagnoses:
        fig = plt.figure(figsize=(11.7, 8.3))
        gs = fig.add_gridspec(3, 2, height_ratios=[.12, 1.15, .8])
        fig.suptitle(title, fontsize=15, fontweight="bold", x=.05, ha="left")
        left = fig.add_subplot(gs[1,0])
        left.axis("off")
        left.imshow(plt.imread(OUT / f"{img}.png"))
        right = fig.add_subplot(gs[1,1])
        right.axis("off")
        right.text(.02,.95,"Conclusion\n",weight="bold",va="top",fontsize=11)
        right.text(.02,.86,conclusion,va="top",fontsize=9)
        right.text(.02,.62,"Decoy ruled out\n",weight="bold",va="top",fontsize=11)
        right.text(.02,.53,decoy,va="top",fontsize=9)
        right.text(.02,.28,"Mechanism\n",weight="bold",va="top",fontsize=11)
        right.text(.02,.18,mechanism,va="top",fontsize=9)
        fig.text(.05,.04,"Redesign is shown beside the published reconstruction. "
                 "All values come from the synthetic Week 5 data.",fontsize=8)
        fig.tight_layout(rect=[0,.06,1,.94])
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

print("Part A: 9 charts and diagnosis PDF created.")
