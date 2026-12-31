from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import geolib, vizlib

vizlib.style_defaults()
df = pd.read_csv(HERE / "data" / "smallarea_cases.csv")
df["rate"] = df.cases / df.population * 100000
pooled = df.cases.sum() / df.population.sum() * 100000
ranked = df.sort_values("rate", ascending=False)
fig, (published, redesign) = plt.subplots(1, 2, figsize=(12, 5))
published.barh(ranked.unit, ranked.rate, color=vizlib.PALETTE["muted"])
published.axvline(pooled, color=vizlib.PALETTE["highlight"], lw=2)
published.set_xlabel("Cases per 100,000")
published.set_title("Published: small-area ranking", loc="left")

limits = geolib.funnel_limits(df.population, pooled)
redesign.scatter(df.population, df.rate, s=30, color=vizlib.PALETTE["series"][0],
                 edgecolor="white")
redesign.plot(limits.population, limits.lo, color=vizlib.PALETTE["ink_soft"])
redesign.plot(limits.population, limits.hi, color=vizlib.PALETTE["ink_soft"])
redesign.set_xscale("log")
redesign.set_xlabel("Population (log)")
redesign.set_ylabel("Cases per 100,000")
redesign.set_title("Redesign: 95% Poisson funnel", loc="left")

OUT = HERE / "outputs" / "Part_A"
OUT.mkdir(parents=True, exist_ok=True)
vizlib.save_fig(fig, OUT / "A6.png",
                note="Source: synthetic smallarea_cases.csv (n=40); pooled rate=8.72.")
