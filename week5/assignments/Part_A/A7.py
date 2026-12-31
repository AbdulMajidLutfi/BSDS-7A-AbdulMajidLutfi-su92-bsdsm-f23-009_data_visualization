from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import vizlib

vizlib.style_defaults()
df = pd.read_csv(HERE / "data" / "district_health.csv")
df["rate"] = df.cases / df.population * 100000
district_r = df.income_pc_usd.corr(df.rate)

zones = df.groupby("zone").agg(cases=("cases", "sum"),
                               population=("population", "sum"),
                               income=("income_pc_usd", "mean")).reset_index()
zones["rate"] = zones.cases / zones.population * 100000
zone_r = zones.income.corr(zones.rate)

fig, (district, zone) = plt.subplots(1, 2, figsize=(12, 5))
district.scatter(df.income_pc_usd, df.rate, color=vizlib.PALETTE["series"][0])
district.set_title(f"District scale: r={district_r:.3f}", loc="left")
district.set_xlabel("Income per person (USD)")
district.set_ylabel("Cases per 100,000")
zone.scatter(zones.income, zones.rate, s=90, color=vizlib.PALETTE["series"][1])
zone.set_title(f"Zone scale: r={zone_r:.3f}", loc="left")
zone.set_xlabel("Income per person (USD)")
zone.set_ylabel("Cases per 100,000")

OUT = HERE / "outputs" / "Part_A"
OUT.mkdir(parents=True, exist_ok=True)
vizlib.save_fig(fig, OUT / "A7.png",
                note="Source: synthetic district_health.csv (24 districts, 6 zones).")
