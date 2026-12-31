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
df = pd.read_csv(HERE / "data" / "health_indicators.csv")
cols = ["gdp_pc", "healthcare_access", "urban_pct", "median_age", "cases_per_100k"]
fig, (published, redesign) = plt.subplots(1, 2, figsize=(12, 5))
geolib.pcp(published, df, cols, "minmax")
geolib.pcp(redesign, df, cols, "rank")
published.set_title("Published: min-max GDP axis", loc="left")
redesign.set_title("Redesign: percentile-rank GDP axis", loc="left")
published.text(.01, -.14, "58 of 60 GDP values below 0.10 after min-max.",
               transform=published.transAxes, fontsize=8)

OUT = HERE / "outputs" / "Part_A"
OUT.mkdir(parents=True, exist_ok=True)
vizlib.save_fig(fig, OUT / "A3.png",
                note="Source: synthetic health_indicators.csv (n=60); median GDP=0.017 after min-max.")
