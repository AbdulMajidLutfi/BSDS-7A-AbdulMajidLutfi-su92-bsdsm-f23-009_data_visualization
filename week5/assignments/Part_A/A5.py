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
df = pd.read_csv(HERE / "data" / "case05_flat_rates.csv")
df["rate"] = df.cases / df.population * 100000
feats = geolib.read_geojson(HERE / "data" / "districts.geojson")
values = dict(zip(df.code, df.rate))
fig, (published, redesign) = plt.subplots(1, 2, figsize=(12, 5))
geolib.choropleth(published, feats, values, "quantile", 5,
                  legend_title="Cases/100k; quantile")
geolib.choropleth(redesign, feats, values, "natural", 5,
                  legend_title="Cases/100k; natural breaks")
published.set_title("Published: invented quantile gradient", loc="left")
redesign.set_title("Redesign: natural-break classes", loc="left")

OUT = HERE / "outputs" / "Part_A"
OUT.mkdir(parents=True, exist_ok=True)
vizlib.save_fig(fig, OUT / "A5.png",
                note=f"Source: synthetic case05_flat_rates.csv; range={df.rate.min():.2f}-{df.rate.max():.2f}.")
