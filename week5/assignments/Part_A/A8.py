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
df = pd.read_csv(HERE / "data" / "district_health.csv")
df["rate"] = df.cases / df.population * 100000
feats = geolib.read_geojson(HERE / "data" / "districts.geojson")
top = df.sort_values("population", ascending=False).head(5)
land_share = top.area_km2.sum() / df.area_km2.sum()
population_share = top.population.sum() / df.population.sum()

fig, (map_ax, bar_ax) = plt.subplots(1, 2, figsize=(12, 5))
geolib.choropleth(map_ax, feats, dict(zip(df.code, df.rate)), "natural", 5,
                  legend_title="Cases/100k")
map_ax.set_title("Published: choropleth", loc="left")
bar_ax.barh(top.district.iloc[::-1], top.population.iloc[::-1]/1e6,
            color=vizlib.PALETTE["series"][0])
bar_ax.set_xlabel("Population (millions)")
bar_ax.set_title("Redesign: five largest districts", loc="left")

OUT = HERE / "outputs" / "Part_A"
OUT.mkdir(parents=True, exist_ok=True)
vizlib.save_fig(fig, OUT / "A8.png",
                note=f"Five largest: {population_share:.1%} population; {land_share:.1%} land.")
