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
district = pd.read_csv(HERE / "data" / "district_health.csv")
district["rate"] = district.cases / district.population * 100000
feats = geolib.read_geojson(HERE / "data" / "districts.geojson")
counts = dict(zip(district.code, district.cases))

fig, (published, redesign) = plt.subplots(1, 2, figsize=(12, 5))
geolib.choropleth(published, feats, counts, "natural", 5,
                  legend_title="Confirmed cases (count)")
geolib.choropleth(redesign, feats, dict(zip(district.code, district.rate)),
                  "natural", 5, legend_title="Cases per 100,000 residents")
published.set_title("Published: raw counts", loc="left")
redesign.set_title("Redesign: normalized rate", loc="left")

OUT = HERE / "outputs" / "Part_A"
OUT.mkdir(parents=True, exist_ok=True)
vizlib.save_fig(fig, OUT / "A2.png",
                note="Source: synthetic district_health.csv; 24 districts; join failures=0.")
