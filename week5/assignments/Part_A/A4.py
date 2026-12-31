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
file_cols = ["gdp_pc", "healthcare_access", "urban_pct", "median_age", "cases_per_100k"]
chain = geolib.corr_chain(df, file_cols)
fig, (published, redesign) = plt.subplots(1, 2, figsize=(12, 5))
geolib.pcp(published, df, file_cols, "minmax")
geolib.pcp(redesign, df, chain, "minmax",
           highlight=(df.region == "Andara").to_numpy())
published.set_title("Published: file axis order", loc="left")
redesign.set_title("Redesign: absolute-correlation chain", loc="left")

OUT = HERE / "outputs" / "Part_A"
OUT.mkdir(parents=True, exist_ok=True)
vizlib.save_fig(fig, OUT / "A4.png",
                note=f"Source: synthetic health_indicators.csv; order={' -> '.join(chain)}.")
