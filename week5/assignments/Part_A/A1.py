from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import vizlib

vizlib.style_defaults()
df = pd.read_csv(HERE / "data" / "health_indicators.csv")
fig, (published, redesign) = plt.subplots(1, 2, figsize=(12, 5))

published.scatter(df.gdp_pc, df.healthcare_access, s=df.pop_m**2,
                  alpha=.65, color=vizlib.PALETTE["series"][0],
                  edgecolor="white")
published.set_xscale("log")
published.set_xlabel("GDP per capita (USD/person/year, log)")
published.set_ylabel("Healthcare access (0-100)")
published.set_title("Published: population area is squared", loc="left")

area = 900 * df.pop_m / df.pop_m.max()
redesign.scatter(df.gdp_pc, df.healthcare_access, s=area,
                 alpha=.65, color=vizlib.PALETTE["series"][0],
                 edgecolor="white")
redesign.set_xscale("log")
redesign.set_xlabel("GDP per capita (USD/person/year, log)")
redesign.set_ylabel("Healthcare access (0-100)")
redesign.set_title("Redesign: bubble area is population", loc="left")

OUT = HERE / "outputs" / "Part_A"
OUT.mkdir(parents=True, exist_ok=True)
vizlib.save_fig(fig, OUT / "A1.png",
                note="Source: synthetic health_indicators.csv (n=60); largest/smallest area ratio=589.")
