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
df = pd.read_csv(HERE / "data" / "region_profiles.csv")
indicators = df.indicator.tolist()
a = df.region_a.to_numpy()
b = df.region_b.to_numpy()
angles = np.linspace(0, 2*np.pi, len(indicators), endpoint=False)

fig = plt.figure(figsize=(12, 5))
grid = fig.add_gridspec(1, 2)
radar = fig.add_subplot(grid[0, 0], projection="polar")
bars = fig.add_subplot(grid[0, 1])
aa = np.r_[a, a[0]]
bb = np.r_[b, b[0]]
theta = np.r_[angles, angles[0]]
radar.plot(theta, aa, color=vizlib.PALETTE["series"][0])
radar.fill(theta, aa, color=vizlib.PALETTE["series"][0], alpha=.25)
radar.plot(theta, bb, color=vizlib.PALETTE["series"][1])
radar.fill(theta, bb, color=vizlib.PALETTE["series"][1], alpha=.18)
radar.set_thetagrids(np.degrees(angles), indicators)
radar.set_title("Published: radar enclosed area", loc="left")

bars.barh(indicators[::-1], a[::-1], color=vizlib.PALETTE["series"][0], label="Region A")
bars.barh(indicators[::-1], b[::-1], height=.38,
          color=vizlib.PALETTE["series"][1], label="Region B")
bars.set_xlim(0, 100)
bars.set_xlabel("Rating (0-100)")
bars.legend()
bars.set_title("Redesign: direct paired comparison", loc="left")

OUT = HERE / "outputs" / "Part_A"
OUT.mkdir(parents=True, exist_ok=True)
vizlib.save_fig(fig, OUT / "A9.png",
                note="Source: synthetic region_profiles.csv; means=62.3 and 62.0.")
