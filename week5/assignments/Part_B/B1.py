from pathlib import Path
import pandas as pd
import numpy as np
HERE=Path(__file__).resolve().parents[1]
df=pd.read_csv(HERE/"data"/"health_indicators.csv")
lo,hi=df.pop_m.min(),df.pop_m.max()
lo_pt,hi_pt=900*lo/hi,900
print(f"diameter-range: {lo:.1f}-{hi:.1f} M; area-range: {lo_pt:.2f}-{hi_pt:.0f} pt^2")
print(f"population ratio={hi/lo:.3f}; area ratio={hi_pt/lo_pt:.3f}; diameter ratio={np.sqrt(hi_pt/lo_pt):.3f}")
