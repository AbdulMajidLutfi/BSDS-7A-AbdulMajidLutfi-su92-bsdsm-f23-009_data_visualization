from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
DATA = HERE/"data"
OUT = HERE/"outputs"/"Part_C"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0,str(HERE))
import geolib
import vizlib

crime=pd.read_csv(DATA/"county_crime.csv")
feats_all=geolib.read_geojson(DATA/"districts.geojson")
feats=[f for f in feats_all if f["code"] in set(crime.code)]
crime["rate"]=crime.crimes_reported/crime.population*100000
vizlib.style_defaults()

fig,(ax1,ax2)=plt.subplots(1,2,figsize=(12,5))
geolib.choropleth(ax1,feats,dict(zip(crime.code,crime.crimes_reported)),
                  "natural",5,legend_title="Crimes reported (count)")
geolib.choropleth(ax2,feats,dict(zip(crime.code,crime.rate)),
                  "natural",5,legend_title="Crimes per 100,000 residents")
ax1.set_title("Map A - crimes reported",loc="left")
ax2.set_title("Map B - normalized crime rate",loc="left")
vizlib.save_fig(fig,OUT/"partC_maps.png",
                note="Source: synthetic county_crime.csv (20 counties); D21-D24 omitted, join failures=4.")

print("Map A top count:",crime.sort_values("crimes_reported",ascending=False).head(3).county.tolist())
print("Map B top rate:",crime.sort_values("rate",ascending=False).head(3).county.tolist())
print("Correlation reported/population:",
      round(crime.crimes_reported.corr(crime.population),3))
