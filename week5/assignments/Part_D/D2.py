from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE=Path(__file__).resolve().parents[1]
DATA=HERE/"data"; OUT=HERE/"outputs"/"Part_D"; OUT.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(HERE))
import geolib, vizlib
vizlib.style_defaults()
df=pd.read_csv(DATA/"health_indicators.csv")
cols=["gdp_pc","healthcare_access","urban_pct","median_age","cases_per_100k"]
order=geolib.corr_chain(df,cols)
fig,ax=plt.subplots(figsize=(10,6))
geolib.pcp(ax,df,order,how="minmax",
           highlight=(df.region=="Andara").to_numpy())
ax.set_title("Health indicators: min-max scaling; greedy correlation chain",loc="left")
ax.text(.01,-.12,"Axes min-max scaled. Axis order: "
        +" -> ".join(order)+". Grey: all regions; orange: Andara.",
        transform=ax.transAxes,fontsize=8)
vizlib.save_fig(fig,OUT/"partD_pcp.png",
                note="Source: synthetic health_indicators.csv (n=60); highlighted region: Andara.")
