from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parents[1]
DATA=HERE/"data"; OUT=HERE/"outputs"/"Part_D"; OUT.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(HERE))
import vizlib
import geolib
vizlib.style_defaults()
df=pd.read_csv(DATA/"health_indicators.csv")
pop=df.pop_m.to_numpy()
sizes=(900*pop.min()/pop.max(),900)
# s is area in pt^2: area is directly proportional to population.
area=sizes[1]*(pop/pop.max())

fig,ax=plt.subplots(figsize=(9,6))
regions=df.region.unique()
marker_list=["o","s","^","D","P","X"]
markers=dict(zip(regions,marker_list[:len(regions)]))
palette=[vizlib.PALETTE["series"][0],vizlib.PALETTE["series"][1],
         vizlib.PALETTE["series"][2],vizlib.PALETTE["series_4th"],
         "#8C6BB1","#7F8C8D"][:len(regions)]
colors=dict(zip(regions,palette))
for region in regions:
    m=df.region==region
    ax.scatter(df.loc[m,"gdp_pc"],df.loc[m,"healthcare_access"],
               s=area[m],marker=markers[region],color=colors[region],
               alpha=.72,edgecolor="white",linewidth=.7,label=region)
ax.set_xscale("log")
ax.set_ylim(0,100)
ax.set_xlabel("GDP per capita (USD/person/year, log scale)")
ax.set_ylabel("Healthcare access (0-100)")
ax.set_title("Population size, healthcare access and GDP",loc="left")

# Direct-label notable values; Aldonia is an outlier and is labeled, not removed.
for _,r in df.nlargest(3,"pop_m").iterrows():
    ax.annotate(r.country,(r.gdp_pc,r.healthcare_access),
                xytext=(5,5),textcoords="offset points",fontsize=8)
out=df.loc[df.gdp_pc.idxmax()]
ax.annotate(out.country,(out.gdp_pc,out.healthcare_access),
            xytext=(-55,-18),textcoords="offset points",fontsize=8,
            arrowprops=dict(arrowstyle="-",color=vizlib.PALETTE["ink_soft"]))

region_legend=ax.legend(loc="upper left",bbox_to_anchor=(1.01,1),frameon=False,
                        title="Region")
ax.add_artist(region_legend)
geolib.size_legend(ax,pop,max_pt=900,n=3,color=vizlib.PALETTE["muted"],
                   title="Population (M)",loc="lower left",
                   bbox_to_anchor=(1.01,.05),fmt="{:.1f}")
ax.text(.01,-.14,"Outlier GDP: Aldonia retained and directly labelled.",
        transform=ax.transAxes,fontsize=8)
vizlib.save_fig(fig,OUT/"partD_bubble.png",
                note="Source: synthetic health_indicators.csv (n=60); bubble area encodes population.")
