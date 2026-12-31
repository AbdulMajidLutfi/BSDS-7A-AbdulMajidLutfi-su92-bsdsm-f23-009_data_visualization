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

district=pd.read_csv(DATA/"district_health.csv")
feats=geolib.read_geojson(DATA/"districts.geojson")
known=set(district.code)
joined=sum(f["code"] in known for f in feats)
failures=len(feats)-joined
district=district[district.code.isin([f["code"] for f in feats])]
district["rate"]=district.cases/district.population*100000
edges=geolib.breaks(district.rate,"natural",5)

fig,(axmap,axbar)=plt.subplots(1,2,figsize=(12,5),
                               gridspec_kw={"width_ratios":[1.45,1]})
geolib.choropleth(axmap,feats,dict(zip(district.code,district.rate)),
                  "natural",5,legend_title="Cases per 100,000 residents")
geolib.outlines(axmap,feats,projection="equal_area",color="#FFFFFF",lw=.45)
axmap.set_title("District outbreak rate",loc="left")

ranked=district.sort_values("cases",ascending=True)
axbar.barh(ranked.district,ranked.cases,color=vizlib.PALETTE["series"][0])
axbar.set_xlabel("Confirmed cases (count)")
axbar.set_title("Count context (not a risk ranking)",loc="left")

pooled=district.cases.sum()/district.population.sum()*100000
top_rate=district.sort_values("rate",ascending=False).head(3)
top_count=district.sort_values("cases",ascending=False).head(3)
caption=(f"n=24 districts; join failures={failures}; pooled rate={pooled:.1f}/100k. "
         f"Top rate: {', '.join(top_rate.code)}. Top count: {', '.join(top_count.code)}.")
axmap.text(.01,-.12,caption,transform=axmap.transAxes,fontsize=7)
axmap.text(.01,-.18,"Units: districts. Source: synthetic district_health.csv "
                     "(CDB601220), 2026 extraction. Projection: Lambert cylindrical equal-area.",
          transform=axmap.transAxes,fontsize=7)
axmap.text(.01,-.24,f"Natural-break edges: "
          +", ".join(f"{x:.2f}" for x in edges),
          transform=axmap.transAxes,fontsize=7)
vizlib.save_fig(fig,OUT/"partD_choropleth.png",
                note="Boundary source: synthetic districts.geojson. Suppression: none; all 24 units published.")
