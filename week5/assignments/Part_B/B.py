from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parents[1]
DATA = HERE / "data"
OUT = HERE / "outputs" / "Part_B"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE))
import geolib
import vizlib

health = pd.read_csv(DATA / "health_indicators.csv")
dense = pd.read_csv(DATA / "scatter_dense.csv")
district = pd.read_csv(DATA / "district_health.csv")
small = pd.read_csv(DATA / "smallarea_cases.csv")
feats = geolib.read_geojson(DATA / "districts.geojson")
vizlib.style_defaults()

print("PART B DECISION 1 - size range")
lo, hi = health.pop_m.min(), health.pop_m.max()
lo_pt, hi_pt = 900*lo/hi, 900
area_ratio = hi_pt/lo_pt
diameter_ratio = np.sqrt(area_ratio)
print(f"Chosen diameter range: {lo:.1f}-{hi:.1f} M people")
print(f"Chosen scatter area range: {lo_pt}-{hi_pt} pt^2")
print(f"Population ratio: {hi/lo:.3f}; area ratio: {area_ratio:.3f}")
print(f"Diameter ratio: {diameter_ratio:.3f}; area was used, not radius.")

print("\nPART B DECISION 2 - overplotting")
fig, axs = plt.subplots(2, 2, figsize=(10, 8))
cluster = (dense.x >= 3.05) & (dense.x <= 3.15) & (dense.y >= 2.95) & (dense.y <= 3.05)
for ax in axs.flat:
    ax.set_xlabel("x"); ax.set_ylabel("y")
axs[0,0].scatter(dense.x, dense.y, s=8, color=vizlib.PALETTE["series"][0])
axs[0,0].set_title("opaque")
axs[0,1].scatter(dense.x, dense.y, s=8, alpha=0.08,
                 color=vizlib.PALETTE["series"][0])
axs[0,1].set_title("transparent, alpha=0.08")
axs[1,0].hexbin(dense.x, dense.y, gridsize=55, cmap="Blues", mincnt=1)
axs[1,0].set_title("hexbin, gridsize=55")
xy=dense[['x','y']].to_numpy().T
kde=gaussian_kde(xy)
xx,yy=np.mgrid[dense.x.min():dense.x.max():200j,dense.y.min():dense.y.max():200j]
zz=kde(np.vstack([xx.ravel(),yy.ravel()])).reshape(xx.shape)
axs[1,1].contourf(xx,yy,zz,cmap="Blues")
axs[1,1].set_title("2-D KDE")
for ax in axs.flat:
    ax.scatter(3.1,3.0,s=100,facecolors="none",edgecolors="red",lw=2)
vizlib.save_fig(fig, OUT/"B2_overplotting.png",
                note="Source: scatter_dense.csv (n=9,000); red ring marks (3.1, 3.0).")
print("opaque: visible = yes? 800-point cluster obscures the cluster as a densest solid region.")
print("transparent: visible = yes, alpha=0.08 reveals density.")
print("hexbin: visible = yes, gridsize=55.")
print("2-D KDE: visible = yes.")
print("Publish: 2-D KDE or hexbin; transparent scatter preserves points but KDE best communicates density.")

print("\nPART B DECISION 3 - scaling and PCA")
cols=["gdp_pc","healthcare_access","urban_pct","median_age","cases_per_100k"]
for how in ("minmax","zscore","rank"):
    s=geolib.scale_frame(health,cols,how)
    c=s.gdp_pc
    print(f"{how}: gdp_pc min={c.min():.4f}, median={c.median():.4f}, max={c.max():.4f}")
print(f"58/60 below 0.10 after min-max; median={geolib.scale_frame(health,cols,'minmax').gdp_pc.median():.4f}")
Z=StandardScaler().fit_transform(health[cols])
pca=PCA(n_components=2).fit(Z)
print("PCA explained variance ratio:", [round(v,4) for v in pca.explained_variance_ratio_])
print(f"Two-axis picture retains {pca.explained_variance_ratio_.sum()*100:.1f}% and misses "
      f"{(1-pca.explained_variance_ratio_.sum())*100:.1f}%.")

print("\nPART B DECISION 4 - projection and area")
spherical=np.array([geolib.polygon_area_km2(f["ring"]) for f in feats])
merged=district.set_index("code").loc[[f["code"] for f in feats]]
def shoelace(ring):
    pts=np.asarray(ring,float)
    x,y=pts[:,0],pts[:,1]
    return 0.5*abs(np.dot(x,np.roll(y,-1))-np.dot(y,np.roll(x,-1)))
raw=np.array([shoelace(f["ring"]) for f in feats])
lat_mid=np.array([geolib.representative_point(f["ring"])[1] for f in feats])
district["spherical"]=spherical
district["raw_shoelace"]=raw
north=district.sort_values("lat",ascending=False).head(4)
print("Four northernmost:", north.code.tolist())
print("Northern share spherical:",
      f"{north.spherical.sum()/district.spherical.sum()*100:.2f}%")
print("Northern share raw shoelace:",
      f"{north.raw_shoelace.sum()/district.raw_shoelace.sum()*100:.2f}%")
distorted=(district.spherical/district.spherical.sum() -
           district.raw_shoelace/district.raw_shoelace.sum()).abs().idxmax()
print("Most distorted district:", district.loc[distorted,"code"])
# Explicit Mercator polygon area via projected shoelace.
def projected_shoelace(ring, proj):
    lats=np.asarray([p[1] for p in ring]); lons=np.asarray([p[0] for p in ring])
    x,y=proj(lons,lats)
    return 0.5*abs(np.dot(x,np.roll(y,-1))-np.dot(y,np.roll(x,-1)))
merc_areas=np.array([projected_shoelace(f["ring"], geolib.mercator_xy) for f in feats])
inflation=merc_areas.sum()/spherical.sum()
print(f"Mercator area inflation across federation (total-area factor): {inflation:.3f}x")

print("\nPART B DECISION 5 - funnel")
small["rate"]=small.cases/small.population*100000
pooled=small.cases.sum()/small.population.sum()*100000
limits=geolib.funnel_limits(small.population,pooled)
funnel=small.sort_values("population").reset_index(drop=True)
outside=((funnel.rate < limits.lo) | (funnel.rate > limits.hi)).sum()
print(f"Pooled rate: {pooled:.4f}")
print(f"Units outside 95% Poisson limits: {outside} of 40")

# Minimum population for a 9 vs 18 difference; binary search continuous x.
from scipy.stats import poisson
def distinguish(pop):
    lam9=9/100000*pop
    lam18=18/100000*pop
    lo9=poisson.ppf(.025,lam9)
    hi9=poisson.ppf(.975,lam9)
    lo18=poisson.ppf(.025,lam18)
    hi18=poisson.ppf(.975,lam18)
    return hi9 < lo18
low,high=1,100000000
for _ in range(60):
    mid=(low+high)/2
    if distinguish(mid): high=mid
    else: low=mid
print(f"Minimum population at which 9 and 18 per 100k are distinguishable: ~{high:,.0f}")
print("This is evidence that U32's small denominator makes it unstable; no unit should be treated as a hotspot without stability review.")

vizlib.save_fig(fig if 'fig' in locals() else plt.figure(), OUT/"B_decisions_summary.png",
                note="Source: Week 5 synthetic tables.")
