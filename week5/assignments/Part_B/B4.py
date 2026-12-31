from pathlib import Path
import pandas as pd
import numpy as np
import sys
HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
import geolib
district=pd.read_csv(HERE/"data"/"district_health.csv")
feats=geolib.read_geojson(HERE/"data"/"districts.geojson")
s=np.array([geolib.polygon_area_km2(f["ring"]) for f in feats])
north=district.sort_values("lat",ascending=False).head(4)
print("Four northernmost",north.code.tolist())
print("Spherical northern share",north.area_km2.sum()/district.area_km2.sum())
