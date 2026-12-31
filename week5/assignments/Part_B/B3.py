from pathlib import Path
import pandas as pd
import sys
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
import geolib
df=pd.read_csv(HERE/"data"/"health_indicators.csv")
cols=["gdp_pc","healthcare_access","urban_pct","median_age","cases_per_100k"]
for how in ("minmax","zscore","rank"):
 s=geolib.scale_frame(df,cols,how).gdp_pc
 print(how, s.min(), s.median(), s.max())
z=StandardScaler().fit_transform(df[cols])
ratio=PCA(n_components=2).fit(z).explained_variance_ratio_
print("PCA",ratio,"retained",sum(ratio),"missing",1-sum(ratio))
