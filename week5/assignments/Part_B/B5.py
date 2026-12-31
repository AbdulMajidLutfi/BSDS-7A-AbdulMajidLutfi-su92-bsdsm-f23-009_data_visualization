from pathlib import Path
import pandas as pd
import sys
HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
import geolib
df=pd.read_csv(HERE/"data"/"smallarea_cases.csv")
df["rate"]=df.cases/df.population*100000
pooled=df.cases.sum()/df.population.sum()*100000
lim=geolib.funnel_limits(df.population,pooled)
checked=df.merge(lim,on="population",how="left")
outside=((checked.rate < checked.lo)|(checked.rate > checked.hi)).sum()
print("pooled",pooled,"outside",outside,"of",len(df))
