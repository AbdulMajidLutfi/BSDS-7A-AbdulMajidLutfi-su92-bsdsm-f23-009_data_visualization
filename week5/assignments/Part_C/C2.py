import csv
from pathlib import Path

import pandas as pd

HERE=Path(__file__).resolve().parents[1]
DATA=HERE/"data"
OUT=HERE/"outputs"/"Part_C"
OUT.mkdir(parents=True,exist_ok=True)

crime=pd.read_csv(DATA/"county_crime.csv")
crime["rate"]=crime.crimes_reported/crime.population*100000
count_order=crime.sort_values("crimes_reported",ascending=False).county.tolist()
rate_order=crime.sort_values("rate",ascending=False).county.tolist()

print("Map A top three by count:",", ".join(count_order[:3]))
print("Map B top three by rate:",", ".join(rate_order[:3]))

rows=[]
print("\nEnter real-reader choices only. Do not revise A after seeing B.")
while len(rows)<5:
    reader=input(f"Reader {len(rows)+1} name/identifier (or blank to stop): ").strip()
    if not reader:
        break
    print("Choose three counties from Map A only:")
    a=[input(f"A choice {i+1}: ").strip() for i in range(3)]
    print("Choose three counties from Map B only:")
    b=[input(f"B choice {i+1}: ").strip() for i in range(3)]
    overlap=len(set(a)&set(b))
    rows.append({"reader":reader,"map_A_1":a[0],"map_A_2":a[1],"map_A_3":a[2],
                 "map_B_1":b[0],"map_B_2":b[1],"map_B_3":b[2],
                 "overlap_count":overlap})
if len(rows)<5:
    print(f"Stopped with {len(rows)} real readers; no reader results have been fabricated.")
else:
    pd.DataFrame(rows).to_csv(OUT/"partC_reader_results.csv",index=False)
    mean=sum(r["overlap_count"] for r in rows)/len(rows)
    print("Mean overlap:",round(mean,3))
