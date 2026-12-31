from pathlib import Path
import pandas as pd
HERE=Path(__file__).resolve().parents[1]
csv=HERE/"outputs"/"Part_C"/"partC_reader_results.csv"
if not csv.exists():
 print("Mean overlap unavailable: no real-reader CSV exists.")
else:
 df=pd.read_csv(csv)
 print("Mean overlap",df.overlap_count.mean())
