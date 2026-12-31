from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import geolib
import vizlib

DATA = HERE / "Part_F"
OUT = HERE / "outputs" / "Part_F"
OUT.mkdir(parents=True, exist_ok=True)
vizlib.style_defaults()

# The same 2023 denominator and count are joined by ISO-3 country code.
co2 = pd.read_csv(DATA / "owid_co2.csv")
population = pd.read_csv(DATA / "owid_population.csv")
co2_2023 = co2[co2["Year"] == 2023][["Code", "Annual CO₂ emissions"]].copy()
pop_2023 = population[population["Year"] == 2023][["Code", "Population"]].copy()
co2_2023 = co2_2023.rename(columns={"Annual CO₂ emissions": "co2_tonnes"})

joined = co2_2023.merge(pop_2023, on="Code", how="inner")
joined = joined[
    joined["Code"].notna()
    & joined["co2_tonnes"].notna()
    & joined["Population"].notna()
    & (joined["Population"] > 0)
].copy()
joined["co2_tonnes_per_100k"] = (
    joined["co2_tonnes"] / joined["Population"] * 100_000
)

with open(DATA / "naturalearth.geojson", "r", encoding="utf-8") as fh:
    collection = json.load(fh)

feats = []
for feature in collection["features"]:
    props = feature["properties"]
    code = props.get("ADM0_A3") or props.get("ISO_A3")
    name = props.get("NAME_LONG") or props.get("NAME") or code
    geometry = feature["geometry"]
    polygons = (
        geometry["coordinates"]
        if geometry["type"] == "MultiPolygon"
        else [geometry["coordinates"]]
    )
    for polygon in polygons:
        ring = [tuple(point) for point in polygon[0]]
        if ring and ring[0] == ring[-1]:
            ring = ring[:-1]
        feats.append({"code": code, "name": name, "ring": ring})

known_codes = set(joined["Code"])
matched_codes = set(
    feat["code"] for feat in feats if feat["code"] in known_codes
)
join_failures = len(set(feats[i]["code"] for i in range(len(feats))
                      if feats[i]["code"] not in known_codes))

values = dict(zip(joined["Code"], joined["co2_tonnes_per_100k"]))
matched_feats = [feat for feat in feats if feat["code"] in known_codes]

fig, ax = plt.subplots(figsize=(12, 6))
edges = geolib.choropleth(
    ax,
    matched_feats,
    values,
    scheme="natural",
    k=5,
    cmap="YlOrRd",
    projection="equal_area",
    legend_title="CO₂ tonnes per 100,000 people",
)

ax.set_title(
    "Annual CO₂ emissions per 100,000 people — 2023",
    loc="left",
)
top = joined.sort_values("co2_tonnes_per_100k", ascending=False).head(5)
bottom = joined.sort_values("co2_tonnes_per_100k").head(5)

caption = (
    f"n={len(matched_codes)} countries; join failures={join_failures}. "
    f"Highest rates: {', '.join(top['Code'].tolist())}. "
    f"Natural breaks: {', '.join(f'{edge:.1f}' for edge in edges)}."
)
ax.text(
    0.01,
    -0.10,
    caption,
    transform=ax.transAxes,
    fontsize=8,
)
ax.text(
    0.01,
    -0.16,
    "Projection: Lambert cylindrical equal-area (shared reference latitude). "
    "Boundaries: Natural Earth 1:110m admin-0 countries.",
    transform=ax.transAxes,
    fontsize=8,
)
ax.text(
    0.01,
    -0.22,
    "No suppression. Raw tonnes, without population adjustment, would emphasize "
    "large-population emitters rather than per-person emission intensity.",
    transform=ax.transAxes,
    fontsize=8,
)

vizlib.save_fig(
    fig,
    OUT / "partF_map.png",
    note="Sources: OWID CO₂ and population data (2023), downloaded 2026-12-17; "
         "Natural Earth 1:110m admin-0 boundaries, downloaded 2026-12-17.",
)

joined.to_csv(DATA / "owid_2023_joined.csv", index=False)

print("Matched countries:", len(matched_codes))
print("Join failures:", join_failures)
print("Natural breaks:", [round(float(edge), 2) for edge in edges])
print("Top five by rate:", top[["Code", "co2_tonnes_per_100k"]].to_dict("records"))
print("Bottom five by rate:", bottom[["Code", "co2_tonnes_per_100k"]].to_dict("records"))
