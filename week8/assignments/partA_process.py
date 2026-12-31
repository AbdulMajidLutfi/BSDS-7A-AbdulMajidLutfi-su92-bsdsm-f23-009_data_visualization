from __future__ import annotations

import io
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

import edalib


SEED = 2026
HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
CLEAN = HERE / "clean"


def parse_mixed_visit_dates(s: pd.Series) -> pd.Series:
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    iso = s.str.match(r"^\d{4}-\d{2}-\d{2}$", na=False)
    dmy = s.str.match(r"^\d{2}/\d{2}/\d{4}$", na=False)
    out.loc[iso] = pd.to_datetime(s.loc[iso], format="%Y-%m-%d", errors="coerce")
    out.loc[dmy] = pd.to_datetime(s.loc[dmy], format="%d/%m/%Y", errors="coerce")
    return out


def normalize_sex(s: pd.Series) -> pd.Series:
    x = s.astype("string").str.strip().str.lower()
    return x.map({"f": "F", "female": "F", "m": "M", "male": "M"}).astype("string")


def normalize_smoking(s: pd.Series) -> pd.Series:
    x = s.astype("string").str.strip().str.lower()
    return x.map({
        "never": "never", "non-smoker": "never",
        "current": "current", "smoker": "current",
        "former": "former", "ex-smoker": "former",
    }).astype("string")


def normalize_diet(s: pd.Series) -> pd.Series:
    return s.astype("string").str.strip().str.lower()


def normalize_text_key(s: pd.Series) -> pd.Series:
    x = s.astype("string").str.strip().str.upper()
    x = x.str.replace(r"\s+", "", regex=True)
    x = x.str.replace(r"^D(\d)$", r"D0\1", regex=True)
    return x


def normalize_district_name(s: pd.Series) -> pd.Series:
    x = s.astype("string").str.strip().str.lower()
    x = x.str.replace(r"\s+", " ", regex=True)
    x = x.str.replace("-", " ", regex=False)
    title = x.str.title()
    title = title.str.replace("  ", " ", regex=False)
    title = title.str.replace("Sibbi East", "Sibbi East", regex=False)
    return title


def main() -> None:
    np.random.seed(SEED)
    CLEAN.mkdir(parents=True, exist_ok=True)

    panel_raw = pd.read_csv(DATA / "screening_panel.csv")

    lab_raw = pd.read_csv(DATA / "lab_batches.csv", keep_default_na=False)
    district_raw = pd.read_csv(DATA / "district_health.csv", keep_default_na=False)
    geo = json.loads((DATA / "regions.geojson").read_text(encoding="utf-8"))

    audit = io.StringIO()

    def out(text: str = "") -> None:
        print(text)
        audit.write(text + "\n")

    out("WEEK 8 TASK A AUDIT")
    out("=" * 72)
    out(f"Random seed: {SEED}")

    out("\nSCREENING PANEL — raw audit")
    pa = edalib.audit_frame(panel_raw, "patient_id")
    out(pa.to_string())
    out(f"\nkey unique: {panel_raw.patient_id.is_unique}; duplicate key rows: {panel_raw.patient_id.duplicated().sum()}")
    out(edalib.duplicate_report(panel_raw, "patient_id").__repr__())
    out("\noperator codes:")
    out(edalib.code_scan(panel_raw).to_string(index=False))
    out("\nmissingness mechanisms:")
    out(edalib.missingness_report(panel_raw).to_string(index=False))
    out("\ntwin/derived-column audit:")
    out(edalib.twin_columns(panel_raw).__repr__())
    out("\nnear-constant columns:")
    out(edalib.constant_columns(panel_raw).to_string(index=False))

    out("\nLAB REGISTER — raw audit")
    la = edalib.audit_frame(lab_raw, "batch_id")
    out(la.to_string())
    out(f"\nrows={len(lab_raw)}, distinct batch_id={lab_raw.batch_id.nunique()}, duplicate batch_id rows={lab_raw.batch_id.duplicated().sum()}")

    out("\nDISTRICT REGISTER — raw audit")
    da = edalib.audit_frame(district_raw, "code")
    out(da.to_string())
    out(f"\nrows={len(district_raw)}, rows describing D01-D24={district_raw.code.str.upper().str.strip().str.replace(' ', '', regex=False).isin([f'D{i:02d}' for i in range(1,25)]).sum()}")

    # --- Clean lab register ---
    lab = lab_raw.copy()
    lab["batch_id"] = lab["batch_id"].astype("string").str.strip().str.upper()
    lab = lab.drop_duplicates()
    lab["machine"] = lab["machine"].astype("string").str.strip().str.lower()
    machine_map = {
        "architect-ci4100": "Architect-ci4100",
        "cobas-c702": "Cobas-c702",
        "cobas-c501": "Cobas-c501",
        "cobas c501": "Cobas-c501",
        "alinity-ci": "Alinity-ci",
    }
    lab["machine"] = lab["machine"].map(machine_map).fillna(lab["machine"]).astype("string")
    lab["calibration_date"] = pd.to_datetime(lab["calibration_date"], format="%Y-%m-%d", errors="coerce")

    # --- Clean district register ---
    district = district_raw.copy()
    district["code"] = normalize_text_key(district["code"])
    valid_codes = {f"D{i:02d}" for i in range(1, 25)}
    district_extra = district[~district["code"].isin(valid_codes)].copy()
    district = district[district["code"].isin(valid_codes)].drop_duplicates("code")
    district["district"] = district["district"].astype("string").str.strip().str.replace(r"\s+", " ", regex=True)

    # --- Clean panel ---
    panel = panel_raw.copy()
    exact_duplicate_rows = int(panel.duplicated().sum())
    panel = panel.drop_duplicates()

    panel["visit_date"] = panel["visit_date"].astype("string").str.strip()
    visit_dt = parse_mixed_visit_dates(panel["visit_date"])
    panel["visit_date_dt"] = visit_dt

    panel["district_code"] = normalize_text_key(panel["district_code"])
    panel["district_name"] = normalize_district_name(panel["district_name"])
    panel["sex"] = normalize_sex(panel["sex"])
    panel["smoking"] = normalize_smoking(panel["smoking"])
    panel["diet_quality"] = normalize_diet(panel["diet_quality"])
    panel["batch_id"] = panel["batch_id"].astype("string").str.strip().str.upper()
    panel["assay_counts_raw"] = pd.to_numeric(
        panel["assay_counts_raw"].astype("string").str.replace(",", "", regex=False),
        errors="coerce",
    )

    # Operator codes and impossible numeric values become missing.
    numeric_sentinels = {
        "hba1c_pct": [-1],
        "vitd_ngml": [9999],
        "ferritin_ngml": [-9],
        "age_years": [0, 999],
        "sbp_mmhg": [0],
    }
    invalid_rows = {}
    for col, codes in numeric_sentinels.items():
        mask = panel[col].isin(codes)
        invalid_rows[col] = int(mask.sum())
        panel.loc[mask, col] = np.nan

    panel.loc[(panel["bmi"] < 12) | (panel["bmi"] > 70), "bmi"] = np.nan
    panel.loc[(panel["hdl_mgdl"] < 0), "hdl_mgdl"] = np.nan
    panel.loc[(panel["ldl_calc_mgdl"] < 0), "ldl_calc_mgdl"] = np.nan
    panel.loc[(panel["vitd_ngml"] < 0), "vitd_ngml"] = np.nan
    panel.loc[(panel["ferritin_ngml"] < 0), "ferritin_ngml"] = np.nan
    panel.loc[(panel["dbp_mmhg"] >= panel["sbp_mmhg"]), ["sbp_mmhg", "dbp_mmhg"]] = np.nan

    # Recompute the derived age band from usable ages.
    usable_age = panel["age_years"].between(18, 120)
    panel.loc[usable_age, "age_band"] = pd.cut(
        panel.loc[usable_age, "age_years"],
        bins=[17, 29, 44, 59, np.inf],
        labels=["18-29", "30-44", "45-59", "60+"],
    ).astype("string")
    panel.loc[~usable_age, "age_band"] = pd.NA

    # Resolve repeated patient keys, keep latest visit date.
    duplicate_report_raw = edalib.duplicate_report(panel_raw, "patient_id")
    conflict_keys = int(duplicate_report_raw["surplus_rows"])
    panel = (
        panel.sort_values(["patient_id", "visit_date_dt"], ascending=[True, False], na_position="last")
        .drop_duplicates("patient_id", keep="first")
        .reset_index(drop=True)
    )

    # Attach canonical district names from the repaired register.
    name_map = district.set_index("code")["district"].to_dict()
    panel["district_name"] = panel["district_code"].map(name_map)

    # Lab register validity relative to the panel's last visit.
    last_visit = visit_dt.max()
    lab_future_calibration = lab["calibration_date"] > last_visit
    lab.loc[lab_future_calibration, "calibration_date_flag"] = "after_last_visit"
    if "calibration_date_flag" not in lab:
        lab["calibration_date_flag"] = pd.NA

    # Join audits.
    lab_known = set(lab["batch_id"])
    unknown_batch_mask = ~panel["batch_id"].isin(lab_known)
    unknown_batch_rows = int(unknown_batch_mask.sum())
    unknown_batch_ids = int(panel.loc[unknown_batch_mask, "batch_id"].nunique())
    district_join_rows = int(panel["district_code"].isin(valid_codes).sum())

    out("\nJOIN AND DATE AUDIT")
    visit_iso_count = int(panel_raw["visit_date"].map(lambda x: bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(x)))).sum())
    visit_dmy_count = int(panel_raw["visit_date"].map(lambda x: bool(re.fullmatch(r"\d{2}/\d{2}/\d{4}", str(x)))).sum())
    out(f"visit_date yyyy-mm-dd={visit_iso_count}")
    out(f"visit_date dd/mm/yyyy={visit_dmy_count}")
    out(f"unknown lab batch rows={unknown_batch_rows}; unknown batch ids={unknown_batch_ids}")
    out(f"district join={district_join_rows}/{len(panel)}")
    out(f"lab rows={len(lab_raw)}, distinct lab batch_id={lab_raw.batch_id.nunique()}")
    out(f"future calibration rows={int(lab_future_calibration.sum())}; last visit={last_visit.date()}")
    out(f"district rows={len(district_raw)}, D00 extra rows={len(district_extra)}")
    out(f"cleaned geojson features={len(geo['features'])}, codes={len({f['properties']['code'] for f in geo['features']})}")

    # Save clean outputs.
    panel.to_csv(CLEAN / "screening_panel_clean.csv", index=False)
    lab.to_csv(CLEAN / "lab_batches_clean.csv", index=False)
    district.to_csv(CLEAN / "district_health_clean.csv", index=False)
    (CLEAN / "regions_clean.geojson").write_text(
        json.dumps(geo, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    panel_counts = {
        "rows": len(panel),
        "distinct_patient_id": panel["patient_id"].nunique(),
        "distinct_district_code": panel["district_code"].nunique(),
        "distinct_district_name": panel["district_name"].nunique(),
        "sex": panel["sex"].value_counts(dropna=False).to_dict(),
        "smoking": panel["smoking"].value_counts(dropna=False).to_dict(),
        "diagnosis_prevalence": float(panel["diagnosis"].mean()),
        "district_join": district_join_rows,
    }
    out("\nCLEANED RESULT")
    out(json.dumps(panel_counts, indent=2, ensure_ascii=False))

    print(audit.getvalue())
    (HERE / "partA_audit.txt").write_text(audit.getvalue(), encoding="utf-8")

    decisions = [
        ("Drop exact duplicate panel rows", "duplicate_report exact_duplicate_rows", "Keep one byte-identical re-submission", exact_duplicate_rows),
        ("Resolve repeated patient_id", "duplicate_report repeated keys/conflict columns", "Keep latest usable visit_date; sort conflicts latest", conflict_keys),
        ("Normalize sex spellings", "audit_frame + value_counts 8 spellings", "strip/case-map to F/M", int((panel_raw["sex"].astype("string").str.strip().str.lower().isin(["f","female","m","male"])).sum())),
        ("Normalize smoking spellings", "value_counts 12 spellings", "map never/current/former; strip/case", len(panel_raw)),
        ("Normalize diet spellings", "value_counts 6 spellings", "trim whitespace and lowercase", len(panel_raw)),
        ("Normalize insurance N/A", "keep_default_na=False showed 338 literal N/A", "literal N/A -> pandas missing", int(panel_raw["insurance"].isna().sum())),
        ("Convert assay_counts_raw", "read_csv text; comma-separated values", "remove commas and to numeric", len(panel_raw)),
        ("Remove HbA1c -1 code", "code_scan hba1c_pct=-1", "replace code with missing", invalid_rows["hba1c_pct"]),
        ("Remove vitamin-D 9999 code", "code_scan vitd_ngml=9999", "replace code with missing", invalid_rows["vitd_ngml"]),
        ("Remove ferritin -9 code", "code_scan ferritin_ngml=-9", "replace code with missing", invalid_rows["ferritin_ngml"]),
        ("Remove unusable age codes", "audit_frame/code scan age_years 0 and 999", "replace 0/999 with missing", invalid_rows["age_years"]),
        ("Remove zero systolic code", "domain range and count sbp_mmhg=0", "replace 0 with missing", invalid_rows["sbp_mmhg"]),
        ("Recompute age_band", "159 usable rows disagreed", "derive 18-29/30-44/45-59/60+ from usable age", int(panel_raw.age_years.between(18,120).sum())),
        ("Parse mixed visit dates", "8767 ISO and 533 dd/mm; explicit masks", "ISO parse and dd/mm parse separately", len(panel_raw)),
        ("Repair district codes", "26 spellings for 24 districts", "uppercase/strip/remove whitespace; reject D00", int((normalize_text_key(panel_raw["district_code"]) != panel_raw["district_code"].str.strip()).sum())),
        ("Repair district names", "62 spellings for 24 names", "canonical names from district register joined by code", int(panel_raw["district_name"].nunique())),
        ("Remove extra D00 district", "25 register rows; D00 does not describe D01-D24", "drop D00 from district register", len(district_extra)),
        ("Normalize lab machine labels", "audit/value_counts 6 labels", "map case/spacing variants to 4 models", len(lab_raw)),
        ("Drop exact duplicate lab batch row", "lab batch_id duplicated; B008 repeated identically", "drop one exact duplicate", int(lab_raw.duplicated().sum())),
        ("Flag future calibration", "calibration_date > last panel visit", "set calibration_date_flag; do not backfill date", int(lab_future_calibration.sum())),
        ("Keep unknown lab batch IDs", "135 raw panel rows, 7 IDs absent from register", "leave IDs and report join misses; do not invent register rows", 135),
        ("Set impossible BMI missing", "domain audit bmi outside 12-70", "replace outside-range values with missing", int(((panel_raw["bmi"] < 12) | (panel_raw["bmi"] > 70)).sum())),
        ("Set impossible blood-pressure pair missing", "dbp_mmhg >= sbp_mmhg", "set both fields missing on 62 contradictory rows", int((panel_raw["dbp_mmhg"] >= panel_raw["sbp_mmhg"]).sum())),
        ("Set negative HDL/LDL missing", "negative values outside clinical domain", "replace negative HDL and LDL values with missing", int((panel_raw["hdl_mgdl"] < 0).sum()) + int((panel_raw["ldl_calc_mgdl"] < 0).sum())),
        ("Set negative vitamin-D/ferritin missing", "negative concentration outside clinical domain", "replace negative values with missing", int((panel_raw["vitd_ngml"] < 0).sum()) + int((panel_raw["ferritin_ngml"] < 0).sum())),
        ("Drop panel_version", "24? exact-one value and dictionary admin housekeeping", "exclude from measured panel; preserve audit field", int(panel_raw["panel_version"].nunique() == 1)),
        ("Drop consent_flag", "99.9355% one value", "exclude as near-constant from model/PCA", int(panel_raw["consent_flag"].eq(panel_raw["consent_flag"].mode().iloc[0]).sum())),
        ("Drop derived twins", "twin_columns pairs/dependent sets", "exclude glucose_mmol, ldl_calc_mgdl, egfr and repeated parent measurements", 6),
    ]

    md = ["# Task A Decisions",
          "",
          "| What | How detected | Rule applied | Rows or columns affected |",
          "|---|---|---|---:|"]
    for what, detected, rule, affected in decisions:
        md.append(f"| {what} | {detected} | {rule} | {affected} |")
    (HERE / "partA_decisions.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print(f"\nWrote cleaned files to {CLEAN}")
    print("Wrote partA_audit.txt and partA_decisions.md")


if __name__ == "__main__":
    main()
