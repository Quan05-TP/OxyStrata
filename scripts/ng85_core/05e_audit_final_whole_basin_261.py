#!/usr/bin/env python3
"""Step 4E: Final Whole-Basin Exorheic & Physical-Identity Audit (264 -> 261 lakes).

Resolves all Round-3 independent audit findings:
1. Excludes 3 remaining basins failing strict whole-basin exorheic or coordinate-identity criteria
   (bringing total audited exclusions from the initial 280-lake build to 19 -> 261 whole-basin
   exorheic freshwater lakes):
   - NEWPHY:EXT_35980f36f002 (Lake Trasimeno, Italy): documented endorheic basin with no natural
     outflow and published maximum depth ~6.3 m (vs staged 13.25 m).
   - OLDPHY:PILLA_153:15 (Blelham Tarn, UK): inherited displaced coordinate (54.237, -2.588) lying
     30.8 km from UKCEH location (54.3955, -2.978), producing a 53.9 km forcing mismatch.
   - OLDPHY:PILLA_153:24 (Champlain: Mallet's Bay, USA): semi-enclosed causeway embayment mixing
     bay-scale depth (30 m) with whole-lake surface area; excluded to maintain uniform whole-basin
     modeling units.
2. Reconciles OLDPHY:HYL_8773's legacy label from 'Little Lac Courte Oreilles' to
   'Lac Courte Oreilles', matching its exact coordinates (45.895, -91.435), HydroLAKES HYL_8773,
   20.70 km^2 surface area, and 27.5 m maximum depth.
"""
from __future__ import annotations

import json
import pathlib
import pandas as pd

ROOT = pathlib.Path(r"d:\Gemini project\nature_sod_manuscript")
DATA = ROOT / "data"
P3 = ROOT / ".v11_work" / "phase3_280"

FINAL_EXCLUDE = {
    "NEWPHY:EXT_35980f36f002": "Lake Trasimeno, Italy — documented endorheic basin with no natural outflow and published max depth ~6.3 m vs staged 13.25 m",
    "OLDPHY:PILLA_153:15": "Blelham Tarn, UK — inherited displaced Pilla-153 coordinate (54.237, -2.588; 30.8 km from UKCEH 54.3955, -2.978) causing 53.9 km weather-cell mismatch",
    "OLDPHY:PILLA_153:24": "Champlain: Mallet's Bay, USA — semi-enclosed causeway embayment mixing bay-scale depth (30 m) with whole-lake area; excluded for whole-basin uniformity",
}


def main():
    coh_p = DATA / "ng90_cohort_280lakes_global.csv"
    coh = pd.read_csv(coh_p)
    assert len(coh) == 264, f"Expected 264 lakes before Step 4E, got {len(coh)}"

    coh = coh[~coh["lake_id"].isin(FINAL_EXCLUDE)].reset_index(drop=True)
    assert len(coh) == 261, f"Expected 261 lakes after Step 4E, got {len(coh)}"

    # Reconcile Lac Courte Oreilles label to exact coordinates (45.895, -91.435), HYL_8773, 20.70 km2, 27.5 m
    m_lco = coh["lake_id"] == "OLDPHY:HYL_8773"
    assert int(m_lco.sum()) == 1
    coh.loc[m_lco, "lake_name"] = "Lac Courte Oreilles"

    keep = set(coh["lake_id"].tolist())
    coh.to_csv(coh_p, index=False)
    coh.to_csv(P3 / "ng90_cohort_280lakes_global.csv", index=False)

    # Filter all 3 annual CSVs + focal_daily consistently
    for fn in [
        "ng90_phase3_geogate_280lakes_annual.csv",
        "ng90_phase3_simstrat_280lakes_annual.csv",
        "ng90_phase3_glm_280lakes_annual.csv",
        "ng90_phase3_geogate_280lakes_focal_daily.csv",
    ]:
        p = DATA / fn
        df = pd.read_csv(p)
        df2 = df[df["lake_id"].isin(keep)].reset_index(drop=True)
        df2.to_csv(p, index=False)
        print(f"[Filtered] {fn}: {len(df):,} -> {len(df2):,} rows ({df2['lake_id'].nunique()} lakes)")

    # Update closure JSON counts & ledger cleanly
    clos_p = DATA / "ng90_phase3_geogate_280lakes_closure.json"
    clos = json.loads(clos_p.read_text(encoding="utf-8"))
    clos["n_lakes"] = 261
    clos["n_rows_annual"] = 261 * 136
    clos["n_lakes_excluded_freshwater_audit"] = 19
    clos["n_basins_gt_200km2_capped"] = int((coh["A0_km2"] > 200.0).sum())
    clos["round3_whole_basin_exclusions"] = FINAL_EXCLUDE
    clos["name_reconciliations"] = {"OLDPHY:HYL_8773": "Lac Courte Oreilles (45.895, -91.435; HYL_8773; 20.70 km2; 27.5 m)"}
    clos_p.write_text(json.dumps(clos, indent=2) + "\n", encoding="utf-8")

    n_non = int((~coh["is_us_or_europe"]).sum())
    print(f"[FINAL 261 OK] {n_non}/261 ({100.0*n_non/261:.1f}%) strictly outside US & Europe; basins >200 km2: {clos['n_basins_gt_200km2_capped']}")
    print("  Macro regions:", coh["macro_region"].value_counts().to_dict())
    print("  Regimes:", coh["regime"].value_counts().to_dict())


if __name__ == "__main__":
    main()
