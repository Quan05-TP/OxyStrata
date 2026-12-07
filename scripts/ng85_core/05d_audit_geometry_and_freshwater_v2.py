#!/usr/bin/env python3
"""Step 4D: Round-2 Comprehensive Freshwater Eligibility & Lake-Geometry Audit.

Addresses all Round-2 independent audit findings across the entire global benchmark:
1. Excludes 5 additional non-freshwater, brackish-lagoon, or coastal-cryptodepression basins
   (bringing total documented exclusions from the initial 280-lake build to 16 -> 264 audited
   exorheic freshwater basins):
   - HL_121839 (Laguna Matanzas, Chile): subsaline intermittently draining coastal wetland
     (1,286-4,890 uS/cm; actual max depth ~3 m vs HydroLAKES 23.76 m).
   - HL_171567 (Lake Lagunnoye, Kunashir Island, Russia): sea-level (1 m) tidally connected
     brackish coastal lagoon (0.7 km from Sea of Okhotsk).
   - HL_1114068 (Chonos Island, Aysen, Chile): 1.5 km from ocean fjord with basin floor below
     sea level (elev 10 m, H 20.6 m; conservatively excluded).
   - L13K_7851 (Mono Lake, CA, USA): hypersaline (~81 g/L) endorheic alkaline soda lake.
   - OLDPHY:HYL_723 (Pelican Lake / Devils Lake sub-basin, ND, USA): terminal endorheic
     brackish-to-saline (3-6 g/L TDS) system.
2. Replaces all 43 placeholder (A0_km2 = 1.50 or 2.00 km^2, elev = 200 or 250 m) and
   adjacent-pond-mismatched surface areas/elevations in the legacy `base_144_cleaned` subset
   with verified HydroLAKES v1.0 / official limnological values (including Lake Biwa 670.25 km^2,
   Lake Taupo 616.0 km^2, Lake Thun 48.3 km^2, Paijanne 1082.89 km^2, Sakakawea 1126.82 km^2,
   Lake Champlain 1149.0 km^2, Lake Inari 1040.28 km^2, etc.).
3. Exports `cohort_43_geometry_updated.csv` so all three PDE engines re-simulate every lake
   with updated geometry identically.
"""
from __future__ import annotations

import json
import pathlib
import numpy as np
import pandas as pd

ROOT = pathlib.Path(r"d:\Gemini project\nature_sod_manuscript")
DATA = ROOT / "data"
P3 = ROOT / ".v11_work" / "phase3_280"

EXTRA_EXCLUDE = {
    "HL_121839": "Laguna Matanzas, Chile — documented subsaline (1,286-4,890 uS/cm), intermittently draining coastal wetland (true max depth ~3 m vs staged 23.76 m)",
    "HL_171567": "Lake Lagunnoye, Kunashir Island, Russia — sea-level (1 m) coastal lagoon directly connected by tidal channel to Pervukhina Bay (Sea of Okhotsk)",
    "HL_1114068": "Chonos Archipelago island basin, Aysen, Chile — 1.5 km from marine fjord with cryptodepression below sea level (elev 10 m, H 20.6 m; conservatively excluded)",
    "L13K_7851": "Mono Lake, California, USA — hypersaline (~81 g/L) endorheic alkaline soda lake",
    "OLDPHY:HYL_723": "Pelican Lake (Devils Lake system), North Dakota, USA — terminal endorheic brackish-to-saline basin (3-6 g/L TDS)",
}

# Verified (A0_km2, elev_m, provenance) corrections for all 43 legacy base_144_cleaned placeholders & adjacent-pond mismatches
GEOM_CORRECTIONS: dict[str, tuple[float, float, str]] = {
    # Group A: 25 legacy A0=1.50, elev=250 placeholders
    "CH_1336": (48.30, 558.0, "FOEN_Switzerland_Lake_Thun"),
    "FI_SYKE_1623": (0.14, 97.0, "SYKE_Finland_Nummijarvi_Somero"),
    "FI_SYKE_2424": (0.03, 108.0, "SYKE_Finland_Makilampi_Tammela"),
    "NEWPHY:EXT_1a7a5ab0952c": (118.00, 33.0, "EPA_Ireland_Lough_Derg"),
    "NEWPHY:EXT_35980f36f002": (128.00, 258.0, "HydroLAKES_Italy_Lake_Trasimeno"),
    "NEWPHY:EXT_40bb2b620c63": (96.44, 138.0, "SYKE_Finland_Rehja_Nuasjarvi"),
    "NEWPHY:EXT_bb41c2e2a30c": (887.09, 123.0, "SYKE_Finland_Oulujarvi"),
    "NEWPHY:EXT_e50b025761f3": (21.17, 17.0, "HydroLAKES_HYL_13641_Lough_Leane"),
    "NEWPHY:EXT_f22861f3e580": (237.31, 240.0, "SYKE_Finland_Yli_Kitka"),
    "OLDPHY:HYL_62": (1126.82, 557.0, "HydroLAKES_HYL_62_Lake_Sakakawea"),
    "OLDPHY:HYL_746": (516.15, 377.0, "HydroLAKES_HYL_746_Mille_Lacs"),
    "OLDPHY:HYL_9313": (71.35, 344.0, "HydroLAKES_HYL_9313_Beaver_Lake"),
    "OLDPHY:PGDL_68:nhd_120052233": (932.00, 338.0, "USGS_Rainy_Lake"),
    "OLDPHY:PILLA_153:109": (894.21, 94.0, "SYKE_Finland_Pielinen"),
    "OLDPHY:PILLA_153:114": (361.10, 76.0, "SYKE_Finland_Pyhaselka"),
    "OLDPHY:PILLA_153:138": (616.00, 356.0, "Waikato_RC_Lake_Taupo"),
    "OLDPHY:PILLA_153:14": (670.25, 85.0, "Biwa_Museum_Lake_Biwa"),
    "OLDPHY:PILLA_153:15": (0.102, 42.0, "UKCEH_Blelham_Tarn"),
    "OLDPHY:PILLA_153:17": (44.50, 231.0, "INRAE_Lac_du_Bourget"),
    "OLDPHY:PILLA_153:24": (1149.00, 30.0, "HydroLAKES_Lake_Champlain"),
    "OLDPHY:PILLA_153:63": (1040.28, 119.0, "SYKE_Finland_Inarijarvi"),
    "OLDPHY:PILLA_153:64": (65.30, 185.0, "CNR_IRSA_Lake_Iseo"),
    "OLDPHY:PILLA_153:66": (478.09, 82.0, "SYKE_Finland_Kallavesi"),
    "OLDPHY:SUP:CHILE_DGA_EULA_2021:CHILE_DGA_EULA_2021:LAKE_6": (31.90, 12.0, "DGA_Chile_Lago_Lanalhue"),
    "US_EXTRA:Bear_UT": (282.00, 1805.0, "HydroLAKES_USGS_Bear_Lake_UT"),
    # Group B: 3 legacy Finnish A0=2.00, elev=200 placeholders
    "FI:kyrosjarvi": (96.07, 83.0, "SYKE_Finland_Kyrosjarvi"),
    "FI:paijanne": (1082.89, 78.0, "SYKE_Finland_Paijanne"),
    "FI:vesijarvi": (107.57, 81.0, "SYKE_Finland_Vesijarvi"),
    # Group C: 15 named lakes whose legacy area/elev matched an adjacent small pond
    "OLDPHY:PILLA_153:124": (58.26, 161.0, "NVE_Norway_Selbusjoen"),
    "OLDPHY:PILLA_153:70": (189.18, 95.0, "SYKE_Finland_Konnevesi"),
    "US_EXTRA:Sammamish": (19.80, 12.0, "USGS_Lake_Sammamish_WA"),
    "US_EXTRA:Winnipesaukee": (186.00, 153.0, "USGS_Lake_Winnipesaukee_NH"),
    "US_EXTRA:Horsetooth_CO": (7.69, 1655.0, "USBR_Horsetooth_Reservoir_CO"),
    "NEWPHY:EXT_49d2f0590612": (21.86, 263.0, "WDNR_Lake_Geneva_WI"),
    "OLDPHY:HYL_9373": (34.99, 87.0, "HydroLAKES_HYL_9373_Lake_Maumelle"),
    "OLDPHY:HYL_8565": (19.80, 383.0, "HydroLAKES_HYL_8565_Lake_Ashtabula"),
    "OLDPHY:HYL_104510": (7.84, 569.0, "HydroLAKES_HYL_104510_Greenwood_Lake_MN"),
    "OLDPHY:HYL_8773": (20.70, 389.0, "HydroLAKES_HYL_8773_Lac_Courte_Oreilles"),
    "FI_SYKE_3923": (39.88, 154.0, "SYKE_Finland_Ahtarinjarvi"),
    "NEWPHY:EXT_518f15cb0e1a": (6.26, 89.0, "SYKE_Finland_Vatianjarvi"),
    "NEWPHY:EXT_ae2f662f6a18": (20.95, 119.0, "SYKE_Finland_Pieksanjarvi"),
    "OLDPHY:PILLA_153:107": (12.74, 214.0, "SYKE_Finland_Pesiojarvi"),
    "OLDPHY:PILLA_153:112": (0.143, 24.0, "MPI_Plon_Plusssee_DE"),
    "NEWPHY:EXT_3d04462102ec": (13.10, 422.0, "MNDNR_White_Iron_Lake_MN"),
}


def main():
    coh_path = DATA / "ng90_cohort_280lakes_global.csv"
    coh = pd.read_csv(coh_path)
    n0 = len(coh)
    assert n0 == 269, f"Expected 269-lake cohort before v2 audit, got {n0}"

    # 1. Remove the 5 newly audited non-freshwater/brackish/coastal-cryptodepression basins
    coh = coh[~coh["lake_id"].isin(EXTRA_EXCLUDE)].reset_index(drop=True)
    assert len(coh) == 264, f"Expected 264 lakes after removing 5 basins, got {len(coh)}"

    # 2. Apply verified A0_km2 & elev_m corrections
    if "geometry_audit" not in coh.columns:
        coh["geometry_audit"] = "hydrolakes_or_verified_in_situ"
    changed_log = []
    updated_ids = []
    for lid, (new_a0, new_el, prov) in GEOM_CORRECTIONS.items():
        m = coh["lake_id"] == lid
        assert int(m.sum()) == 1, f"Expected 1 match for {lid}, got {int(m.sum())}"
        idx = coh.index[m][0]
        old_a0 = float(coh.at[idx, "A0_km2"])
        old_el = float(coh.at[idx, "elev_m"])
        coh.at[idx, "A0_km2"] = round(float(new_a0), 4)
        coh.at[idx, "elev_m"] = round(float(new_el), 1)
        coh.at[idx, "geometry_audit"] = prov
        updated_ids.append(lid)
        changed_log.append({
            "lake_id": lid,
            "lake_name": str(coh.at[idx, "lake_name"]),
            "old_A0_km2": old_a0, "new_A0_km2": new_a0,
            "old_elev_m": old_el, "new_elev_m": new_el,
            "provenance": prov,
        })

    # Verify zero remaining legacy placeholders
    b144 = coh[coh["source_pool"] == "base_144_cleaned"]
    assert not b144["A0_km2"].round(4).isin([1.5, 2.0]).any(), "Placeholder A0 still present in base_144_cleaned!"
    n_cap200 = int((coh["A0_km2"] > 200.0).sum())
    n_non_us_eu = int((~coh["is_us_or_europe"]).sum())
    pct_non_us_eu = 100.0 * n_non_us_eu / len(coh)

    coh.to_csv(coh_path, index=False)
    coh.to_csv(P3 / "ng90_cohort_280lakes_global.csv", index=False)
    coh_upd = coh[coh["lake_id"].isin(updated_ids)].reset_index(drop=True)
    coh_upd.to_csv(P3 / "cohort_geometry_updated.csv", index=False)

    ledger = {
        "n_cohort_before": n0,
        "n_extra_excluded": len(EXTRA_EXCLUDE),
        "n_total_excluded_from_280": 11 + len(EXTRA_EXCLUDE),
        "n_cohort_final": len(coh),
        "n_non_us_eu": n_non_us_eu,
        "pct_non_us_eu": round(pct_non_us_eu, 3),
        "n_basins_gt_200km2_capped": n_cap200,
        "capped_lake_ids": coh[coh["A0_km2"] > 200.0]["lake_id"].tolist(),
        "extra_exclusions": EXTRA_EXCLUDE,
        "n_geometry_updated": len(changed_log),
        "geometry_updates": changed_log,
        "macro_region_counts": coh["macro_region"].value_counts().to_dict(),
        "regime_counts": coh["regime"].value_counts().to_dict(),
    }
    (P3 / "geometry_audit_v2_ledger.json").write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
    print(f"[AUDIT V2 OK] 269 -> {len(coh)} audited exorheic freshwater lakes ({n_non_us_eu}/{len(coh)} = {pct_non_us_eu:.1f}% strictly outside US & Europe).")
    print(f"  Updated geometry on {len(changed_log)} legacy lakes -> {P3 / 'cohort_geometry_updated.csv'}")
    print(f"  Basins > 200 km2 (capped at 1.94e-5 m2/s): {n_cap200}")
    print("  Macro regions:", ledger["macro_region_counts"])
    print("  Regimes:", ledger["regime_counts"])


if __name__ == "__main__":
    main()
