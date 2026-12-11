#!/usr/bin/env python3
"""Build harmonized multi-region hypolimnetic (>= 5.0 m) pure-dissolved Mn/Fe vs DO panel.

Uniform sampling contract enforced identically across all three independent public archives:
  1. Strict raw individual depth eligibility `depth_m >= 5.0 m` BEFORE any aggregation/pairing.
  2. Strict unique `(source, station_id, date, z_r)` key averaging (rounded 1 m depth `z_r`) across
     all three archives (including replicate draws in Virginia LTREB EDI).
  3. Zero-before-averaging censoring columns (`SMn_zero_mgL`, `SFe_zero_mgL`) computed at raw sample
     level BEFORE grouping, preventing mixed detected/non-detect groups from discarding detections.
  4. Genuine archive-specific QA flags (`qa_clean`) enforced across ALL THREE archives:
       - Virginia LTREB EDI: Flag_SMn_mgL == 0 & Flag_SFe_mgL == 0
       - USGS WQP NWIS: ResultStatusIdentifier not in {Preliminary, Provisional, Rejected}
         AND ResultValueTypeName != 'Estimated' across contributing DO, Mn, Fe rows
       - UNEP GEMS/Water GFQA v3: Data Quality not in {Suspect, Pending review, Poor, Bad}
         across contributing O2-Dis, Mn-Dis, Fe-Dis rows
  5. Exports tracked observation-level paired ledger (`data/v6_multiregion_redox_observations.csv`)
     so `scripts/v6_nw/09_verify_v6_complete.py` independently recomputes every aggregate statistic.
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / ".v11_work" / "v6_raw_obs"
USGS_DIR = RAW / "usgs_wqp_reservoirs"
GFQA_ZIP = RAW / "GFQA_v3.zip"
DATA = ROOT / "data"

USGS_META = [
    dict(file="maumelle_ar.csv",   wb="Lake Maumelle (AR)",        sid="USGS-072632995",       lat=34.861, lon=-92.502, country="USA", continent="North America", wb_type="Reservoir", province="Ouachita Siliciclastic (AR)",         geology_guild="Soft-Water Siliciclastic / Crystalline", climate="Warm-Monomictic Subtropical"),
    dict(file="maumelle_ar2.csv",  wb="Lake Maumelle (AR)",        sid="USGS-07263299",        lat=34.876, lon=-92.576, country="USA", continent="North America", wb_type="Reservoir", province="Ouachita Siliciclastic (AR)",         geology_guild="Soft-Water Siliciclastic / Crystalline", climate="Warm-Monomictic Subtropical"),
    dict(file="winona_ar.csv",     wb="Lake Winona (AR)",          sid="USGS-07362590",        lat=34.808, lon=-92.902, country="USA", continent="North America", wb_type="Reservoir", province="Ouachita Siliciclastic (AR)",         geology_guild="Soft-Water Siliciclastic / Crystalline", climate="Warm-Monomictic Subtropical"),
    dict(file="texana_tx.csv",     wb="Lake Texana (TX)",          sid="USGS-285331096343501", lat=28.895, lon=-96.575, country="USA", continent="North America", wb_type="Reservoir", province="Gulf Coastal Alluvial (TX)",          geology_guild="Soft-Water Siliciclastic / Crystalline", climate="Warm-Monomictic Subtropical"),
    dict(file="canyon_tx.csv",     wb="Canyon Lake (TX)",          sid="USGS-295206098115501", lat=29.869, lon=-98.199, country="USA", continent="North America", wb_type="Reservoir", province="Edwards Limestone Karst (TX)",        geology_guild="Carbonate / Alpine & Calcareous",        climate="Warm-Monomictic Semi-Arid"),
    dict(file="corpus_tx.csv",     wb="Lake Corpus Christi (TX)",  sid="USGS-280238097521301", lat=28.046, lon=-97.873, country="USA", continent="North America", wb_type="Reservoir", province="Edwards Limestone Karst (TX)",        geology_guild="Carbonate / Alpine & Calcareous",        climate="Warm-Monomictic Semi-Arid"),
    dict(file="jordan_nc.csv",     wb="Jordan Lake (NC)",          sid="USGS-0209771550",      lat=35.775, lon=-79.027, country="USA", continent="North America", wb_type="Reservoir", province="Piedmont Triassic Basin (NC)",        geology_guild="Soft-Water Siliciclastic / Crystalline", climate="Warm-Monomictic Subtropical"),
    dict(file="horsetooth_co.csv", wb="Horsetooth Reservoir (CO)", sid="USGS-06737500",        lat=40.600, lon=-105.169,country="USA", continent="North America", wb_type="Reservoir", province="Rocky Mountain Montane (CO/MT)",      geology_guild="Carbonate / Alpine & Calcareous",        climate="Dimictic Semi-Arid Montane"),
    dict(file="carter_co.csv",     wb="Carter Lake (CO)",          sid="USGS-06742500",        lat=40.324, lon=-105.212,country="USA", continent="North America", wb_type="Reservoir", province="Rocky Mountain Montane (CO/MT)",      geology_guild="Carbonate / Alpine & Calcareous",        climate="Dimictic Semi-Arid Montane"),
    dict(file="koocanusa_mt.csv",  wb="Lake Koocanusa (MT)",       sid="USGS-12301919",        lat=48.414, lon=-115.308,country="USA", continent="North America", wb_type="Reservoir", province="Rocky Mountain Montane (CO/MT)",      geology_guild="Carbonate / Alpine & Calcareous",        climate="Dimictic Cold-Temperate"),
    dict(file="lillinonah_ct.csv", wb="Lake Lillinonah (CT)",      sid="USGS-01201700",        lat=41.480, lon=-73.351, country="USA", continent="North America", wb_type="Reservoir", province="Northern Glacial (CT)",               geology_guild="Soft-Water Siliciclastic / Crystalline", climate="Dimictic Temperate"),
    # Williams Lake (MN) is a documented Ca-HCO3 calcareous glacial seepage lake (USGS WRI 81-41)
    dict(file="williams_mn.csv",   wb="Williams Lake (MN)",        sid="USGS-465720094401303", lat=46.955, lon=-94.670, country="USA", continent="North America", wb_type="Lake",      province="Northern Calcareous Glacial (MN)",    geology_guild="Carbonate / Alpine & Calcareous",        climate="Dimictic Cold-Temperate"),
]


def load_virginia_edi() -> pd.DataFrame:
    met = pd.read_csv(RAW / "careylab_MakeEMLmetals_Metals_2014_2022.csv", low_memory=False)
    hh = pd.read_csv(RAW / "careylab_handheld-sensors_2013_2025.csv", low_memory=False)

    met["date"] = pd.to_datetime(met["DateTime"], errors="coerce").dt.date
    hh["date"] = pd.to_datetime(hh["DateTime"], errors="coerce").dt.date
    met["depth_m"] = pd.to_numeric(met["Depth_m"], errors="coerce")
    hh["depth_m"] = pd.to_numeric(hh["Depth_m"], errors="coerce")

    # Strict raw individual depth filter >= 5.0 m BEFORE any aggregation or pairing
    met = met[(met["Site"] == 50) & (met["depth_m"] >= 5.0)].copy()
    hh = hh[(hh["Site"] == 50) & (hh["depth_m"] >= 5.0)].copy()

    met["z_r"] = met["depth_m"].round(0)
    hh["z_r"] = hh["depth_m"].round(0)
    met["SMn_mgL"] = pd.to_numeric(met["SMn_mgL"], errors="coerce")
    met["SFe_mgL"] = pd.to_numeric(met["SFe_mgL"], errors="coerce")
    met["mn_flag"] = pd.to_numeric(met.get("Flag_SMn_mgL", 0), errors="coerce").fillna(0).astype(int)
    met["fe_flag"] = pd.to_numeric(met.get("Flag_SFe_mgL", 0), errors="coerce").fillna(0).astype(int)
    met["row_qa_clean"] = (met["mn_flag"] == 0) & (met["fe_flag"] == 0)

    hh["DO_mgL"] = pd.to_numeric(hh["DO_mgL"], errors="coerce")
    hh_g = hh.dropna(subset=["date", "z_r", "DO_mgL"]).groupby(["Reservoir", "date", "z_r"], as_index=False).agg(
        DO_mgL=("DO_mgL", "mean"),
        do_depth_m=("depth_m", "mean"),
    )
    # Uniform (station, date, z_r) averaging matching USGS WQP & UNEP GFQA
    m_g = met.dropna(subset=["date", "z_r", "SMn_mgL"]).groupby(["Reservoir", "date", "z_r"], as_index=False).agg(
        SMn_mgL=("SMn_mgL", "mean"),
        SFe_mgL=("SFe_mgL", "mean"),
        met_depth_m=("depth_m", "mean"),
        qa_clean=("row_qa_clean", "min"),
    )
    p = m_g.merge(hh_g, on=["Reservoir", "date", "z_r"], how="inner").dropna(subset=["DO_mgL", "SMn_mgL"])

    meta_map = {
        "BVR": ("Beaverdam Reservoir (VA)", 37.313, -79.816),
        "FCR": ("Falling Creek Reservoir (VA)", 37.303, -79.837),
    }
    rows = []
    for _, r in p.iterrows():
        wb, la, lo = meta_map[r["Reservoir"]]
        rows.append(dict(
            source="Virginia_LTREB_EDI",
            station_id=f"LTREB-{r['Reservoir']}-Site50",
            waterbody=wb,
            waterbody_type="Reservoir",
            country="USA",
            continent="North America",
            province="Blue Ridge Crystalline (VA)",
            geology_guild="Soft-Water Siliciclastic / Crystalline",
            climate="Temperate Managed/Unmanaged",
            lat=la,
            lon=lo,
            date=r["date"],
            z_r=int(r["z_r"]),
            depth_m=round(float(r["met_depth_m"]), 3),
            DO_mgL=round(float(r["DO_mgL"]), 5),
            SMn_mgL=round(float(r["SMn_mgL"]), 6),
            SMn_zero_mgL=round(float(r["SMn_mgL"]), 6),
            SFe_mgL=round(float(r["SFe_mgL"]), 6) if pd.notna(r["SFe_mgL"]) else np.nan,
            SFe_zero_mgL=round(float(r["SFe_mgL"]), 6) if pd.notna(r["SFe_mgL"]) else np.nan,
            mn_cens=False,
            fe_cens=False,
            qa_clean=bool(r["qa_clean"]),
        ))
    return pd.DataFrame(rows)


def load_usgs_wqp() -> pd.DataFrame:
    bad_status = {"preliminary", "provisional", "rejected"}
    rows = []
    for m in USGS_META:
        fn = USGS_DIR / m["file"]
        if not fn.exists() or fn.stat().st_size < 1000:
            continue
        df = pd.read_csv(fn, low_memory=False)
        df["pcode"] = df["USGSPCode"].astype(str).str.replace(".0", "", regex=False).str.zfill(5)
        # Keep ONLY our 3 target parameter codes BEFORE depth averaging so extraneous pCodes never affect depth!
        df = df[df["pcode"].isin(["00300", "01056", "01046"])].copy()

        z_val = pd.to_numeric(df["ActivityDepthHeightMeasure/MeasureValue"], errors="coerce")
        z_unit = df["ActivityDepthHeightMeasure/MeasureUnitCode"].astype(str).str.lower()
        df["depth_m"] = np.where(z_unit.str.contains("ft|feet"), z_val * 0.3048, z_val)
        # Strict raw individual depth filter >= 5.0 m BEFORE grouping/pairing
        df = df[df["depth_m"] >= 5.0].copy()
        if len(df) == 0:
            continue
        df["z_r"] = df["depth_m"].round(0)
        df["date"] = pd.to_datetime(df["ActivityStartDate"], errors="coerce").dt.date

        val = pd.to_numeric(df["ResultMeasureValue"], errors="coerce")
        is_nd = df["ResultDetectionConditionText"].astype(str).str.contains("Not Detected", case=False, na=False)
        dl = pd.to_numeric(df["DetectionQuantitationLimitMeasure/MeasureValue"], errors="coerce")
        is_cens = is_nd & val.isna() & dl.notna()

        # Compute BOTH 0.5*DL AND 0.0-substitution BEFORE averaging
        val_half = np.where(val.notna(), val, np.where(is_cens, 0.5 * dl, np.nan))
        val_zero = np.where(val.notna(), val, np.where(is_cens, 0.0, np.nan))

        ucol = df["ResultMeasure/MeasureUnitCode"].astype(str).str.lower()
        dlucol = df["DetectionQuantitationLimitMeasure/MeasureUnitCode"].astype(str).str.lower()
        is_ug = ucol.str.contains("ug|µg") | (val.isna() & dlucol.str.contains("ug|µg"))
        scale = np.where(df["pcode"].isin(["01056", "01046"]) & is_ug, 1.0 / 1000.0, 1.0)
        df["val_mgL"] = val_half * scale
        df["val_zero_mgL"] = val_zero * scale
        df["is_cens"] = is_cens

        st_col = df["ResultStatusIdentifier"].astype(str).str.strip().str.lower() if "ResultStatusIdentifier" in df.columns else pd.Series("", index=df.index)
        vt_col = df["ResultValueTypeName"].astype(str).str.strip().str.lower() if "ResultValueTypeName" in df.columns else pd.Series("", index=df.index)
        df["row_qa_clean"] = (~st_col.isin(bad_status)) & (vt_col != "estimated")

        d_clean = df.dropna(subset=["date", "z_r", "val_mgL"])
        o2 = d_clean[d_clean["pcode"] == "00300"].groupby(["date", "z_r"], as_index=False).agg(
            DO_mgL=("val_mgL", "mean"), do_z=("depth_m", "mean"), do_qa=("row_qa_clean", "min")
        )
        mn = d_clean[d_clean["pcode"] == "01056"].groupby(["date", "z_r"], as_index=False).agg(
            SMn_mgL=("val_mgL", "mean"), SMn_zero_mgL=("val_zero_mgL", "mean"),
            mn_cens=("is_cens", "max"), mn_z=("depth_m", "mean"), mn_qa=("row_qa_clean", "min")
        )
        fe = d_clean[d_clean["pcode"] == "01046"].groupby(["date", "z_r"], as_index=False).agg(
            SFe_mgL=("val_mgL", "mean"), SFe_zero_mgL=("val_zero_mgL", "mean"),
            fe_cens=("is_cens", "max"), fe_qa=("row_qa_clean", "min")
        )
        sub = mn.merge(o2, on=["date", "z_r"], how="inner").merge(fe, on=["date", "z_r"], how="left")
        for _, r in sub.iterrows():
            fe_qa_ok = True if pd.isna(r["fe_qa"]) else bool(r["fe_qa"])
            rows.append(dict(
                source="USGS_WQP_NWIS",
                station_id=m["sid"],
                waterbody=m["wb"],
                waterbody_type=m["wb_type"],
                country=m["country"],
                continent=m["continent"],
                province=m["province"],
                geology_guild=m["geology_guild"],
                climate=m["climate"],
                lat=m["lat"],
                lon=m["lon"],
                date=r["date"],
                z_r=int(r["z_r"]),
                depth_m=round(float(0.5 * (r["mn_z"] + r["do_z"])), 3),
                DO_mgL=round(float(r["DO_mgL"]), 5),
                SMn_mgL=round(float(r["SMn_mgL"]), 6),
                SMn_zero_mgL=round(float(r["SMn_zero_mgL"]), 6),
                SFe_mgL=round(float(r["SFe_mgL"]), 6) if pd.notna(r["SFe_mgL"]) else np.nan,
                SFe_zero_mgL=round(float(r["SFe_zero_mgL"]), 6) if pd.notna(r["SFe_zero_mgL"]) else np.nan,
                mn_cens=bool(r["mn_cens"]),
                fe_cens=bool(r["fe_cens"]) if pd.notna(r["fe_cens"]) else False,
                qa_clean=bool(r["do_qa"]) and bool(r["mn_qa"]) and fe_qa_ok,
            ))
    return pd.DataFrame(rows)


def load_gemstat_gfqa() -> pd.DataFrame:
    bad_dq = {"suspect", "pending review", "poor", "bad"}
    with zipfile.ZipFile(GFQA_ZIP) as z:
        st = pd.read_csv(z.open("GEMStat_station_metadata.csv"), sep=",", encoding="latin1", low_memory=False)
        st_lr = st[st["Water Type"].astype(str).str.contains("lake|reservoir|impound|dam", case=False, na=False)].copy()
        lr_ids = set(st_lr["GEMS Station Number"].astype(str))

        def read_lr(fname: str, pcode: str) -> pd.DataFrame:
            chunks = []
            with z.open(fname) as f:
                for ch in pd.read_csv(f, sep=",", encoding="latin1", chunksize=250_000, low_memory=False):
                    sub = ch[(ch["GEMS Station Number"].astype(str).isin(lr_ids)) & (ch["Parameter Code"] == pcode)]
                    if len(sub):
                        chunks.append(sub)
            d = pd.concat(chunks, ignore_index=True)
            d["depth_m"] = pd.to_numeric(d["Depth"], errors="coerce")
            # Strict raw individual depth filter >= 5.0 m BEFORE grouping/pairing
            d = d[d["depth_m"] >= 5.0].copy()
            d["val_raw"] = pd.to_numeric(d["Value"], errors="coerce")
            is_lt = d["Value Flags"].astype(str).str.contains("<", na=False)
            u = d["Unit"].astype(str).str.lower()
            scale = np.where(u.str.contains("ug|µg"), 1.0 / 1000.0, 1.0)
            # Compute BOTH 0.5*DL AND 0.0-substitution BEFORE averaging
            d["val_mgL"] = np.where(is_lt, 0.5 * d["val_raw"], d["val_raw"]) * scale
            d["val_zero_mgL"] = np.where(is_lt, 0.0, d["val_raw"]) * scale
            d["is_cens"] = is_lt
            dq = d["Data Quality"].astype(str).str.strip().str.lower() if "Data Quality" in d.columns else pd.Series("", index=d.index)
            d["row_qa_clean"] = ~dq.isin(bad_dq)
            d["z_r"] = d["depth_m"].round(0)
            d["date"] = pd.to_datetime(d["Sample Date"], errors="coerce").dt.date
            return d.dropna(subset=["GEMS Station Number", "date", "z_r", "val_mgL"])

        o2 = read_lr("Dissolved_Gas.csv", "O2-Dis").groupby(["GEMS Station Number", "date", "z_r"], as_index=False).agg(
            DO_mgL=("val_mgL", "mean"), do_z=("depth_m", "mean"), do_qa=("row_qa_clean", "min")
        )
        mn = read_lr("Manganese.csv", "Mn-Dis").groupby(["GEMS Station Number", "date", "z_r"], as_index=False).agg(
            SMn_mgL=("val_mgL", "mean"), SMn_zero_mgL=("val_zero_mgL", "mean"),
            mn_cens=("is_cens", "max"), mn_z=("depth_m", "mean"), mn_qa=("row_qa_clean", "min")
        )
        fe = read_lr("Iron.csv", "Fe-Dis").groupby(["GEMS Station Number", "date", "z_r"], as_index=False).agg(
            SFe_mgL=("val_mgL", "mean"), SFe_zero_mgL=("val_zero_mgL", "mean"),
            fe_cens=("is_cens", "max"), fe_qa=("row_qa_clean", "min")
        )

    p = mn.merge(o2, on=["GEMS Station Number", "date", "z_r"], how="inner").merge(fe, on=["GEMS Station Number", "date", "z_r"], how="left")
    p = p.merge(st_lr[["GEMS Station Number", "Country Name", "Water Type", "Station Identifier", "Latitude", "Longitude"]], on="GEMS Station Number", how="left")

    rows = []
    for _, r in p.iterrows():
        country = str(r["Country Name"])
        wtype = "Reservoir" if "reservoir" in str(r["Water Type"]).lower() else "Lake"
        sid = str(r["GEMS Station Number"])
        sname = str(r["Station Identifier"]).strip()
        if country == "Austria":
            wb = f"Carinthia Alpine {sname} ({sid}, AT)"
            prov = "Alpine Carbonate/Glacial (Austria)"
            guild = "Carbonate / Alpine & Calcareous"
            clim = "Dimictic / Meromictic Alpine"
            cont = "Europe"
        elif country == "Italy":
            clean_nm = sname.title() if sname and sname != "NOTAPPLICABLE" else sid
            wb = f"{clean_nm} (IT)"
            prov = "Mediterranean / Subalpine (Italy)"
            guild = "Carbonate / Alpine & Calcareous"
            clim = "Warm-Monomictic / Subalpine"
            cont = "Europe"
        elif country == "Cyprus":
            wb = f"{sname.title()} (CY)"
            prov = "Eastern Mediterranean Semi-Arid (Cyprus)"
            guild = "Carbonate / Alpine & Calcareous"
            clim = "Warm-Monomictic Semi-Arid"
            cont = "Europe / West Asia"
        else:
            wb = f"{sname} ({country})"
            prov = f"GEMStat ({country})"
            guild = "Other"
            clim = "Other"
            cont = "Other"
        fe_qa_ok = True if pd.isna(r["fe_qa"]) else bool(r["fe_qa"])
        rows.append(dict(
            source="UNEP_GEMStat_GFQA_v3",
            station_id=sid,
            waterbody=wb,
            waterbody_type=wtype,
            country=country,
            continent=cont,
            province=prov,
            geology_guild=guild,
            climate=clim,
            lat=float(r["Latitude"]),
            lon=float(r["Longitude"]),
            date=r["date"],
            z_r=int(r["z_r"]),
            depth_m=round(float(0.5 * (r["mn_z"] + r["do_z"])), 3),
            DO_mgL=round(float(r["DO_mgL"]), 5),
            SMn_mgL=round(float(r["SMn_mgL"]), 6),
            SMn_zero_mgL=round(float(r["SMn_zero_mgL"]), 6),
            SFe_mgL=round(float(r["SFe_mgL"]), 6) if pd.notna(r["SFe_mgL"]) else np.nan,
            SFe_zero_mgL=round(float(r["SFe_zero_mgL"]), 6) if pd.notna(r["SFe_zero_mgL"]) else np.nan,
            mn_cens=bool(r["mn_cens"]),
            fe_cens=bool(r["fe_cens"]) if pd.notna(r["fe_cens"]) else False,
            qa_clean=bool(r["do_qa"]) and bool(r["mn_qa"]) and fe_qa_ok,
        ))
    return pd.DataFrame(rows)


def summarize_bins(df: pd.DataFrame, scope_label: str) -> list[dict]:
    bins = [
        ("DO >= 4.0", 4.0, 99.0),
        ("2.0 <= DO < 4.0", 2.0, 4.0),
        ("1.0 <= DO < 2.0", 1.0, 2.0),
        ("DO < 1.0 (Anoxia)", -1.0, 1.0),
    ]
    out = []
    for blab, lo, hi in bins:
        g = df[(df["DO_mgL"] >= lo) & (df["DO_mgL"] < hi)]
        if len(g) == 0:
            continue
        fe_sub = g["SFe_mgL"].dropna()
        out.append(dict(
            scope=scope_label,
            do_bin=blab,
            n_samples=int(len(g)),
            n_waterbodies=int(g["waterbody"].nunique()),
            n_waterbody_days=int(g[["waterbody", "date"]].drop_duplicates().shape[0]),
            n_station_days=int(g[["station_id", "date"]].drop_duplicates().shape[0]),
            date_min=str(g["date"].min()),
            date_max=str(g["date"].max()),
            median_SMn_mgL=round(float(g["SMn_mgL"].median()), 4),
            iqr_SMn_p25=round(float(g["SMn_mgL"].quantile(0.25)), 4),
            iqr_SMn_p75=round(float(g["SMn_mgL"].quantile(0.75)), 4),
            p90_SMn_mgL=round(float(g["SMn_mgL"].quantile(0.90)), 4),
            exceed_EPA_SMn_005_pct=round(100.0 * float((g["SMn_mgL"] > 0.05).mean()), 1),
            exceed_WHO_SMn_008_pct=round(100.0 * float((g["SMn_mgL"] > 0.08).mean()), 1),
            n_fe_samples=int(len(fe_sub)),
            median_SFe_mgL=round(float(fe_sub.median()), 4) if len(fe_sub) else np.nan,
            p90_SFe_mgL=round(float(fe_sub.quantile(0.90)), 4) if len(fe_sub) else np.nan,
            exceed_EPA_SFe_030_pct=round(100.0 * float((fe_sub > 0.30).mean()), 1) if len(fe_sub) else np.nan,
            mn_cens_pct=round(100.0 * float(g["mn_cens"].mean()), 1),
        ))
    return out


def main() -> None:
    df_va = load_virginia_edi()
    df_us = load_usgs_wqp()
    df_eu = load_gemstat_gfqa()
    df = pd.concat([df_va, df_us, df_eu], ignore_index=True)

    # Assert strict uniform contract: unique (source, station_id, date, z_r) and depth_m >= 5.0
    assert df.duplicated(["source", "station_id", "date", "z_r"]).sum() == 0, "Duplicate (source, station_id, date, z_r) key!"
    assert float(df["depth_m"].min()) >= 5.0, f"Sub-5m depth leaked: {df['depth_m'].min()}"

    # 0. Save tracked observation-level paired ledger for independent verification!
    df_obs = df.sort_values(["source", "waterbody", "station_id", "date", "z_r"]).reset_index(drop=True)
    df_obs.to_csv(DATA / "v6_multiregion_redox_observations.csv", index=False)

    print("=== HARMONIZED MULTI-REGION PURE-DISSOLVED Mn/Fe vs DO (Strict raw depth >= 5.0 m) ===")
    print(f"Total unique (station,date,z_r) rows: {len(df):,} (Fe paired: {int(df['SFe_mgL'].notna().sum()):,}) | "
          f"Waterbodies: {df['waterbody'].nunique()} "
          f"(Reservoirs: {df[df['waterbody_type']=='Reservoir']['waterbody'].nunique()}, "
          f"Deep Lakes: {df[df['waterbody_type']=='Lake']['waterbody'].nunique()}) | "
          f"Waterbody-days: {df[['waterbody','date']].drop_duplicates().shape[0]:,} | "
          f"Station-days: {df[['station_id','date']].drop_duplicates().shape[0]:,} | "
          f"QA-clean rows: {int(df['qa_clean'].sum()):,}")

    # 1. Per-waterbody ledger
    wb_rows = []
    for wb, g in df.groupby("waterbody"):
        ox = g[g["DO_mgL"] >= 4.0]
        an = g[g["DO_mgL"] < 1.0]
        hy = g[(g["DO_mgL"] >= 1.0) & (g["DO_mgL"] < 2.0)]
        mn_ox = float(ox["SMn_mgL"].median()) if len(ox) else np.nan
        mn_an = float(an["SMn_mgL"].median()) if len(an) else np.nan
        fe_ox = float(ox["SFe_mgL"].dropna().median()) if len(ox["SFe_mgL"].dropna()) else np.nan
        fe_an = float(an["SFe_mgL"].dropna().median()) if len(an["SFe_mgL"].dropna()) else np.nan
        wb_rows.append(dict(
            waterbody=wb,
            waterbody_type=g["waterbody_type"].iloc[0],
            country=g["country"].iloc[0],
            continent=g["continent"].iloc[0],
            province=g["province"].iloc[0],
            geology_guild=g["geology_guild"].iloc[0],
            climate=g["climate"].iloc[0],
            source=g["source"].iloc[0],
            station_ids=";".join(sorted(g["station_id"].unique())),
            lat=round(float(g["lat"].mean()), 4),
            lon=round(float(g["lon"].mean()), 4),
            year_min=int(min(d.year for d in g["date"])),
            year_max=int(max(d.year for d in g["date"])),
            z_max_obs_m=round(float(g["depth_m"].max()), 1),
            n_hyp=int(len(g)),
            n_waterbody_days=int(g["date"].nunique()),
            n_oxic_ge4=int(len(ox)),
            n_hypox_1_2=int(len(hy)),
            n_anox_lt1=int(len(an)),
            med_SMn_oxic=round(mn_ox, 4) if np.isfinite(mn_ox) else np.nan,
            med_SMn_anox=round(mn_an, 4) if np.isfinite(mn_an) else np.nan,
            mn_fold_anox_vs_oxic=round(mn_an / max(mn_ox, 1e-4), 1) if (np.isfinite(mn_ox) and np.isfinite(mn_an)) else np.nan,
            _mn_fold_raw=(mn_an / max(mn_ox, 1e-4)) if (np.isfinite(mn_ox) and np.isfinite(mn_an)) else np.nan,
            exceed_EPA_Mn005_anox_pct=round(100.0 * float((an["SMn_mgL"] > 0.05).mean()), 1) if len(an) else np.nan,
            exceed_WHO_Mn008_anox_pct=round(100.0 * float((an["SMn_mgL"] > 0.08).mean()), 1) if len(an) else np.nan,
            med_SFe_oxic=round(fe_ox, 4) if np.isfinite(fe_ox) else np.nan,
            med_SFe_anox=round(fe_an, 4) if np.isfinite(fe_an) else np.nan,
            exceed_EPA_Fe030_anox_pct=round(100.0 * float((an["SFe_mgL"].dropna() > 0.30).mean()), 1) if len(an["SFe_mgL"].dropna()) else np.nan,
        ))
    df_wb = pd.DataFrame(wb_rows).sort_values(["waterbody_type", "n_anox_lt1", "n_hyp"], ascending=[False, False, False])
    df_wb.drop(columns=["_mn_fold_raw"]).to_csv(DATA / "v6_multiregion_redox_waterbodies.csv", index=False)

    # 2. Scope-level 4-bin summaries
    g_sil = "Soft-Water Siliciclastic / Crystalline"
    g_crb = "Carbonate / Alpine & Calcareous"
    sum_rows = []
    sum_rows += summarize_bins(df, "ALL_MULTIREGION_BASINS")
    sum_rows += summarize_bins(df[df["waterbody_type"] == "Reservoir"], "ALL_RESERVOIRS_ONLY")
    sum_rows += summarize_bins(df[df["waterbody_type"] == "Lake"], "DEEP_STRATIFIED_LAKES_ONLY")
    sum_rows += summarize_bins(df[df["geology_guild"] == g_sil], "GUILD_SILICICLASTIC_CRYSTALLINE")
    sum_rows += summarize_bins(df[df["geology_guild"] == g_crb], "GUILD_CARBONATE_ALPINE")
    sum_rows += summarize_bins(df[df["source"] == "Virginia_LTREB_EDI"], "ARCHIVE_VIRGINIA_LTREB_EDI")
    sum_rows += summarize_bins(df[df["source"] == "USGS_WQP_NWIS"], "ARCHIVE_USGS_WQP_NON_VA")
    sum_rows += summarize_bins(df[df["source"] == "UNEP_GEMStat_GFQA_v3"], "ARCHIVE_UNEP_GEMSTAT_EUROPE")
    sum_rows += summarize_bins(df[df["qa_clean"]], "SENSITIVITY_QA_CLEAN_ALL")
    for prov, pg in df.groupby("province"):
        sum_rows += summarize_bins(pg, f"PROVINCE::{prov}")
    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(DATA / "v6_multiregion_redox_paired_summary.csv", index=False)

    # 3. Continuous 8-bin DO response curves
    edges = [(-0.01, 0.5, 0.25, "0–0.5"), (0.5, 1.0, 0.75, "0.5–1"), (1.0, 2.0, 1.5, "1–2"),
             (2.0, 3.0, 2.5, "2–3"), (3.0, 4.0, 3.5, "3–4"), (4.0, 6.0, 5.0, "4–6"),
             (6.0, 8.0, 7.0, "6–8"), (8.0, 99.0, 9.5, "≥8")]
    curve_rows = []
    for label, sub in [
        ("ALL_POOLED", df),
        ("RESERVOIRS_ONLY", df[df["waterbody_type"] == "Reservoir"]),
        ("SILICICLASTIC_CRYSTALLINE", df[df["geology_guild"] == g_sil]),
        ("CARBONATE_ALPINE", df[df["geology_guild"] == g_crb]),
    ]:
        for lo, hi, mid, btxt in edges:
            g = sub[(sub["DO_mgL"] >= lo) & (sub["DO_mgL"] < hi)]
            if len(g) == 0:
                continue
            fe_g = g["SFe_mgL"].dropna()
            curve_rows.append(dict(
                group=label, do_bin=btxt, do_mid=mid,
                n=int(len(g)), n_wb=int(g["waterbody"].nunique()),
                mn_med=round(float(g["SMn_mgL"].median()), 4),
                mn_p25=round(float(g["SMn_mgL"].quantile(0.25)), 4),
                mn_p75=round(float(g["SMn_mgL"].quantile(0.75)), 4),
                mn_ex005=round(100.0 * float((g["SMn_mgL"] > 0.05).mean()), 1),
                mn_ex008=round(100.0 * float((g["SMn_mgL"] > 0.08).mean()), 1),
                fe_n=int(len(fe_g)),
                fe_med=round(float(fe_g.median()), 4) if len(fe_g) else np.nan,
                fe_p25=round(float(fe_g.quantile(0.25)), 4) if len(fe_g) else np.nan,
                fe_p75=round(float(fe_g.quantile(0.75)), 4) if len(fe_g) else np.nan,
                fe_ex030=round(100.0 * float((fe_g > 0.30).mean()), 1) if len(fe_g) else np.nan,
            ))
    df_curv = pd.DataFrame(curve_rows)
    df_curv.to_csv(DATA / "v6_multiregion_redox_binned_curves.csv", index=False)

    # 4. Waterbody-equal-weighted macro-statistics & basin-level IQRs
    eq_wbs = df_wb[(df_wb["n_anox_lt1"] >= 3) & (df_wb["n_oxic_ge4"] >= 3)].copy()
    eq_sil = eq_wbs[eq_wbs["geology_guild"] == g_sil]
    eq_crb = eq_wbs[eq_wbs["geology_guild"] == g_crb]

    # Exact zero-before-averaging censoring sensitivity
    an_all = df[df["DO_mgL"] < 1.0]
    an_res = df[(df["DO_mgL"] < 1.0) & (df["waterbody_type"] == "Reservoir")]
    an_sil = df[(df["DO_mgL"] < 1.0) & (df["geology_guild"] == g_sil)]
    va_share_sil_anox = 100.0 * float((an_sil["source"] == "Virginia_LTREB_EDI").mean())

    syn = dict(
        n_total_samples=int(len(df)),
        n_fe_samples=int(df["SFe_mgL"].notna().sum()),
        n_qa_clean_samples=int(df["qa_clean"].sum()),
        n_waterbodies=int(df["waterbody"].nunique()),
        n_waterbodies_with_anoxia=int(df[df["DO_mgL"] < 1.0]["waterbody"].nunique()),
        n_reservoirs=int(df[df["waterbody_type"] == "Reservoir"]["waterbody"].nunique()),
        n_reservoirs_with_anoxia=int(an_res["waterbody"].nunique()),
        n_lakes=int(df[df["waterbody_type"] == "Lake"]["waterbody"].nunique()),
        n_waterbody_days=int(df[["waterbody", "date"]].drop_duplicates().shape[0]),
        n_station_days=int(df[["station_id", "date"]].drop_duplicates().shape[0]),
        n_provinces=int(df["province"].nunique()),
        countries=sorted(df["country"].unique().tolist()),
        date_min=str(df["date"].min()),
        date_max=str(df["date"].max()),
        n_silic_basins=int(df[df["geology_guild"] == g_sil]["waterbody"].nunique()),
        n_silic_anox_basins=int(an_sil["waterbody"].nunique()),
        n_carb_basins=int(df[df["geology_guild"] == g_crb]["waterbody"].nunique()),
        n_carb_anox_basins=int(df[(df["DO_mgL"] < 1.0) & (df["geology_guild"] == g_crb)]["waterbody"].nunique()),
        va_share_of_silic_anox_pct=round(va_share_sil_anox, 1),
        cyprus_oxic_only_samples=int((df["country"] == "Cyprus").sum()),
        cyprus_oxic_only_reservoirs=int(df[df["country"] == "Cyprus"]["waterbody"].nunique()),
        equal_weighted_n_wb=int(len(eq_wbs)),
        equal_weighted_n_res=int((eq_wbs["waterbody_type"] == "Reservoir").sum()),
        equal_weighted_silic_n=int(len(eq_sil)),
        equal_weighted_carb_n=int(len(eq_crb)),
        equal_weighted_oxic_SMn_med=round(float(eq_wbs["med_SMn_oxic"].median()), 4),
        equal_weighted_anox_SMn_med=round(float(eq_wbs["med_SMn_anox"].median()), 4),
        equal_weighted_anox_SMn_iqr=[round(float(eq_wbs["med_SMn_anox"].quantile(0.25)), 4), round(float(eq_wbs["med_SMn_anox"].quantile(0.75)), 4)],
        equal_weighted_fold_med_of_ratios=round(float(eq_wbs["_mn_fold_raw"].median()), 1),
        equal_weighted_wb_gt_epa005=int((eq_wbs["med_SMn_anox"] > 0.05).sum()),
        equal_weighted_wb_gt_who008=int((eq_wbs["med_SMn_anox"] > 0.08).sum()),
        guild_silic_eq_mn_anox=round(float(eq_sil["med_SMn_anox"].median()), 4),
        guild_silic_eq_mn_iqr=[round(float(eq_sil["med_SMn_anox"].quantile(0.25)), 4), round(float(eq_sil["med_SMn_anox"].quantile(0.75)), 4)],
        guild_silic_eq_fe_anox=round(float(eq_sil["med_SFe_anox"].median()), 4),
        guild_silic_eq_fe_iqr=[round(float(eq_sil["med_SFe_anox"].quantile(0.25)), 4), round(float(eq_sil["med_SFe_anox"].quantile(0.75)), 4)],
        guild_carb_eq_mn_anox=round(float(eq_crb["med_SMn_anox"].median()), 4),
        guild_carb_eq_mn_iqr=[round(float(eq_crb["med_SMn_anox"].quantile(0.25)), 4), round(float(eq_crb["med_SMn_anox"].quantile(0.75)), 4)],
        guild_carb_eq_fe_anox=round(float(eq_crb["med_SFe_anox"].median()), 4),
        guild_carb_eq_fe_iqr=[round(float(eq_crb["med_SFe_anox"].quantile(0.25)), 4), round(float(eq_crb["med_SFe_anox"].quantile(0.75)), 4)],
        archives={
            src: dict(
                n_samples=int(len(g)),
                n_fe_samples=int(g["SFe_mgL"].notna().sum()),
                n_qa_clean=int(g["qa_clean"].sum()),
                n_waterbodies=int(g["waterbody"].nunique()),
                n_reservoirs=int(g[g["waterbody_type"] == "Reservoir"]["waterbody"].nunique()),
                n_waterbody_days=int(g[["waterbody", "date"]].drop_duplicates().shape[0]),
                n_station_days=int(g[["station_id", "date"]].drop_duplicates().shape[0]),
                year_min=int(min(d.year for d in g["date"])),
                year_max=int(max(d.year for d in g["date"])),
            )
            for src, g in df.groupby("source")
        },
        censoring_zero_before_avg_anox_mn005_pct=round(100.0 * float((an_all["SMn_zero_mgL"] > 0.05).mean()), 1),
        censoring_zero_before_avg_res_anox_mn005_pct=round(100.0 * float((an_res["SMn_zero_mgL"] > 0.05).mean()), 1),
    )
    (DATA / "v6_multiregion_redox_summary.json").write_text(json.dumps(syn, indent=2), encoding="utf-8")

    print("\n=== SUMMARY JSON ===")
    print(json.dumps(syn, indent=2))
    print("\n=== KEY 4-BIN SUMMARIES ===")
    show = df_sum[df_sum["scope"].isin([
        "ALL_MULTIREGION_BASINS", "ALL_RESERVOIRS_ONLY",
        "GUILD_SILICICLASTIC_CRYSTALLINE", "GUILD_CARBONATE_ALPINE",
        "ARCHIVE_VIRGINIA_LTREB_EDI", "ARCHIVE_USGS_WQP_NON_VA", "ARCHIVE_UNEP_GEMSTAT_EUROPE",
        "SENSITIVITY_QA_CLEAN_ALL",
    ])]
    print(show[["scope", "do_bin", "n_samples", "n_waterbodies", "median_SMn_mgL", "exceed_EPA_SMn_005_pct", "exceed_WHO_SMn_008_pct", "median_SFe_mgL", "exceed_EPA_SFe_030_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
