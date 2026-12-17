#!/usr/bin/env python3
"""Open-access hypolimnetic hydrochemistry (39 basins) and same-bottle Mn/Fe phase bridge.

Strictly processes ONLY open-license public archives (zero controlled-access GEMStat Limited rows):
  1. Virginia LTREB EDI (edi.198.14 / edi.455.7 / 2014–2023 metals release for SCa)
  2. USGS/EPA Water Quality Portal NWIS (pCodes 00400/00403 pH, 39086/29801/00410 Alk as mg CaCO3/L,
     00915 dissolved Ca, 00945 dissolved SO4)
  3. UNEP GEMS/Water GFQA v3 Open tier (doi:10.5281/zenodo.18459694; pH, Alk-Tot, HCO3, Ca)

Outputs (tracked in `data/`):
  - `data/v6_multiregion_redox_hydrochem.csv`: 39-row all-year contextual hypolimnetic (>= 5.0 m)
    QA- and censor-filtered chemistry ledger aligned 1:1 with `v6_multiregion_redox_waterbodies.csv`,
    with explicit `ca_fraction`, `alk_source`, and `alk_unit_note` columns.
  - `data/v6_redox_phase_bridge_va.csv`: Same-bottle Virginia LTREB hypolimnetic (>= 5.0 m)
    dissolved-to-total ratios (`SMn/TMn`, `SFe/TFe`) and exceedance parity across four DO bins
    (ALL, QA_FLAG0, BVR_only, FCR_only; 2015–2022 matched to `v6_multiregion_redox_observations.csv`).
  - `data/v6_multiregion_redox_hydrochem_summary.json`: Cross-basin Spearman correlations across the
    24 equal-weighted open basins (`n_anox >= 3` & `n_oxic >= 3`), unit-sensitivity checks (including
    converting Italian Piedmont ARPA `Alk-Tot` nominal mg/L by 50.04/61.0168 as if mg HCO3/L, and
    strictly `Ca-Dis`-only sensitivity), measured-chemistry threshold splits (`pH < 7.0` vs `>= 7.0`,
    `pH < 7.5` vs `>= 7.5`, `Ca < 20` vs `>= 20 mg L^-1`), and Virginia phase-bridge headline metrics.
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / ".v11_work" / "v6_raw_obs"
USGS_CHEM = RAW / "usgs_wqp_hydrochem"
GFQA_ZIP = RAW / "GFQA_v3.zip"
DATA = ROOT / "data"

BAD_USGS_STATUS = {"preliminary", "provisional", "rejected"}
BAD_GFQA_DQ = {"suspect", "pending review", "poor", "bad", "contamination", "estimated"}
HCO3_TO_CACO3 = 50.04 / 61.0168

USGS_SITES = [
    ("maumelle_ar",   "Lake Maumelle (AR)"),
    ("maumelle_ar2",  "Lake Maumelle (AR)"),
    ("winona_ar",     "Lake Winona (AR)"),
    ("texana_tx",     "Lake Texana (TX)"),
    ("canyon_tx",     "Canyon Lake (TX)"),
    ("corpus_tx",     "Lake Corpus Christi (TX)"),
    ("jordan_nc",     "Jordan Lake (NC)"),
    ("horsetooth_co", "Horsetooth Reservoir (CO)"),
    ("carter_co",     "Carter Lake (CO)"),
    ("koocanusa_mt",  "Lake Koocanusa (MT)"),
    ("lillinonah_ct", "Lake Lillinonah (CT)"),
    ("williams_mn",   "Williams Lake (MN)"),
]


def _jclean(obj):
    if isinstance(obj, dict):
        return {k: _jclean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_jclean(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return None if not np.isfinite(float(obj)) else float(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    return obj


def _stat_triple(s: pd.Series, ndig: int = 3) -> tuple[int, float, float, float]:
    s = pd.to_numeric(s, errors="coerce").dropna()
    if len(s) == 0:
        return 0, np.nan, np.nan, np.nan
    return (
        int(len(s)),
        round(float(s.median()), ndig),
        round(float(s.quantile(0.25)), ndig),
        round(float(s.quantile(0.75)), ndig),
    )


def build_open_hydrochem() -> tuple[pd.DataFrame, dict]:
    wb = pd.read_csv(DATA / "v6_multiregion_redox_waterbodies.csv")
    obs = pd.read_csv(DATA / "v6_multiregion_redox_observations.csv")

    chem_map: dict[str, dict] = {}

    # 1. USGS WQP NWIS
    usgs_recs = []
    for slug, wname in USGS_SITES:
        fn = USGS_CHEM / f"{slug}_chem.csv"
        if not fn.exists() or fn.stat().st_size < 100:
            continue
        df = pd.read_csv(fn, low_memory=False)
        if len(df) == 0:
            continue
        df["pc"] = df["USGSPCode"].astype(str).str.replace(".0", "", regex=False).str.zfill(5)
        zv = pd.to_numeric(df["ActivityDepthHeightMeasure/MeasureValue"], errors="coerce")
        zu = df["ActivityDepthHeightMeasure/MeasureUnitCode"].astype(str).str.lower()
        df["z"] = np.where(zu.str.contains("ft|feet"), zv * 0.3048, zv)
        df = df[df["z"] >= 5.0].copy()
        if len(df) == 0:
            continue
        stc = df["ResultStatusIdentifier"].astype(str).str.strip().str.lower() if "ResultStatusIdentifier" in df.columns else pd.Series("", index=df.index)
        vtc = df["ResultValueTypeName"].astype(str).str.strip().str.lower() if "ResultValueTypeName" in df.columns else pd.Series("", index=df.index)
        df = df[(~stc.isin(BAD_USGS_STATUS)) & (vtc != "estimated")].copy()
        val = pd.to_numeric(df["ResultMeasureValue"], errors="coerce")
        nd = df["ResultDetectionConditionText"].astype(str).str.contains("Not Detected", case=False, na=False)
        dl = pd.to_numeric(df["DetectionQuantitationLimitMeasure/MeasureValue"], errors="coerce")
        df["v"] = np.where(val.notna(), val, np.where(nd & dl.notna(), 0.5 * dl, np.nan))
        df["unit"] = df["ResultMeasure/MeasureUnitCode"].astype(str).str.lower()
        # Verify unit consistency for alkalinity (mg/L CaCO3)
        alk_mask = df["pc"].isin(["39086", "29801", "00410"]) & val.notna()
        bad_alk_u = df.loc[alk_mask & (~df["unit"].str.contains("caco3", na=False)), "unit"].unique().tolist()
        if bad_alk_u:
            raise ValueError(f"Unexpected USGS alkalinity unit in {slug}: {bad_alk_u}")
        df["date"] = pd.to_datetime(df["ActivityStartDate"], errors="coerce").dt.date
        df["z_r"] = df["z"].round(0)
        df["wb"] = wname
        df["sid"] = slug
        # Deduplicate repeated field reads at identical (station, date, z_r, pcode)
        dg = df.dropna(subset=["v", "date", "z_r"]).groupby(["wb", "sid", "date", "z_r", "pc"], as_index=False)["v"].mean()
        usgs_recs.append(dg)

    ad = pd.concat(usgs_recs, ignore_index=True) if usgs_recs else pd.DataFrame(columns=["wb", "pc", "v"])
    for wname, g in ad.groupby("wb"):
        n_ph, ph_m, ph_25, ph_75 = _stat_triple(g[g["pc"].isin(["00400", "00403"])]["v"], 3)
        n_ak, ak_m, ak_25, ak_75 = _stat_triple(g[g["pc"].isin(["39086", "29801", "00410"])]["v"], 2)
        n_ca, ca_m, ca_25, ca_75 = _stat_triple(g[g["pc"] == "00915"]["v"], 2)
        n_s4, s4_m, s4_25, s4_75 = _stat_triple(g[g["pc"] == "00945"]["v"], 2)
        chem_map[wname] = dict(
            n_pH=n_ph, pH_med=ph_m, pH_p25=ph_25, pH_p75=ph_75,
            n_Alk=n_ak, Alk_mgCaCO3_med=ak_m, Alk_p25=ak_25, Alk_p75=ak_75,
            alk_source="USGS_NWIS_CaCO3" if n_ak else "none",
            alk_unit_note="mg/L CaCO3" if n_ak else "",
            Alk_sens_ITA_hco3_mgCaCO3=ak_m,
            n_Ca=n_ca, Ca_med_mgL=ca_m, Ca_p25=ca_25, Ca_p75=ca_75,
            ca_fraction="Ca-Dis" if n_ca else "none",
            n_SO4=n_s4, SO4_med_mgL=s4_m,
            chem_archive="USGS_WQP_NWIS",
        )

    # 2. Virginia LTREB EDI (handheld pH flag-0 from edi.198.14; SCa flag-0 [2020] from edi.455.8,
    #    Metals_2014_2023.csv, doi:10.6073/pasta/584b1daf7f1541bc595aa3a9dd71a2c7, because edi.455.7 lacks SCa_mgL)
    hh = pd.read_csv(RAW / "careylab_handheld-sensors_2013_2025.csv", low_memory=False)
    hh["z"] = pd.to_numeric(hh["Depth_m"], errors="coerce")
    hh["date"] = pd.to_datetime(hh["DateTime"], errors="coerce").dt.date
    hh["z_r"] = hh["z"].round(0)
    hh = hh[(hh["Site"] == 50) & (hh["z"] >= 5.0)].copy()
    if "Flag_pH" in hh.columns:
        hh["ph_ok"] = pd.to_numeric(hh["Flag_pH"], errors="coerce").fillna(0).astype(int) == 0
    else:
        hh["ph_ok"] = True
    va23 = pd.read_csv(RAW / "careylab_MakeEMLmetals_Metals_2014_2023.csv", low_memory=False)
    va23["z"] = pd.to_numeric(va23["Depth_m"], errors="coerce")
    va23["date"] = pd.to_datetime(va23["DateTime"], errors="coerce").dt.date
    va23["z_r"] = va23["z"].round(0)
    va23 = va23[(va23["Site"] == 50) & (va23["z"] >= 5.0)].copy()
    va23["ca_ok"] = pd.to_numeric(va23.get("Flag_SCa_mgL", 0), errors="coerce").fillna(0).astype(int) == 0

    for code, wname in [("BVR", "Beaverdam Reservoir (VA)"), ("FCR", "Falling Creek Reservoir (VA)")]:
        hs = hh[(hh["Reservoir"] == code) & hh["ph_ok"]].copy()
        hs["pH"] = pd.to_numeric(hs["pH"], errors="coerce")
        ph_g = hs.dropna(subset=["pH", "date", "z_r"]).groupby(["date", "z_r"])["pH"].mean()
        vs = va23[(va23["Reservoir"] == code) & va23["ca_ok"]].copy()
        vs["SCa"] = pd.to_numeric(vs["SCa_mgL"], errors="coerce")
        ca_g = vs.dropna(subset=["SCa", "date", "z_r"]).groupby(["date", "z_r"])["SCa"].mean()
        n_ph, ph_m, ph_25, ph_75 = _stat_triple(ph_g, 3)
        n_ca, ca_m, ca_25, ca_75 = _stat_triple(ca_g, 2)
        chem_map[wname] = dict(
            n_pH=n_ph, pH_med=ph_m, pH_p25=ph_25, pH_p75=ph_75,
            n_Alk=0, Alk_mgCaCO3_med=np.nan, Alk_p25=np.nan, Alk_p75=np.nan,
            alk_source="none", alk_unit_note="", Alk_sens_ITA_hco3_mgCaCO3=np.nan,
            n_Ca=n_ca, Ca_med_mgL=ca_m, Ca_p25=ca_25, Ca_p75=ca_75,
            ca_fraction="Ca-Dis" if n_ca else "none",
            n_SO4=0, SO4_med_mgL=np.nan,
            chem_archive="Virginia_LTREB_EDI",
        )

    # 3. UNEP GEMS/Water GFQA v3 Open tier (27 European basins)
    eu_ids = set(obs[obs["source"] == "UNEP_GEMStat_GFQA_v3"]["station_id"].unique())
    with zipfile.ZipFile(GFQA_ZIP) as z:
        def load_gfqa_param(fname: str, pcodes: list[str]) -> pd.DataFrame:
            df = pd.read_csv(z.open(fname), encoding="latin1", low_memory=False)
            df = df[df["GEMS Station Number"].astype(str).isin(eu_ids) & df["Parameter Code"].isin(pcodes)].copy()
            df["z"] = pd.to_numeric(df["Depth"], errors="coerce")
            df = df[df["z"] >= 5.0].copy()
            if len(df) == 0:
                return pd.DataFrame(columns=["sid", "date", "z_r", "v", "pcode", "method"])
            dq = df["Data Quality"].astype(str).str.strip().str.lower() if "Data Quality" in df.columns else pd.Series("", index=df.index)
            df = df[~dq.isin(BAD_GFQA_DQ)].copy()
            if "Integrated Value" in df.columns:
                df = df[df["Integrated Value"].isna() | (df["Integrated Value"].astype(str).str.strip() == "")].copy()
            vf = df["Value Flags"].astype(str)
            df = df[~vf.str.contains("~", na=False)].copy()
            v = pd.to_numeric(df["Value"], errors="coerce")
            lt = df["Value Flags"].astype(str).str.contains("<", na=False)
            df["v"] = np.where(lt, 0.5 * v, v)
            df["z_r"] = df["z"].round(0)
            df["sid"] = df["GEMS Station Number"].astype(str)
            df["date"] = df["Sample Date"].astype(str).str[:10]
            df["pcode"] = df["Parameter Code"].astype(str)
            df["method"] = df["Analysis Method Code"].astype(str)
            return df.dropna(subset=["v", "z_r"])[["sid", "date", "z_r", "v", "pcode", "method"]]

        g_ph = load_gfqa_param("pH.csv", ["pH"])
        g_ak = load_gfqa_param("Alkalinity.csv", ["Alk-Tot"])
        g_hc = load_gfqa_param("Bicarbonate.csv", ["HCO3"])
        g_ca = load_gfqa_param("Calcium.csv", ["Ca-Tot", "Ca-Dis"])
        g_s4 = load_gfqa_param("Sulfur.csv", ["SO4-Dis", "SO4-Tot"])

    for _, r in wb[wb["source"] == "UNEP_GEMStat_GFQA_v3"].iterrows():
        sid = str(r["station_ids"])
        wname = str(r["waterbody"])
        ph_s = g_ph[g_ph["sid"] == sid].groupby(["date", "z_r"])["v"].mean()
        ak_s = g_ak[g_ak["sid"] == sid].groupby(["date", "z_r"])["v"].mean()
        hc_s = g_hc[g_hc["sid"] == sid].groupby(["date", "z_r"])["v"].mean() * HCO3_TO_CACO3
        ca_sub = g_ca[g_ca["sid"] == sid]
        ca_s = ca_sub.groupby(["date", "z_r"])["v"].mean()
        s4_s = g_s4[g_s4["sid"] == sid].groupby(["date", "z_r"])["v"].mean()

        n_ph, ph_m, ph_25, ph_75 = _stat_triple(ph_s, 3)
        if len(ak_s) > 0:
            n_ak, ak_m, ak_25, ak_75 = _stat_triple(ak_s, 2)
            ak_src = "GFQA_Alk-Tot"
            # Piedmont/Italian ARPA stations use method code 0 and charge balance suggests nominal mg/L
            # may correspond to mg HCO3/L rather than mg CaCO3/L; preserve nominal GFQA unit and flag sensitivity.
            is_ita_m0 = sid.startswith("ITA")
            ak_note = "Nominal mg/L CaCO3 (method 0; cation-balance note: may be mg HCO3/L)" if is_ita_m0 else "Nominal mg/L CaCO3"
            ak_sens = round(ak_m * HCO3_TO_CACO3, 2) if is_ita_m0 else ak_m
        elif len(hc_s) > 0:
            n_ak, ak_m, ak_25, ak_75 = _stat_triple(hc_s, 2)
            ak_src = "GFQA_HCO3_converted"
            ak_note = "HCO3 mg/L * 50.04/61.0168"
            ak_sens = ak_m
        else:
            n_ak, ak_m, ak_25, ak_75 = 0, np.nan, np.nan, np.nan
            ak_src, ak_note, ak_sens = "none", "", np.nan

        n_ca, ca_m, ca_25, ca_75 = _stat_triple(ca_s, 2)
        if n_ca:
            pcs = set(ca_sub["pcode"].unique())
            ca_frac = "Ca-Tot" if pcs == {"Ca-Tot"} else ("Ca-Dis" if pcs == {"Ca-Dis"} else "Ca-Tot+Ca-Dis")
        else:
            ca_frac = "none"
        n_s4, s4_m, _, _ = _stat_triple(s4_s, 2)
        chem_map[wname] = dict(
            n_pH=n_ph, pH_med=ph_m, pH_p25=ph_25, pH_p75=ph_75,
            n_Alk=n_ak, Alk_mgCaCO3_med=ak_m, Alk_p25=ak_25, Alk_p75=ak_75,
            alk_source=ak_src, alk_unit_note=ak_note,
            Alk_sens_ITA_hco3_mgCaCO3=ak_sens,
            n_Ca=n_ca, Ca_med_mgL=ca_m, Ca_p25=ca_25, Ca_p75=ca_75,
            ca_fraction=ca_frac,
            n_SO4=n_s4, SO4_med_mgL=s4_m,
            chem_archive="UNEP_GEMStat_GFQA_v3",
        )

    keep_wb = [
        "waterbody", "waterbody_type", "country", "continent", "province", "geology_guild",
        "source", "station_ids", "lat", "lon", "n_hyp", "n_oxic_ge4", "n_anox_lt1",
        "med_SMn_oxic", "med_SMn_anox", "exceed_EPA_Mn005_anox_pct", "exceed_WHO_Mn008_anox_pct",
        "med_SFe_oxic", "med_SFe_anox", "exceed_EPA_Fe030_anox_pct",
    ]
    rows = []
    for _, r in wb[keep_wb].iterrows():
        d = r.to_dict()
        d.update(chem_map.get(d["waterbody"], {}))
        rows.append(d)
    df_hc = pd.DataFrame(rows).sort_values(["source", "waterbody"]).reset_index(drop=True)
    df_hc.to_csv(DATA / "v6_multiregion_redox_hydrochem.csv", index=False)

    # Cross-basin correlations & threshold splits on the 24 equal-weighted basins (n_anox >= 3 & n_oxic >= 3)
    eq = df_hc[(df_hc["n_anox_lt1"] >= 3) & (df_hc["n_oxic_ge4"] >= 3)].copy()
    assert len(eq) == 24, f"Expected 24 equal-weighted open basins, got {len(eq)}"

    corrs = {}
    for x in ["pH_med", "Ca_med_mgL", "Alk_mgCaCO3_med", "Alk_sens_ITA_hco3_mgCaCO3", "SO4_med_mgL"]:
        corrs[x] = {}
        for y in ["med_SMn_anox", "med_SFe_anox", "exceed_EPA_Mn005_anox_pct", "exceed_EPA_Fe030_anox_pct"]:
            sub = eq[[x, y]].dropna()
            if len(sub) >= 6:
                rho, p = spearmanr(sub[x], sub[y])
                corrs[x][y] = dict(n_basins=int(len(sub)), rho=round(float(rho), 3), p_two_sided=float(f"{p:.4g}"))

    # BH-FDR q-values across the 20 exploratory Spearman correlations (5 chemistry x 4 metal endpoints)
    flat_keys, flat_p = [], []
    for x in ["pH_med", "Ca_med_mgL", "Alk_mgCaCO3_med", "Alk_sens_ITA_hco3_mgCaCO3", "SO4_med_mgL"]:
        for y in ["med_SMn_anox", "med_SFe_anox", "exceed_EPA_Mn005_anox_pct", "exceed_EPA_Fe030_anox_pct"]:
            if y in corrs[x]:
                flat_keys.append((x, y))
                flat_p.append(corrs[x][y]["p_two_sided"])
    m_tests = len(flat_p)
    if m_tests:
        order = np.argsort(flat_p)
        q_vals = np.empty(m_tests, dtype=float)
        running = 1.0
        for rank_rev in range(m_tests - 1, -1, -1):
            idx = order[rank_rev]
            running = min(running, flat_p[idx] * m_tests / (rank_rev + 1))
            q_vals[idx] = running
        for (x, y), qv in zip(flat_keys, q_vals):
            corrs[x][y]["q_bh_fdr_20"] = float(f"{qv:.4g}")

    # Strictly Ca-Dis-only sensitivity (all basins with Ca-Dis: 8 US + 1 Italian basin)
    eq_cad = eq[eq["ca_fraction"] == "Ca-Dis"][["Ca_med_mgL", "exceed_EPA_Fe030_anox_pct", "med_SFe_anox"]].dropna()
    if len(eq_cad) >= 5:
        r_d, p_d = spearmanr(eq_cad["Ca_med_mgL"], eq_cad["exceed_EPA_Fe030_anox_pct"])
        corrs["Ca_Dis_only_sensitivity"] = dict(
            n_basins=int(len(eq_cad)), rho_fe_exceed=round(float(r_d), 3), p_two_sided=float(f"{p_d:.4g}")
        )
    # US-only Ca-Dis sensitivity (excluding single-observation Italian Lago Della Serraia)
    eq_cad_us = eq[(eq["ca_fraction"] == "Ca-Dis") & (eq["source"] != "UNEP_GEMStat_GFQA_v3")][["Ca_med_mgL", "exceed_EPA_Fe030_anox_pct"]].dropna()
    if len(eq_cad_us) >= 5:
        r_du, p_du = spearmanr(eq_cad_us["Ca_med_mgL"], eq_cad_us["exceed_EPA_Fe030_anox_pct"])
        corrs["Ca_Dis_US_only_sensitivity"] = dict(
            n_basins=int(len(eq_cad_us)), rho_fe_exceed=round(float(r_du), 3), p_two_sided=float(f"{p_du:.4g}")
        )
    # Ca coverage n_Ca >= 3 sensitivity
    eq_ca3 = eq[eq["n_Ca"] >= 3][["Ca_med_mgL", "exceed_EPA_Fe030_anox_pct"]].dropna()
    if len(eq_ca3) >= 5:
        r_c3, p_c3 = spearmanr(eq_ca3["Ca_med_mgL"], eq_ca3["exceed_EPA_Fe030_anox_pct"])
        corrs["Ca_n_ge_3_sensitivity"] = dict(
            n_basins=int(len(eq_ca3)), rho_fe_exceed=round(float(r_c3), 3), p_two_sided=float(f"{p_c3:.4g}")
        )
    # Within-region / within-archive sensitivity (checking confounding by geography/archive)
    wr = {}
    for wlbl, wsub in [
        ("EU_GFQA_15", eq[eq["source"] == "UNEP_GEMStat_GFQA_v3"]),
        ("US_ALL_9", eq[eq["source"] != "UNEP_GEMStat_GFQA_v3"]),
        ("USGS_ONLY_7", eq[eq["source"] == "USGS_WQP_NWIS"]),
    ]:
        r_p, p_p = spearmanr(wsub["pH_med"], wsub["exceed_EPA_Fe030_anox_pct"])
        entry = dict(n_pH=int(len(wsub)), pH_rho_fe_exceed=round(float(r_p), 3), pH_p=float(f"{p_p:.4g}"))
        wsc = wsub.dropna(subset=["Ca_med_mgL"])
        if len(wsc) >= 5:
            r_c, p_c = spearmanr(wsc["Ca_med_mgL"], wsc["exceed_EPA_Fe030_anox_pct"])
            entry.update(n_Ca=int(len(wsc)), Ca_rho_fe_exceed=round(float(r_c), 3), Ca_p=float(f"{p_c:.4g}"))
        wr[wlbl] = entry
    corrs["within_region_sensitivity"] = wr

    def _split(mask: pd.Series) -> dict:
        g = eq[mask]
        return dict(
            n_basins=int(len(g)),
            basins=sorted(g["waterbody"].tolist()),
            med_SMn_anox=round(float(g["med_SMn_anox"].median()), 3) if len(g) else None,
            n_mn_med_gt005=int((g["med_SMn_anox"] > 0.05).sum()),
            n_mn_med_gt008=int((g["med_SMn_anox"] > 0.08).sum()),
            med_mn_exceed005_pct=round(float(g["exceed_EPA_Mn005_anox_pct"].median()), 1) if len(g) else None,
            med_SFe_anox=round(float(g["med_SFe_anox"].median()), 3) if len(g) else None,
            n_fe_med_gt030=int((g["med_SFe_anox"] > 0.30).sum()),
            med_fe_exceed030_pct=round(float(g["exceed_EPA_Fe030_anox_pct"].median()), 1) if len(g) else None,
        )

    m_ph7 = eq["pH_med"] < 7.0
    m_ph75 = eq["pH_med"] < 7.5
    eq_ca = eq[eq["Ca_med_mgL"].notna()]
    m_ca20 = eq_ca["Ca_med_mgL"] < 20.0

    _, p_mwu_fe_ca20 = mannwhitneyu(
        eq_ca.loc[m_ca20, "exceed_EPA_Fe030_anox_pct"],
        eq_ca.loc[~m_ca20, "exceed_EPA_Fe030_anox_pct"],
        alternative="two-sided",
    )
    _, p_fis_fe_ca20 = fisher_exact([
        [int((eq_ca.loc[m_ca20, "med_SFe_anox"] > 0.30).sum()), int((eq_ca.loc[m_ca20, "med_SFe_anox"] <= 0.30).sum())],
        [int((eq_ca.loc[~m_ca20, "med_SFe_anox"] > 0.30).sum()), int((eq_ca.loc[~m_ca20, "med_SFe_anox"] <= 0.30).sum())],
    ])
    _, p_fis_fe_ph7 = fisher_exact([
        [int((eq.loc[m_ph7, "med_SFe_anox"] > 0.30).sum()), int((eq.loc[m_ph7, "med_SFe_anox"] <= 0.30).sum())],
        [int((eq.loc[~m_ph7, "med_SFe_anox"] > 0.30).sum()), int((eq.loc[~m_ph7, "med_SFe_anox"] <= 0.30).sum())],
    ])

    summary = dict(
        context_scope="all_year_hypolimnetic_ge5m_dedup_station_date_zr",
        n_open_basins_total=int(len(df_hc)),
        n_open_with_pH=int(df_hc["pH_med"].notna().sum()),
        n_open_with_Ca=int(df_hc["Ca_med_mgL"].notna().sum()),
        n_open_with_Alk_or_HCO3=int(df_hc["Alk_mgCaCO3_med"].notna().sum()),
        n_eu_with_Alk_or_HCO3=int(df_hc[df_hc["source"] == "UNEP_GEMStat_GFQA_v3"]["Alk_mgCaCO3_med"].notna().sum()),
        n_eq_basins=int(len(eq)),
        n_eq_with_pH=int(eq["pH_med"].notna().sum()),
        n_eq_with_Ca=int(eq["Ca_med_mgL"].notna().sum()),
        n_eq_with_Alk=int(eq["Alk_mgCaCO3_med"].notna().sum()),
        spearman_24eq=corrs,
        threshold_splits_24eq=dict(
            pH_lt_7_0=_split(m_ph7),
            pH_ge_7_0=_split(~m_ph7),
            pH_7_0_fisher_fe_med_gt030_p=float(f"{p_fis_fe_ph7:.4g}"),
            pH_lt_7_5=_split(m_ph75),
            pH_ge_7_5=_split(~m_ph75),
            Ca_lt_20=_split(eq["Ca_med_mgL"] < 20.0),
            Ca_ge_20=_split(eq["Ca_med_mgL"] >= 20.0),
            Ca_20_mwu_fe_exceed_p=float(f"{p_mwu_fe_ca20:.4g}"),
            Ca_20_fisher_fe_med_gt030_p=float(f"{p_fis_fe_ca20:.4g}"),
        ),
        notable_transition_basins=dict(
            ingagna_it=df_hc[df_hc["waterbody"].str.contains("Ingagna", na=False)][["waterbody", "pH_med", "Alk_mgCaCO3_med", "Ca_med_mgL", "exceed_EPA_Fe030_anox_pct", "med_SFe_anox", "exceed_EPA_Mn005_anox_pct"]].to_dict("records")[0],
            texana_tx=df_hc[df_hc["waterbody"].str.contains("Texana", na=False)][["waterbody", "pH_med", "Alk_mgCaCO3_med", "Ca_med_mgL", "exceed_EPA_Fe030_anox_pct", "med_SFe_anox", "exceed_EPA_Mn005_anox_pct"]].to_dict("records")[0],
            horsetooth_co=df_hc[df_hc["waterbody"].str.contains("Horsetooth", na=False)][["waterbody", "n_anox_lt1", "pH_med", "Alk_mgCaCO3_med", "Ca_med_mgL"]].to_dict("records")[0],
            carter_co=df_hc[df_hc["waterbody"].str.contains("Carter", na=False)][["waterbody", "n_anox_lt1", "pH_med", "Alk_mgCaCO3_med", "Ca_med_mgL"]].to_dict("records")[0],
        ),
    )
    return df_hc, summary


def build_va_phase_bridge() -> tuple[pd.DataFrame, dict]:
    """Same-bottle dissolved-to-total Mn & Fe ratios across DO regimes (Virginia LTREB EDI, 2015–2022)."""
    met = pd.read_csv(RAW / "careylab_MakeEMLmetals_Metals_2014_2022.csv", low_memory=False)
    hh = pd.read_csv(RAW / "careylab_handheld-sensors_2013_2025.csv", low_memory=False)

    met["date"] = pd.to_datetime(met["DateTime"], errors="coerce").dt.date
    met["z"] = pd.to_numeric(met["Depth_m"], errors="coerce")
    met = met[(met["Site"] == 50) & (met["z"] >= 5.0)].copy()
    met["z_r"] = met["z"].round(0)
    for c in ["TMn_mgL", "SMn_mgL", "TFe_mgL", "SFe_mgL"]:
        met[c] = pd.to_numeric(met[c], errors="coerce")
    for c in ["Flag_TMn_mgL", "Flag_SMn_mgL", "Flag_TFe_mgL", "Flag_SFe_mgL"]:
        met[c] = pd.to_numeric(met[c], errors="coerce").fillna(0).astype(int)
    met["qa_mn"] = (met["Flag_TMn_mgL"] == 0) & (met["Flag_SMn_mgL"] == 0)
    met["qa_fe"] = (met["Flag_TFe_mgL"] == 0) & (met["Flag_SFe_mgL"] == 0)

    hh["date"] = pd.to_datetime(hh["DateTime"], errors="coerce").dt.date
    hh["z"] = pd.to_numeric(hh["Depth_m"], errors="coerce")
    hh = hh[(hh["Site"] == 50) & (hh["z"] >= 5.0)].copy()
    hh["z_r"] = hh["z"].round(0)
    hh["DO_mgL"] = pd.to_numeric(hh["DO_mgL"], errors="coerce")
    hh["qa_do"] = pd.to_numeric(hh.get("Flag_DO_mgL", 0), errors="coerce").fillna(0).astype(int) == 0

    # Compute dissolved/total ratios on each individual same-bottle row BEFORE grouping to (Reservoir, date, z_r)
    met["row_rmn"] = np.where((met["TMn_mgL"] > 0.001) & met["SMn_mgL"].notna(), met["SMn_mgL"] / met["TMn_mgL"], np.nan)
    met["row_rfe"] = np.where((met["TFe_mgL"] > 0.001) & met["SFe_mgL"].notna(), met["SFe_mgL"] / met["TFe_mgL"], np.nan)
    mg = met.groupby(["Reservoir", "date", "z_r"], as_index=False).agg(
        TMn=("TMn_mgL", "mean"), SMn=("SMn_mgL", "mean"),
        TFe=("TFe_mgL", "mean"), SFe=("SFe_mgL", "mean"),
        rmn=("row_rmn", "mean"), rfe=("row_rfe", "mean"),
        n_rows=("TMn_mgL", "count"),
        qa_mn=("qa_mn", "min"), qa_fe=("qa_fe", "min"),
    )
    hg = hh.groupby(["Reservoir", "date", "z_r"], as_index=False).agg(DO_mgL=("DO_mgL", "mean"), qa_do=("qa_do", "min"))
    j = mg.merge(hg, on=["Reservoir", "date", "z_r"], how="inner").dropna(subset=["DO_mgL"])
    n_multi_row_groups = int((j["n_rows"] > 1).sum())

    bins = [
        ("DO >= 4.0", 4.0, 99.0),
        ("2.0 <= DO < 4.0", 2.0, 4.0),
        ("1.0 <= DO < 2.0", 1.0, 2.0),
        ("DO < 1.0 (Anoxia)", -1.0, 1.0),
    ]
    rows = []
    for scope, sub in [
        ("ALL_VA_LTREB", j),
        ("QA_FLAG0_VA", j[j["qa_mn"] & j["qa_fe"] & j["qa_do"]]),
        ("BVR_UNMANAGED", j[j["Reservoir"] == "BVR"]),
        ("FCR_HOX_MANAGED", j[j["Reservoir"] == "FCR"]),
    ]:
        for blab, lo, hi in bins:
            g = sub[(sub["DO_mgL"] >= lo) & (sub["DO_mgL"] < hi)]
            gm = g[g["rmn"].notna()]
            gf = g[g["rfe"].notna()]
            rm = gm["rmn"]
            rf = gf["rfe"]
            rows.append(dict(
                scope=scope,
                do_bin=blab,
                n_mn=int(len(gm)),
                mn_ratio_med=round(float(rm.median()), 3) if len(rm) else np.nan,
                mn_ratio_p25=round(float(rm.quantile(0.25)), 3) if len(rm) else np.nan,
                mn_ratio_p75=round(float(rm.quantile(0.75)), 3) if len(rm) else np.nan,
                tmn_gt005_pct=round(100.0 * float((gm["TMn"] > 0.05).mean()), 1) if len(gm) else np.nan,
                smn_gt005_pct=round(100.0 * float((gm["SMn"] > 0.05).mean()), 1) if len(gm) else np.nan,
                n_fe=int(len(gf)),
                fe_ratio_med=round(float(rf.median()), 3) if len(rf) else np.nan,
                fe_ratio_p25=round(float(rf.quantile(0.25)), 3) if len(rf) else np.nan,
                fe_ratio_p75=round(float(rf.quantile(0.75)), 3) if len(rf) else np.nan,
                tfe_gt030_pct=round(100.0 * float((gf["TFe"] > 0.30).mean()), 1) if len(gf) else np.nan,
                sfe_gt030_pct=round(100.0 * float((gf["SFe"] > 0.30).mean()), 1) if len(gf) else np.nan,
            ))
    df_pb = pd.DataFrame(rows)
    df_pb.to_csv(DATA / "v6_redox_phase_bridge_va.csv", index=False)

    pb_all = df_pb[df_pb["scope"] == "ALL_VA_LTREB"].set_index("do_bin")
    pb_bvr = df_pb[df_pb["scope"] == "BVR_UNMANAGED"].set_index("do_bin")
    pb_fcr = df_pb[df_pb["scope"] == "FCR_HOX_MANAGED"].set_index("do_bin")
    pb_qa = df_pb[df_pb["scope"] == "QA_FLAG0_VA"].set_index("do_bin")
    an_all = j[j["DO_mgL"] < 1.0]
    pb_syn = dict(
        source="Virginia LTREB EDI (edi.198.14 / edi.455.7; 2015–2022, Site 50, raw depth >= 5.0 m, total > 0.001 mg L^-1; ratios computed per individual metal sample row before averaging onto unique (Reservoir, date, rounded-1 m depth) keys)",
        qa_note="QA_FLAG0_VA enforces Flag_TMn==0, Flag_SMn==0, Flag_TFe==0, Flag_SFe==0, and Flag_DO_mgL==0.",
        n_multi_row_groups=n_multi_row_groups,
        anox_mn_gt102_n=int((an_all["rmn"] > 1.02).sum()),
        anox_mn_gt105_n=int((an_all["rmn"] > 1.05).sum()),
        anox_mn_max=round(float(an_all["rmn"].max()), 3),
        anox_fe_gt102_n=int((an_all["rfe"] > 1.02).sum()),
        anox_fe_max=round(float(an_all["rfe"].max()), 3),
        caveat="Ratios are reported unclipped. While the anoxic SMn/TMn upper quartile (1.005) lies just above 1.00, upper-tail values exceed 1.02 in a subset of pairs (reflecting combined analytical, filtration, acid-digestion, and sub-sampling/field-contamination variability rather than solely instrumental precision). Derived in two soft-water crystalline reservoirs; provides qualitative context for unfiltered total-metal series without pooling phases.",
        n_total_mn_pairs=int(pb_all["n_mn"].sum()),
        n_qa0_mn_pairs=int(pb_qa["n_mn"].sum()),
        oxic_mn_ratio_med=float(pb_all.loc["DO >= 4.0", "mn_ratio_med"]),
        oxic_mn_ratio_iqr=[float(pb_all.loc["DO >= 4.0", "mn_ratio_p25"]), float(pb_all.loc["DO >= 4.0", "mn_ratio_p75"])],
        anox_n_mn=int(pb_all.loc["DO < 1.0 (Anoxia)", "n_mn"]),
        anox_mn_ratio_med=float(pb_all.loc["DO < 1.0 (Anoxia)", "mn_ratio_med"]),
        anox_mn_ratio_iqr=[float(pb_all.loc["DO < 1.0 (Anoxia)", "mn_ratio_p25"]), float(pb_all.loc["DO < 1.0 (Anoxia)", "mn_ratio_p75"])],
        anox_qa0_mn_ratio_med=float(pb_qa.loc["DO < 1.0 (Anoxia)", "mn_ratio_med"]),
        anox_bvr_mn_ratio_med=float(pb_bvr.loc["DO < 1.0 (Anoxia)", "mn_ratio_med"]),
        anox_fcr_mn_ratio_med=float(pb_fcr.loc["DO < 1.0 (Anoxia)", "mn_ratio_med"]),
        anox_tmn_gt005_pct=float(pb_all.loc["DO < 1.0 (Anoxia)", "tmn_gt005_pct"]),
        anox_smn_gt005_pct=float(pb_all.loc["DO < 1.0 (Anoxia)", "smn_gt005_pct"]),
        oxic_fe_ratio_med=float(pb_all.loc["DO >= 4.0", "fe_ratio_med"]),
        oxic_tfe_gt030_pct=float(pb_all.loc["DO >= 4.0", "tfe_gt030_pct"]),
        oxic_sfe_gt030_pct=float(pb_all.loc["DO >= 4.0", "sfe_gt030_pct"]),
        anox_fe_ratio_med=float(pb_all.loc["DO < 1.0 (Anoxia)", "fe_ratio_med"]),
        anox_fe_ratio_iqr=[float(pb_all.loc["DO < 1.0 (Anoxia)", "fe_ratio_p25"]), float(pb_all.loc["DO < 1.0 (Anoxia)", "fe_ratio_p75"])],
        anox_bvr_fe_ratio_med=float(pb_bvr.loc["DO < 1.0 (Anoxia)", "fe_ratio_med"]),
        anox_fcr_fe_ratio_med=float(pb_fcr.loc["DO < 1.0 (Anoxia)", "fe_ratio_med"]),
    )
    return df_pb, pb_syn


def main() -> None:
    df_hc, hc_syn = build_open_hydrochem()
    df_pb, pb_syn = build_va_phase_bridge()
    out = _jclean(dict(open_hydrochem=hc_syn, va_phase_bridge=pb_syn))
    (DATA / "v6_multiregion_redox_hydrochem_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("=== OPEN 39-BASIN HYDROCHEM SUMMARY ===")
    print(f"  39 basins: pH={hc_syn['n_open_with_pH']}/39, Ca={hc_syn['n_open_with_Ca']}/39, Alk/HCO3={hc_syn['n_open_with_Alk_or_HCO3']}/39 (EU={hc_syn['n_eu_with_Alk_or_HCO3']}/27)")
    print(f"  24 eq-wt:  pH={hc_syn['n_eq_with_pH']}/24, Ca={hc_syn['n_eq_with_Ca']}/24, Alk/HCO3={hc_syn['n_eq_with_Alk']}/24")
    print("  Spearman (pH vs Fe>0.30):", hc_syn["spearman_24eq"]["pH_med"]["exceed_EPA_Fe030_anox_pct"])
    print("  Spearman (pH vs Mn>0.05):", hc_syn["spearman_24eq"]["pH_med"]["exceed_EPA_Mn005_anox_pct"])
    print("  Spearman (Ca vs Fe>0.30):", hc_syn["spearman_24eq"]["Ca_med_mgL"]["exceed_EPA_Fe030_anox_pct"])
    print("  Spearman (Ca vs Mn>0.05):", hc_syn["spearman_24eq"]["Ca_med_mgL"]["exceed_EPA_Mn005_anox_pct"])
    print("  Spearman (Alk vs Fe>0.30):", hc_syn["spearman_24eq"]["Alk_mgCaCO3_med"]["exceed_EPA_Fe030_anox_pct"])
    print("  Spearman (Alk_ITA_HCO3_sens vs Fe>0.30):", hc_syn["spearman_24eq"]["Alk_sens_ITA_hco3_mgCaCO3"]["exceed_EPA_Fe030_anox_pct"])
    sp = hc_syn["threshold_splits_24eq"]
    print(f"  Ca<20 ({sp['Ca_lt_20']['n_basins']}): Fe>0.30 {sp['Ca_lt_20']['n_fe_med_gt030']}/{sp['Ca_lt_20']['n_basins']} vs Ca>=20 ({sp['Ca_ge_20']['n_basins']}): {sp['Ca_ge_20']['n_fe_med_gt030']}/{sp['Ca_ge_20']['n_basins']} (Fisher P={sp['Ca_20_fisher_fe_med_gt030_p']}, MWU P={sp['Ca_20_mwu_fe_exceed_p']})")
    print(f"  pH<7.0 ({sp['pH_lt_7_0']['n_basins']}): Fe>0.30 {sp['pH_lt_7_0']['n_fe_med_gt030']}/{sp['pH_lt_7_0']['n_basins']} vs pH>=7.0 ({sp['pH_ge_7_0']['n_basins']}): {sp['pH_ge_7_0']['n_fe_med_gt030']}/{sp['pH_ge_7_0']['n_basins']} (Fisher P={sp['pH_7_0_fisher_fe_med_gt030_p']})")
    print("\n=== VA PHASE BRIDGE ===")
    print(df_pb[df_pb["scope"] == "ALL_VA_LTREB"][["do_bin", "n_mn", "mn_ratio_med", "tmn_gt005_pct", "smn_gt005_pct", "fe_ratio_med", "tfe_gt030_pct", "sfe_gt030_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
