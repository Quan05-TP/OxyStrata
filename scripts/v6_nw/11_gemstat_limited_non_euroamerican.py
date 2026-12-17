#!/usr/bin/env python3
"""Aggregate controlled-access UNEP GEMStat (2017) non-Euro-American hypolimnetic Mn/Fe screening.

DATA-POLICY & ANTI-REDISTRIBUTION CONTRACT (UNEP GEMStat Declaration of the Data User, Clause 1):
  - Controlled-access GEMS/Water observations (`GEMS-Water_data_request.zip`, extracted locally under
    gitignored `.v11_work/gemstat_received/`) are NEVER copied, redistributed, or exported at
    observation/sample level into tracked repository directories (`data/`).
  - Tracked outputs under `data/v6_gemstat_limited_*` contain EXCLUSIVELY aggregated summary
    statistics (screening counts, DO-bin medians/IQRs/exceedance rates, year ranges, and
    basin-level median hydrochemistry) with strict small-cell suppression (`n < 3` yields `null`/NaN
    for all summary values, exceedances, IQRs, and month distributions, and singleton bins are
    excluded from pooled anoxic summaries to prevent subtraction-based reconstruction).
  - Because raw GEMStat Limited rows cannot be redistributed, the primary public, zero-download
    observation-level pure-dissolved cohort (`data/v6_multiregion_redox_observations.csv`,
    39 North American & European basins, N = 2,467) remains strictly separate and untouched.

SCIENTIFIC & PHASE-SEPARATION CONTRACT:
  - Filtered pure-dissolved series (`Mn-Dis`, `Fe-Dis`; 0.45 um) are strictly separated from
    unfiltered acid-digested total series (`Mn-Tot`, `Fe-Tot`); the two chemical phases are never
    pooled into a single response curve.
  - Identical raw depth filter (`Depth >= 5.0 m` prior to aggregation), unique `(station_id, date,
    rounded-1 m depth)` key averaging, `0.5 * DL` baseline with exact zero-before-averaging
    censoring sensitivity, and archive-specific QA filtering (`Data Quality` not in {suspect,
    pending review, poor, bad, contamination, estimated}, `Integrated Value` null, non-estimated
    `Value Flags`, and physical `0 <= DO <= 25 mg L^-1` rejecting suspected `% saturation` entries).
  - Both Mn-conditioned common-support joins (Mn + DO, left-join Fe) and Fe-independent Fe + DO
    screening are reported explicitly; the `O2-Dis-Sat` file is also audited without automatic
    conversion into `O2-Dis`.
  - Hydrochemical context (`pH`, `Alk-Tot`, `Ca-Dis`, `SO4-Dis`, `TEMP`) enforces full
    `row_qa_clean` + `0.5 * DL` censoring and represents all-year hypolimnetic (`>= 5.0 m`)
    basin-context medians (not matched to individual anoxic metal samples).
  - Station-level exclusions (unconfirmed by data providers; documented in screening ledger):
      * AUS00006 (Mount Bold Reservoir, AU): narrative specifies a 5 m integrated sample.
      * IDN00016 (Jatiluhur Reservoir, ID): suspected stage-elevation datum anomaly (warm, well-
        oxygenated waters indistinguishable from 0 m surface readings at nominal 96-98 m).
      * CHL00997 / CHL00998 (Lago Chungara, CL): paired O2-Dis rows equal zero across all sampled
        depths and are flagged `Data Quality = Suspect` (suspected sensor/recording artifact).
      * CHL02062 / CHL02070 (Lagos Chapo / Todos los Santos, CL): conservative whole-station
        exclusion because unflagged percent-saturation values are co-reported under `O2-Dis` with
        unit `mg/l` alongside undefined metal method code `0` (2 oxic pairs each would otherwise
        remain after the physical DO <= 25 filter).
      * MAR00003 (Al Massira Dam, MA): one `Pending review` DO > 25 mg L^-1 outlier excluded by the
        QA/physical gate; its single (`n = 1 < 3`) anoxic paired observation is retained only in
        station counts with all summary values suppressed.
  - Within-reservoir association tests report BOTH row-level and sampling-date-averaged
    (collapsing repeated depths per date) exploratory Spearman/Mann-Whitney statistics plus
    1,000-draw year-block bootstrap 95% CIs on the anoxic-minus-oxic median Mn difference.
"""
from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
WORK = ROOT / ".v11_work"
GEM_DIR = WORK / "gemstat_received"
RAW_OBS = WORK / "v6_raw_obs"

BAD_DQ = {"suspect", "pending review", "poor", "bad", "contamination", "estimated"}
MIN_CELL_N = 3  # Strict small-cell suppression threshold for Clause 1 compliance


def _clean_json(obj):
    if isinstance(obj, dict):
        return {k: _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return None if not np.isfinite(float(obj)) else float(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    return obj


def _rd(fn: str) -> pd.DataFrame:
    return pd.read_csv(GEM_DIR / fn, encoding="latin1", low_memory=False)


def _prep(df: pd.DataFrame, kind: str = "metal") -> pd.DataFrame:
    x = df.copy()
    x["sid"] = x["GEMS Station Number"].astype(str).str.strip()
    x["z"] = pd.to_numeric(x["Depth"], errors="coerce")
    x["z_r"] = x["z"].round(0)
    x["date"] = pd.to_datetime(x["Sample Date"], errors="coerce").dt.date
    x["val_raw"] = pd.to_numeric(x["Value"], errors="coerce")
    vf = x["Value Flags"].astype(str).str.strip()
    x["is_lt"] = vf.str.contains("<", na=False)
    x["is_est_flag"] = vf.str.contains("~", na=False)
    u = x["Unit"].astype(str).str.strip().str.lower()
    if kind == "alk":
        sc = np.where(u.str.contains("me/l"), 50.04, 1.0)
    elif kind == "metal":
        sc = np.where(u.str.contains(r"ug|µg|μg|\xb5g", regex=True), 1e-3, 1.0)
    else:
        sc = 1.0
    x["val_half"] = np.where(x["is_lt"], 0.5 * x["val_raw"], x["val_raw"]) * sc
    x["val_zero"] = np.where(x["is_lt"], 0.0, x["val_raw"]) * sc
    if kind == "do":
        x["phys_ok"] = x["val_raw"].notna() & (x["val_raw"] >= 0.0) & (x["val_raw"] <= 25.0)
    elif kind == "ph":
        x["phys_ok"] = x["val_raw"].notna() & (x["val_raw"] >= 0.0) & (x["val_raw"] <= 14.0)
    elif kind == "temp":
        x["phys_ok"] = x["val_raw"].notna() & (x["val_raw"] >= -2.0) & (x["val_raw"] <= 45.0)
    else:
        x["phys_ok"] = x["val_raw"].notna() & (x["val_raw"] >= 0.0)
    dq = x["Data Quality"].astype(str).str.strip().str.lower()
    integ = x["Integrated Value"].astype(str).str.strip().str.lower()
    x["dq_ok"] = (~dq.isin(BAD_DQ)) & (~x["is_est_flag"])
    x["integ_ok"] = x["Integrated Value"].isna() | (integ == "") | (integ == "nan")
    x["row_qa_clean"] = x["dq_ok"] & x["integ_ok"] & x["phys_ok"]
    return x


def _pair_station(
    sid: str,
    o2: pd.DataFrame,
    mn: pd.DataFrame,
    fe: pd.DataFrame,
    qa_only: bool = True,
) -> tuple[pd.DataFrame, int]:
    """Return Mn-conditioned paired unique (date, z_r) records at raw z >= 5.0 m, plus QA drop count."""
    so = o2[(o2["sid"] == sid) & (o2["z"] >= 5.0)].dropna(subset=["date", "z_r", "val_half"])
    sm = mn[(mn["sid"] == sid) & (mn["z"] >= 5.0)].dropna(subset=["date", "z_r", "val_half"])
    sf = fe[(fe["sid"] == sid) & (fe["z"] >= 5.0)].dropna(subset=["date", "z_r", "val_half"])

    def _agg(d_o, d_m, d_f):
        go = d_o.groupby(["date", "z_r"], as_index=False).agg(
            DO_mgL=("val_half", "mean"), do_z=("z", "mean"), do_qa=("row_qa_clean", "min")
        )
        gm = d_m.groupby(["date", "z_r"], as_index=False).agg(
            Mn_mgL=("val_half", "mean"),
            Mn_zero_mgL=("val_zero", "mean"),
            mn_cens=("is_lt", "max"),
            mn_z=("z", "mean"),
            mn_qa=("row_qa_clean", "min"),
            method=("Analysis Method Code", lambda s: "|".join(sorted(set(s.astype(str))))),
        )
        gf = d_f.groupby(["date", "z_r"], as_index=False).agg(
            Fe_mgL=("val_half", "mean"),
            Fe_zero_mgL=("val_zero", "mean"),
            fe_cens=("is_lt", "max"),
            fe_qa=("row_qa_clean", "min"),
        )
        p = gm.merge(go, on=["date", "z_r"], how="inner").merge(gf, on=["date", "z_r"], how="left")
        p["qa_clean"] = p["do_qa"] & p["mn_qa"] & p["fe_qa"].astype("boolean").fillna(True).astype(bool)
        p["depth_m"] = 0.5 * (p["mn_z"] + p["do_z"])
        return p

    p_all = _agg(so, sm, sf)
    if not qa_only:
        return p_all, 0
    p_clean = _agg(so[so["row_qa_clean"]], sm[sm["row_qa_clean"]], sf[sf["row_qa_clean"]])
    return p_clean, len(p_all) - len(p_clean)


def _pair_fe_only(sid: str, o2: pd.DataFrame, fe: pd.DataFrame) -> pd.DataFrame:
    """Fe-independent (Fe + DO) pairing at raw z >= 5.0 m, QA-clean."""
    so = o2[(o2["sid"] == sid) & (o2["z"] >= 5.0) & o2["row_qa_clean"]].dropna(subset=["date", "z_r", "val_half"])
    sf = fe[(fe["sid"] == sid) & (fe["z"] >= 5.0) & fe["row_qa_clean"]].dropna(subset=["date", "z_r", "val_half"])
    go = so.groupby(["date", "z_r"], as_index=False).agg(DO_mgL=("val_half", "mean"))
    gf = sf.groupby(["date", "z_r"], as_index=False).agg(Fe_mgL=("val_half", "mean"), Fe_zero_mgL=("val_zero", "mean"))
    return gf.merge(go, on=["date", "z_r"], how="inner")


def _summarize_bins(
    df: pd.DataFrame,
    scope: str,
    phase: str,
    country: str,
    continent: str,
    wb_type: str,
) -> list[dict]:
    bins = [
        ("DO >= 4.0", 4.0, 99.0, 6.5),
        ("2.0 <= DO < 4.0", 2.0, 4.0, 3.0),
        ("1.0 <= DO < 2.0", 1.0, 2.0, 1.5),
        ("DO < 1.0 (Anoxia)", -1.0, 1.0, 0.5),
        ("DO < 0.5 (Severe Anoxia)", -1.0, 0.5, 0.25),
    ]
    out = []
    for blab, lo, hi, mid in bins:
        g = df[(df["DO_mgL"] >= lo) & (df["DO_mgL"] < hi)]
        n_g = int(len(g))
        if n_g == 0:
            continue
        fe = g["Fe_mgL"].dropna()
        fe0 = g["Fe_zero_mgL"].dropna()
        n_fe = int(len(fe))
        mn_ok = n_g >= MIN_CELL_N
        fe_ok = n_fe >= MIN_CELL_N
        out.append(dict(
            scope=scope,
            chemical_phase=phase,
            country=country,
            continent=continent,
            waterbody_type=wb_type,
            do_bin=blab,
            do_mid=mid,
            n_samples=n_g,
            n_waterbodies=int(g["station_id"].nunique()) if "station_id" in g.columns else 1,
            suppressed_small_cell=not mn_ok,
            year_min=int(min(d.year for d in g["date"])) if mn_ok else np.nan,
            year_max=int(max(d.year for d in g["date"])) if mn_ok else np.nan,
            median_Mn_mgL=round(float(g["Mn_mgL"].median()), 4) if mn_ok else np.nan,
            iqr_Mn_p25=round(float(g["Mn_mgL"].quantile(0.25)), 4) if mn_ok else np.nan,
            iqr_Mn_p75=round(float(g["Mn_mgL"].quantile(0.75)), 4) if mn_ok else np.nan,
            median_Mn_zero_mgL=round(float(g["Mn_zero_mgL"].median()), 4) if mn_ok else np.nan,
            exceed_EPA_Mn_005_pct=round(100.0 * float((g["Mn_mgL"] > 0.05).mean()), 1) if mn_ok else np.nan,
            exceed_WHO_Mn_008_pct=round(100.0 * float((g["Mn_mgL"] > 0.08).mean()), 1) if mn_ok else np.nan,
            exceed_EPA_Mn_005_zero_pct=round(100.0 * float((g["Mn_zero_mgL"] > 0.05).mean()), 1) if mn_ok else np.nan,
            mn_cens_pct=round(100.0 * float(g["mn_cens"].mean()), 1) if mn_ok else np.nan,
            n_fe_samples=n_fe,
            median_Fe_mgL=round(float(fe.median()), 4) if fe_ok else np.nan,
            iqr_Fe_p25=round(float(fe.quantile(0.25)), 4) if fe_ok else np.nan,
            iqr_Fe_p75=round(float(fe.quantile(0.75)), 4) if fe_ok else np.nan,
            exceed_EPA_Fe_030_pct=round(100.0 * float((fe > 0.30).mean()), 1) if fe_ok else np.nan,
            exceed_EPA_Fe_030_zero_pct=round(100.0 * float((fe0 > 0.30).mean()), 1) if fe_ok else np.nan,
        ))
    return out


def _year_block_boot_diff(dfp: pd.DataFrame, col: str = "Mn_mgL", n_boot: int = 2000, seed: int = 42) -> list[float] | None:
    """Year-cluster bootstrap 95% CI for (median[DO<1] - median[DO>=4])."""
    d = dfp.copy()
    d["yr"] = [x.year for x in d["date"]]
    yrs = np.array(sorted(d["yr"].unique()))
    if len(yrs) < 4:
        return None
    by_yr = {y: d[d["yr"] == y] for y in yrs}
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        pick = rng.choice(yrs, size=len(yrs), replace=True)
        samp = pd.concat([by_yr[y] for y in pick], ignore_index=True)
        an = samp[samp["DO_mgL"] < 1.0][col].dropna()
        ox = samp[samp["DO_mgL"] >= 4.0][col].dropna()
        if len(an) >= 2 and len(ox) >= 2:
            diffs.append(float(an.median() - ox.median()))
    if len(diffs) < 200:
        return None
    return [round(float(np.quantile(diffs, 0.025)), 4), round(float(np.quantile(diffs, 0.975)), 4)]


def main() -> None:
    if not GEM_DIR.is_dir():
        raise SystemExit(
            f"Missing local controlled-access GEMStat folder: {GEM_DIR}\n"
            "Request the dataset from UNEP GEMS/Water Data Centre (gemstat.org) after signing "
            "the Declaration of the Data User, then extract `GEMS-Water_data_request.zip` here."
        )

    st = pd.read_excel(GEM_DIR / "GEMS-Water_data_request.xls", sheet_name="Station_Metadata")
    st["sid"] = st["GEMS Station Number"].astype(str).str.strip()
    o2 = _prep(_rd("Dissolved_Oxygen_Concentration.csv"), kind="do")
    o2s = _prep(_rd("Dissolved_Oxygen_Saturation.csv"), kind="metal")
    mnd = _prep(_rd("Manganese_Dissolved.csv"), kind="metal")
    fed = _prep(_rd("Iron_Dissolved.csv"), kind="metal")
    mnt = _prep(_rd("Manganese_Total.csv"), kind="metal")
    fet = _prep(_rd("Iron_Total.csv"), kind="metal")
    alk = _prep(_rd("Alkalinity_Total.csv"), kind="alk")
    ph = _prep(_rd("pH.csv"), kind="ph")
    ca = _prep(_rd("Calcium_Dissolved.csv"), kind="metal")
    so4 = _prep(_rd("Sulfate_Dissolved.csv"), kind="metal")
    tmp = _prep(_rd("Water_Temperature.csv"), kind="temp")

    # Verify zero overlap with Open-tier 39-basin observation ledger
    open_obs = pd.read_csv(DATA / "v6_multiregion_redox_observations.csv")
    overlap_open = sorted(set(st["sid"]) & set(open_obs["station_id"].astype(str)))
    assert len(overlap_open) == 0, f"Unexpected overlap with Open-tier ledger: {overlap_open}"

    # Verify zero anoxic hypolimnetic dissolved Mn-Dis across ENTIRE 542-station archive
    mnd_5_sids = sorted(mnd[mnd["z"] >= 5.0]["sid"].unique().tolist())
    assert set(mnd_5_sids) == {"AUS00006", "IDN00016", "JPN00016"}, f"Unexpected Mn-Dis z>=5 stations: {mnd_5_sids}"
    anox_mnd_any_raw = 0
    for sid in mnd_5_sids:
        pa, _ = _pair_station(sid, o2, mnd, fed, qa_only=False)
        anox_mnd_any_raw += int((pa["DO_mgL"] < 1.0).sum())
    assert anox_mnd_any_raw == 0, f"Found {anox_mnd_any_raw} anoxic Mn-Dis rows!"

    mnd_all_pair = mnd.dropna(subset=["date", "z_r", "val_half"]).merge(
        o2.dropna(subset=["date", "z_r", "val_half"])[["sid", "date", "z_r", "val_half"]],
        on=["sid", "date", "z_r"],
        suffixes=("_mn", "_o2"),
    )
    anox_mnd_alldepth = int((mnd_all_pair["val_half_o2"] < 1.0).sum())

    # Audit Fe-independent screening (Fe-Dis & Fe-Tot paired directly with O2-Dis at z >= 5 m)
    o2_5_ok = o2[(o2["z"] >= 5.0) & o2["row_qa_clean"]].dropna(subset=["date", "z_r", "val_half"])
    o2_5_keys = o2_5_ok[["sid", "date", "z_r"]].drop_duplicates()
    fet_5_sids = sorted(fet[fet["z"] >= 5.0]["sid"].unique().tolist())
    fet_5_paired = fet[(fet["z"] >= 5.0) & fet["row_qa_clean"]].dropna(subset=["date", "z_r", "val_half"]).merge(
        o2_5_keys, on=["sid", "date", "z_r"], how="inner"
    )
    mnt_5_sids_set = set(mnt[mnt["z"] >= 5.0]["sid"].unique())
    fe_only_paired_sids = sorted(set(fet_5_paired["sid"].unique()) - mnt_5_sids_set)
    fe_only_chl_sids = [s for s in fe_only_paired_sids if s.startswith("CHL")]
    fe_only_other_sids = [s for s in fe_only_paired_sids if not s.startswith("CHL")]
    # Count raw O2-Dis-Sat-only Mn-Tot keys (not already having O2-Dis)
    o2s_5_keys = o2s[(o2s["z"] >= 5.0) & o2s["dq_ok"]].dropna(subset=["date", "z_r", "val_half"])[["sid", "date", "z_r"]].drop_duplicates()
    mnt_5_keys = mnt[(mnt["z"] >= 5.0) & mnt["row_qa_clean"]].dropna(subset=["date", "z_r", "val_half"])[["sid", "date", "z_r"]].drop_duplicates()
    sat_only_mnt = mnt_5_keys.merge(o2s_5_keys, on=["sid", "date", "z_r"], how="inner").merge(
        o2_5_keys.assign(_has=1), on=["sid", "date", "z_r"], how="left"
    )
    sat_only_mnt = sat_only_mnt[sat_only_mnt["_has"].isna()]

    # MAR00002 Fe-independent sensitivity (not conditioned on co-located Mn-Tot)
    mar2_fe_ind = _pair_fe_only("MAR00002", o2, fet)
    mar2_fe_ind_an = mar2_fe_ind[mar2_fe_ind["DO_mgL"] < 1.0]
    arg_fe_ind = _pair_fe_only("ARG00008", o2, fet)
    arg_fe_ind_an = arg_fe_ind[arg_fe_ind["DO_mgL"] < 1.0]

    # 1. Retained discrete Mn-conditioned stations (strictly separated by phase!)
    p_jpn_dis, drop_jpn_dis = _pair_station("JPN00016", o2, mnd, fed, qa_only=True)
    p_jpn_tot, drop_jpn_tot = _pair_station("JPN00016", o2, mnt, fet, qa_only=True)
    p_arg_tot, drop_arg_tot = _pair_station("ARG00008", o2, mnt, fet, qa_only=True)
    p_mar2_tot, drop_mar2_tot = _pair_station("MAR00002", o2, mnt, fet, qa_only=True)
    p_mar3_tot, drop_mar3_tot = _pair_station("MAR00003", o2, mnt, fet, qa_only=True)

    p_mar3_raw, _ = _pair_station("MAR00003", o2, mnt, fet, qa_only=False)
    assert len(p_mar3_raw) - len(p_mar3_tot) == 1

    for sid, dfp in [
        ("JPN00016", p_jpn_dis),
        ("JPN00016", p_jpn_tot),
        ("ARG00008", p_arg_tot),
        ("MAR00002", p_mar2_tot),
        ("MAR00003", p_mar3_tot),
    ]:
        dfp["station_id"] = sid
        assert dfp.duplicated(["date", "z_r"]).sum() == 0
        assert float(dfp["depth_m"].min()) >= 5.0
        assert float(dfp["DO_mgL"].max()) <= 25.0 and float(dfp["DO_mgL"].min()) >= 0.0

    # Check rejected candidate stations exact counts
    p_aus_raw, _ = _pair_station("AUS00006", o2, mnd, fed, qa_only=False)
    p_idn_raw, _ = _pair_station("IDN00016", o2, mnd, fed, qa_only=False)
    p_chl997_raw, _ = _pair_station("CHL00997", o2, mnt, fet, qa_only=False)
    p_chl998_raw, _ = _pair_station("CHL00998", o2, mnt, fet, qa_only=False)
    p_chl2062_raw, _ = _pair_station("CHL02062", o2, mnt, fet, qa_only=False)
    p_chl2070_raw, _ = _pair_station("CHL02070", o2, mnt, fet, qa_only=False)
    p_jor_raw, _ = _pair_station("JOR00003", o2, mnt, fet, qa_only=False)

    # Confirm exact number of CHL2062/2070 pairs remaining after DO<=25 filter (both oxic, conservatively excluded)
    p_chl2062_qa, _ = _pair_station("CHL02062", o2, mnt, fet, qa_only=True)
    p_chl2070_qa, _ = _pair_station("CHL02070", o2, mnt, fet, qa_only=True)

    ledger = [
        dict(
            stage="ARCHIVE_TOTAL", station_id="ALL_542", waterbody="All non-Euro-American GEMStat custom export stations",
            country="31 countries", continent="Africa/Asia/Oceania/Americas", waterbody_type="Lake/Reservoir",
            chemical_phase="Mn candidates (all)", status="SCREENED",
            n_raw_metal_all_depths=int(len(mnd) + len(mnt)), n_raw_metal_ge5m=int((mnd["z"] >= 5).sum() + (mnt["z"] >= 5).sum()),
            n_paired_ge5m_raw=int(len(p_jpn_dis) + len(p_aus_raw) + len(p_idn_raw) + len(p_jpn_tot) + len(p_arg_tot) + len(p_mar2_tot) + len(p_mar3_raw) + len(p_chl997_raw) + len(p_chl998_raw) + len(p_chl2062_raw) + len(p_chl2070_raw)),
            n_paired_ge5m_retained=int(len(p_jpn_dis) + len(p_jpn_tot) + len(p_arg_tot) + len(p_mar2_tot) + len(p_mar3_tot)),
            n_anox_lt1_retained=int((p_arg_tot["DO_mgL"] < 1).sum() + (p_mar2_tot["DO_mgL"] < 1).sum() + (p_mar3_tot["DO_mgL"] < 1).sum()),
            year_span=f"{min(str(mnd['Sample Date'].min())[:4], str(mnt['Sample Date'].min())[:4])}-{max(str(mnd['Sample Date'].max())[:4], str(mnt['Sample Date'].max())[:4])}",
            reason=f"542 stations (372 lake, 170 reservoir) across 31 countries; 0 overlap with 39-basin Open-tier ledger. Mn-conditioned screen; separately {len(fe_only_chl_sids)} Fe-Tot-only Chilean stations (plus {','.join(fe_only_other_sids)}, already excluded for suspected datum anomaly) lack deep Mn, and O2-Dis-Sat adds 0 new stations ({len(sat_only_mnt)} un-converted MAR00003 key).",
        ),
        dict(
            stage="DISSOLVED_CANDIDATE", station_id="JPN00016", waterbody="Lake Mashu (JP)",
            country="Japan", continent="Asia", waterbody_type="Lake",
            chemical_phase="Dissolved_0.45um", status="RETAINED_OXIC_BASELINE",
            n_raw_metal_all_depths=int((mnd["sid"] == "JPN00016").sum()),
            n_raw_metal_ge5m=int(((mnd["sid"] == "JPN00016") & (mnd["z"] >= 5)).sum()),
            n_paired_ge5m_raw=int(len(p_jpn_dis) + drop_jpn_dis),
            n_paired_ge5m_retained=int(len(p_jpn_dis)),
            n_anox_lt1_retained=0,
            year_span=f"{min(d.year for d in p_jpn_dis['date'])}-{max(d.year for d in p_jpn_dis['date'])}",
            reason="Discrete ICP-MS/ICP-AES 0.45 um filtered profiles (5-210 m, 64 Fe paired); 100% oxic (all DO > 9 mg L-1).",
        ),
        dict(
            stage="DISSOLVED_CANDIDATE", station_id="AUS00006", waterbody="Mount Bold Reservoir (AU)",
            country="Australia", continent="Oceania", waterbody_type="Reservoir",
            chemical_phase="Dissolved_0.45um", status="EXCLUDED_INTEGRATED_SURFACE",
            n_raw_metal_all_depths=int((mnd["sid"] == "AUS00006").sum()),
            n_raw_metal_ge5m=int(((mnd["sid"] == "AUS00006") & (mnd["z"] >= 5)).sum()),
            n_paired_ge5m_raw=int(len(p_aus_raw)),
            n_paired_ge5m_retained=0, n_anox_lt1_retained=0, year_span="1979-1979",
            reason="Station narrative specifies a '5m integrated sample'; all paired rows are oxic (DO > 6 mg L-1).",
        ),
        dict(
            stage="DISSOLVED_CANDIDATE", station_id="IDN00016", waterbody="Jatiluhur Reservoir (ID)",
            country="Indonesia", continent="Asia", waterbody_type="Reservoir",
            chemical_phase="Dissolved_0.45um", status="EXCLUDED_SUSPECTED_DATUM_ANOMALY",
            n_raw_metal_all_depths=int((mnd["sid"] == "IDN00016").sum()),
            n_raw_metal_ge5m=int(((mnd["sid"] == "IDN00016") & (mnd["z"] >= 5)).sum()),
            n_paired_ge5m_raw=int(len(p_idn_raw)),
            n_paired_ge5m_retained=0, n_anox_lt1_retained=0, year_span="1979-1979",
            reason="Suspected stage-elevation datum anomaly (unconfirmed by provider): nominal 96-98 m rows exhibit warm, well-oxygenated conditions (T >= 28 C, DO > 6 mg L-1) matching 0 m surface readings.",
        ),
        dict(
            stage="TOTAL_CANDIDATE", station_id="ARG00008", waterbody="San Roque Dam (AR)",
            country="Argentina", continent="South America", waterbody_type="Reservoir",
            chemical_phase="Total_Unfiltered", status="RETAINED_TOTAL_TIER",
            n_raw_metal_all_depths=int((mnt["sid"] == "ARG00008").sum()),
            n_raw_metal_ge5m=int(((mnt["sid"] == "ARG00008") & (mnt["z"] >= 5)).sum()),
            n_paired_ge5m_raw=int(len(p_arg_tot) + drop_arg_tot),
            n_paired_ge5m_retained=int(len(p_arg_tot)),
            n_anox_lt1_retained=int((p_arg_tot["DO_mgL"] < 1).sum()),
            year_span=f"{min(d.year for d in p_arg_tot['date'])}-{max(d.year for d in p_arg_tot['date'])}",
            reason="Discrete unfiltered Mn-Tot (FAAS-AAc-D-NA) & Fe-Tot (COL-TPTZ-TOT), 5-19 m, 100% Fair QA; lower-alkalinity crystalline catchment; all 8 anoxic rows in austral summer (Dec-Feb).",
        ),
        dict(
            stage="TOTAL_CANDIDATE", station_id="MAR00002", waterbody="Sidi Mohamed Ben Abdellah Dam (MA)",
            country="Morocco", continent="Africa", waterbody_type="Reservoir",
            chemical_phase="Total_Unfiltered", status="RETAINED_TOTAL_TIER",
            n_raw_metal_all_depths=int((mnt["sid"] == "MAR00002").sum()),
            n_raw_metal_ge5m=int(((mnt["sid"] == "MAR00002") & (mnt["z"] >= 5)).sum()),
            n_paired_ge5m_raw=int(len(p_mar2_tot) + drop_mar2_tot),
            n_paired_ge5m_retained=int(len(p_mar2_tot)),
            n_anox_lt1_retained=int((p_mar2_tot["DO_mgL"] < 1).sum()),
            year_span=f"{min(d.year for d in p_mar2_tot['date'])}-{max(d.year for d in p_mar2_tot['date'])}",
            reason="Discrete unfiltered Mn-Tot/Fe-Tot, 22-35 m, 100% Fair QA; hard alkaline high-SO4 catchment. Two method codes (FAAS-AAc-D-NA, ICP-AES-Xtr; provider metadata discrepancy noted). One high oxic Mn outlier retained (anoxic median unchanged; oxic median shifts 0.065 to 0.060 mg L-1 when dropped).",
        ),
        dict(
            stage="TOTAL_CANDIDATE", station_id="MAR00003", waterbody="Al Massira Dam (MA)",
            country="Morocco", continent="Africa", waterbody_type="Reservoir",
            chemical_phase="Total_Unfiltered", status="RETAINED_TOTAL_TIER_OXIC_HYPOXIC",
            n_raw_metal_all_depths=int((mnt["sid"] == "MAR00003").sum()),
            n_raw_metal_ge5m=int(((mnt["sid"] == "MAR00003") & (mnt["z"] >= 5)).sum()),
            n_paired_ge5m_raw=int(len(p_mar3_raw)),
            n_paired_ge5m_retained=int(len(p_mar3_tot)),
            n_anox_lt1_retained=int((p_mar3_tot["DO_mgL"] < 1).sum()),
            year_span=f"{min(d.year for d in p_mar3_tot['date'])}-{max(d.year for d in p_mar3_tot['date'])}",
            reason="Discrete unfiltered Mn-Tot/Fe-Tot, 8-35 m; 1 Pending-review DO > 25 mg L-1 outlier removed. Single (n = 1 < 3) anoxic paired record has all summary values suppressed and is excluded from pooled anoxic rates.",
        ),
        dict(
            stage="TOTAL_CANDIDATE", station_id="JPN00016", waterbody="Lake Mashu (JP)",
            country="Japan", continent="Asia", waterbody_type="Lake",
            chemical_phase="Total_Unfiltered", status="RETAINED_OXIC_BASELINE",
            n_raw_metal_all_depths=int((mnt["sid"] == "JPN00016").sum()),
            n_raw_metal_ge5m=int(((mnt["sid"] == "JPN00016") & (mnt["z"] >= 5)).sum()),
            n_paired_ge5m_raw=int(len(p_jpn_tot) + drop_jpn_tot),
            n_paired_ge5m_retained=int(len(p_jpn_tot)),
            n_anox_lt1_retained=0,
            year_span=f"{min(d.year for d in p_jpn_tot['date'])}-{max(d.year for d in p_jpn_tot['date'])}",
            reason="Discrete unfiltered Mn-Tot/Fe-Tot, 9-200 m; 100% oxic ultra-oligotrophic benchmark.",
        ),
        dict(
            stage="TOTAL_CANDIDATE", station_id="CHL00997;CHL00998", waterbody="Lago Chungara (CL)",
            country="Chile", continent="South America", waterbody_type="Lake",
            chemical_phase="Total_Unfiltered", status="EXCLUDED_QA_SUSPECT_DO",
            n_raw_metal_all_depths=int(mnt["sid"].isin(["CHL00997", "CHL00998"]).sum()),
            n_raw_metal_ge5m=int((mnt["sid"].isin(["CHL00997", "CHL00998"]) & (mnt["z"] >= 5)).sum()),
            n_paired_ge5m_raw=int(len(p_chl997_raw) + len(p_chl998_raw)),
            n_paired_ge5m_retained=0, n_anox_lt1_retained=0, year_span="2017-2017",
            reason="All paired O2-Dis rows equal zero across sampled depths and are flagged Data Quality = Suspect (suspected sensor/recording artifact, unconfirmed by provider); undefined metal method code 0.",
        ),
        dict(
            stage="TOTAL_CANDIDATE", station_id="CHL02062;CHL02070", waterbody="Lagos Chapo & Todos los Santos (CL)",
            country="Chile", continent="South America", waterbody_type="Lake",
            chemical_phase="Total_Unfiltered", status="EXCLUDED_CONSERVATIVE_DO_UNIT_MIXUP",
            n_raw_metal_all_depths=int(mnt["sid"].isin(["CHL02062", "CHL02070"]).sum()),
            n_raw_metal_ge5m=int((mnt["sid"].isin(["CHL02062", "CHL02070"]) & (mnt["z"] >= 5)).sum()),
            n_paired_ge5m_raw=int(len(p_chl2062_raw) + len(p_chl2070_raw)),
            n_paired_ge5m_retained=0, n_anox_lt1_retained=0, year_span="2015-2015",
            reason=f"Conservative whole-station exclusion: unflagged suspected percent-saturation values are co-reported under O2-Dis mg/l alongside undefined method code 0 ({len(p_chl2062_qa)}+{len(p_chl2070_qa)} oxic pairs would remain after DO <= 25 filtering).",
        ),
        dict(
            stage="TOTAL_CANDIDATE", station_id="AUS00006", waterbody="Mount Bold Reservoir (AU)",
            country="Australia", continent="Oceania", waterbody_type="Reservoir",
            chemical_phase="Total_Unfiltered", status="EXCLUDED_NO_PAIRED_DO",
            n_raw_metal_all_depths=int((mnt["sid"] == "AUS00006").sum()),
            n_raw_metal_ge5m=int(((mnt["sid"] == "AUS00006") & (mnt["z"] >= 5)).sum()),
            n_paired_ge5m_raw=0, n_paired_ge5m_retained=0, n_anox_lt1_retained=0, year_span="1987-1987",
            reason="Single profile (5-25 m, n = 4) lacks any same-date O2-Dis measurement.",
        ),
        dict(
            stage="TOTAL_CANDIDATE", station_id="JOR00003", waterbody="King Talal Dam (JO)",
            country="Jordan", continent="Asia", waterbody_type="Reservoir",
            chemical_phase="Total_Unfiltered", status="EXCLUDED_NO_PAIRED_DO",
            n_raw_metal_all_depths=int((mnt["sid"] == "JOR00003").sum()),
            n_raw_metal_ge5m=int(((mnt["sid"] == "JOR00003") & (mnt["z"] >= 5)).sum()),
            n_paired_ge5m_raw=int(len(p_jor_raw)), n_paired_ge5m_retained=0, n_anox_lt1_retained=0, year_span="1995-1999",
            reason="Station has 0 O2-Dis measurements at depth >= 5.0 m (only 3 surface rows).",
        ),
    ]
    df_ledger = pd.DataFrame(ledger)
    df_ledger.to_csv(DATA / "v6_gemstat_limited_screening_ledger.csv", index=False)

    # 2. Aggregate 4-bin (+ DO<0.5) summaries (ONLY pool the 2 multi-anoxic reservoirs to avoid n=1 reconstruction!)
    p_res2_tot = pd.concat([p_arg_tot, p_mar2_tot], ignore_index=True)
    sum_rows = []
    sum_rows += _summarize_bins(p_jpn_dis, "JPN00016_Lake_Mashu", "Dissolved_0.45um", "Japan", "Asia", "Lake")
    sum_rows += _summarize_bins(p_arg_tot, "ARG00008_San_Roque_Dam", "Total_Unfiltered", "Argentina", "South America", "Reservoir")
    sum_rows += _summarize_bins(p_mar2_tot, "MAR00002_Sidi_Mohamed_Ben_Abdellah_Dam", "Total_Unfiltered", "Morocco", "Africa", "Reservoir")
    sum_rows += _summarize_bins(p_mar3_tot, "MAR00003_Al_Massira_Dam", "Total_Unfiltered", "Morocco", "Africa", "Reservoir")
    sum_rows += _summarize_bins(p_res2_tot, "POOLED_SA_AFRICA_2_MULTIANOX_RESERVOIRS", "Total_Unfiltered", "Argentina;Morocco", "South America;Africa", "Reservoir")
    sum_rows += _summarize_bins(p_jpn_tot, "JPN00016_Lake_Mashu", "Total_Unfiltered", "Japan", "Asia", "Lake")
    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(DATA / "v6_gemstat_limited_non_euro_summary.csv", index=False)

    # 3. Aggregate all-year hypolimnetic hydrochemistry context (full row_qa_clean + 0.5*DL censoring!)
    def _gem_hc(sid: str, label: str, tier: str, guild: str, p_paired: pd.DataFrame) -> dict:
        def _med(df):
            s = df[(df["sid"] == sid) & (df["z"] >= 5.0) & df["row_qa_clean"]].copy()
            v = s["val_half"].dropna()
            if len(v) < MIN_CELL_N:
                return int(len(v)), np.nan, np.nan, np.nan
            return int(len(v)), round(float(v.median()), 2), round(float(v.quantile(0.25)), 2), round(float(v.quantile(0.75)), 2)

        n_ph, ph_m, ph_25, ph_75 = _med(ph)
        n_ak, ak_m, ak_25, ak_75 = _med(alk)
        n_ca, ca_m, ca_25, ca_75 = _med(ca)
        n_so, so_m, so_25, so_75 = _med(so4)
        n_tm, tm_m, _, _ = _med(tmp)

        an_dates = set(p_paired[p_paired["DO_mgL"] < 1.0]["date"])
        ts = tmp[(tmp["sid"] == sid) & tmp["row_qa_clean"]].copy()
        surf = ts[ts["z"] <= 2.0].groupby("date")["val_half"].mean()
        deep = ts[ts["z"] >= 10.0].groupby("date")["val_half"].min()
        dt_all = (surf - deep).dropna()
        dt_an = dt_all[dt_all.index.isin(an_dates)]

        an = p_paired[p_paired["DO_mgL"] < 1.0]
        an_fe = an["Fe_mgL"].dropna()
        an_mn_ok = len(an) >= MIN_CELL_N
        an_fe_ok = len(an_fe) >= MIN_CELL_N
        return dict(
            entity=label, station_or_scope=sid, tier=tier, setting=guild,
            context_scope="all_year_hypolimnetic_context", n_unit="samples", ca_fraction="Ca-Dis",
            n_ph=n_ph, pH_med=ph_m, pH_p25=ph_25, pH_p75=ph_75,
            n_alk=n_ak, alk_CaCO3_med_mgL=ak_m, alk_CaCO3_p25=ak_25, alk_CaCO3_p75=ak_75,
            n_ca=n_ca, ca_med_mgL=ca_m, ca_p25=ca_25, ca_p75=ca_75,
            n_so4=n_so, so4_med_mgL=so_m, so4_p25=so_25, so4_p75=so_75,
            n_temp=n_tm, temp_med_C=tm_m,
            dT_all_med_C=round(float(dt_all.median()), 2) if len(dt_all) >= MIN_CELL_N else np.nan,
            dT_all_p90_C=round(float(dt_all.quantile(0.90)), 2) if len(dt_all) >= 5 else np.nan,
            dT_anox_n=int(len(dt_an)),
            dT_anox_med_C=round(float(dt_an.median()), 2) if len(dt_an) >= MIN_CELL_N else np.nan,
            anox_n_mn=int(len(an)),
            anox_mn_gt005_pct=round(100.0 * float((an["Mn_mgL"] > 0.05).mean()), 1) if an_mn_ok else np.nan,
            anox_n_fe=int(len(an_fe)),
            anox_fe_gt030_pct=round(100.0 * float((an_fe > 0.30).mean()), 1) if an_fe_ok else np.nan,
        )

    hc_rows = [
        _gem_hc("ARG00008", "San Roque Dam (AR, total)", "GEMStat_Limited", "Soft-moderate crystalline", p_arg_tot),
        _gem_hc("MAR00002", "Sidi Mohamed Ben Abdellah (MA, total)", "GEMStat_Limited", "Alkaline high-SO4 carbonate", p_mar2_tot),
        _gem_hc("MAR00003", "Al Massira Dam (MA, total)", "GEMStat_Limited", "Alkaline high-SO4 carbonate", p_mar3_tot),
        _gem_hc("JPN00016", "Lake Mashu (JP, oxic diss.)", "GEMStat_Limited", "Oligotrophic volcanic (oxic)", p_jpn_dis),
    ]

    # Open-tier EU 27-basin GFQA & VA LTREB aggregate hydrochemistry (with matching QA & 0.5*DL censoring!)
    eu_sids = set(open_obs[open_obs["source"] == "UNEP_GEMStat_GFQA_v3"]["station_id"].unique())
    gfqa_zip = RAW_OBS / "GFQA_v3.zip"
    if gfqa_zip.is_file():
        eu_stats = {}
        with zipfile.ZipFile(gfqa_zip) as zf:
            for fn, pc, key in [("pH.csv", "pH", "pH"), ("Calcium.csv", "Ca-Tot", "ca"), ("Alkalinity.csv", "Alk-Tot", "alk")]:
                hits = []
                with zf.open(fn) as f:
                    for ch in pd.read_csv(f, encoding="latin1", chunksize=250_000, low_memory=False):
                        s = ch[(ch["GEMS Station Number"].astype(str).isin(eu_sids)) & (ch["Parameter Code"] == pc)]
                        if len(s):
                            cols = [c for c in ["GEMS Station Number", "Depth", "Value", "Unit", "Value Flags", "Data Quality"] if c in s.columns]
                            hits.append(s[cols])
                h = pd.concat(hits, ignore_index=True)
                h["z"] = pd.to_numeric(h["Depth"], errors="coerce")
                vr = pd.to_numeric(h["Value"], errors="coerce")
                vf = h["Value Flags"].astype(str) if "Value Flags" in h.columns else pd.Series("", index=h.index)
                is_lt = vf.str.contains("<", na=False)
                is_est = vf.str.contains("~", na=False)
                dq = h["Data Quality"].astype(str).str.strip().str.lower() if "Data Quality" in h.columns else pd.Series("", index=h.index)
                h["v"] = np.where(is_lt, 0.5 * vr, vr)
                if key == "alk":
                    u = h["Unit"].astype(str).str.lower()
                    h["v"] = np.where(u.str.contains("me/l"), h["v"] * 50.04, h["v"])
                phys = (vr >= 0) & (vr <= 14) if key == "pH" else (vr >= 0)
                h_ok = h[(h["z"] >= 5.0) & (~dq.isin(BAD_DQ)) & (~is_est) & phys]
                bm = h_ok.groupby("GEMS Station Number")["v"].median().dropna()
                eu_stats[key] = (int(len(bm)), round(float(bm.median()), 2), round(float(bm.quantile(0.25)), 2), round(float(bm.quantile(0.75)), 2))
        eu_an = open_obs[(open_obs["source"] == "UNEP_GEMStat_GFQA_v3") & (open_obs["DO_mgL"] < 1.0)]
        hc_rows.append(dict(
            entity="EU GFQA 27 basins (diss.)", station_or_scope="GFQA_v3_27stns", tier="Open_Tier",
            setting="Carbonate/Alpine/calcareous", context_scope="all_year_hypolimnetic_context",
            n_unit="basins", ca_fraction="Ca-Tot",
            n_ph=eu_stats["pH"][0], pH_med=eu_stats["pH"][1], pH_p25=eu_stats["pH"][2], pH_p75=eu_stats["pH"][3],
            n_alk=eu_stats["alk"][0], alk_CaCO3_med_mgL=eu_stats["alk"][1], alk_CaCO3_p25=eu_stats["alk"][2], alk_CaCO3_p75=eu_stats["alk"][3],
            n_ca=eu_stats["ca"][0], ca_med_mgL=eu_stats["ca"][1], ca_p25=eu_stats["ca"][2], ca_p75=eu_stats["ca"][3],
            n_so4=0, so4_med_mgL=np.nan, so4_p25=np.nan, so4_p75=np.nan,
            n_temp=0, temp_med_C=np.nan, dT_all_med_C=np.nan, dT_all_p90_C=np.nan, dT_anox_n=0, dT_anox_med_C=np.nan,
            anox_n_mn=int(len(eu_an)), anox_mn_gt005_pct=round(100.0 * float((eu_an["SMn_mgL"] > 0.05).mean()), 1),
            anox_n_fe=int(eu_an["SFe_mgL"].notna().sum()), anox_fe_gt030_pct=round(100.0 * float((eu_an["SFe_mgL"].dropna() > 0.30).mean()), 1),
        ))

    va_hh = RAW_OBS / "careylab_handheld-sensors_2013_2025.csv"
    if va_hh.is_file():
        hh = pd.read_csv(va_hh, usecols=["Reservoir", "Site", "Depth_m", "pH", "Flag_pH"], low_memory=False)
        h5 = hh[
            (hh["Site"] == 50)
            & (hh["Reservoir"].isin(["BVR", "FCR"]))
            & (pd.to_numeric(hh["Depth_m"], errors="coerce") >= 5.0)
            & (pd.to_numeric(hh["Flag_pH"], errors="coerce").fillna(0) == 0)
        ]
        vp = pd.to_numeric(h5["pH"], errors="coerce").dropna()
        va_an = open_obs[(open_obs["source"] == "Virginia_LTREB_EDI") & (open_obs["DO_mgL"] < 1.0)]
        hc_rows.append(dict(
            entity="Virginia LTREB 2 res. (diss.)", station_or_scope="LTREB_FCR_BVR", tier="Open_Tier",
            setting="Soft-water crystalline", context_scope="all_year_hypolimnetic_context",
            n_unit="samples", ca_fraction="none",
            n_ph=int(len(vp)), pH_med=round(float(vp.median()), 2), pH_p25=round(float(vp.quantile(0.25)), 2), pH_p75=round(float(vp.quantile(0.75)), 2),
            n_alk=0, alk_CaCO3_med_mgL=np.nan, alk_CaCO3_p25=np.nan, alk_CaCO3_p75=np.nan,
            n_ca=0, ca_med_mgL=np.nan, ca_p25=np.nan, ca_p75=np.nan,
            n_so4=0, so4_med_mgL=np.nan, so4_p25=np.nan, so4_p75=np.nan,
            n_temp=0, temp_med_C=np.nan, dT_all_med_C=np.nan, dT_all_p90_C=np.nan, dT_anox_n=0, dT_anox_med_C=np.nan,
            anox_n_mn=int(len(va_an)), anox_mn_gt005_pct=round(100.0 * float((va_an["SMn_mgL"] > 0.05).mean()), 1),
            anox_n_fe=int(va_an["SFe_mgL"].notna().sum()), anox_fe_gt030_pct=round(100.0 * float((va_an["SFe_mgL"].dropna() > 0.30).mean()), 1),
        ))

    df_hc = pd.DataFrame(hc_rows)
    df_hc.to_csv(DATA / "v6_gemstat_limited_hydrochem_summary.csv", index=False)

    # 4. Exploratory within-reservoir tests (row-level + sampling-date-averaged + year-block bootstrap)
    def _stats_block(dfp: pd.DataFrame, name: str) -> dict:
        ox = dfp[dfp["DO_mgL"] >= 4.0]
        an = dfp[dfp["DO_mgL"] < 1.0]
        ox_ok = len(ox) >= MIN_CELL_N
        an_ok = len(an) >= MIN_CELL_N
        an_fe = an["Fe_mgL"].dropna()
        ox_fe = ox["Fe_mgL"].dropna()
        an_fe_ok = len(an_fe) >= MIN_CELL_N
        ox_fe_ok = len(ox_fe) >= MIN_CELL_N

        # Sampling-date-averaged (collapses repeated depths within the same sampling day)
        day_df = dfp.groupby("date", as_index=False).agg(
            DO_mgL=("DO_mgL", "mean"), Mn_mgL=("Mn_mgL", "mean"), Fe_mgL=("Fe_mgL", "mean")
        )
        r_mn, p_mn = spearmanr(dfp["DO_mgL"], dfp["Mn_mgL"])
        rd_mn, pd_mn = spearmanr(day_df["DO_mgL"], day_df["Mn_mgL"])
        pf = dfp.dropna(subset=["Fe_mgL"])
        df_fe = day_df.dropna(subset=["Fe_mgL"])
        r_fe, p_fe = spearmanr(pf["DO_mgL"], pf["Fe_mgL"]) if len(pf) >= 5 else (np.nan, np.nan)
        rd_fe, pd_fe = spearmanr(df_fe["DO_mgL"], df_fe["Fe_mgL"]) if len(df_fe) >= 5 else (np.nan, np.nan)

        u_p2 = float(mannwhitneyu(an["Mn_mgL"], ox["Mn_mgL"], alternative="two-sided").pvalue) if (an_ok and ox_ok) else np.nan
        u_p2_fe = float(mannwhitneyu(an_fe, ox_fe, alternative="two-sided").pvalue) if (an_fe_ok and ox_fe_ok) else np.nan
        day_an, day_ox = day_df[day_df["DO_mgL"] < 1.0], day_df[day_df["DO_mgL"] >= 4.0]
        ud_p2 = float(mannwhitneyu(day_an["Mn_mgL"], day_ox["Mn_mgL"], alternative="two-sided").pvalue) if (len(day_an) >= 3 and len(day_ox) >= 3) else np.nan
        day_an_fe, day_ox_fe = day_an["Fe_mgL"].dropna(), day_ox["Fe_mgL"].dropna()
        ud_p2_fe = float(mannwhitneyu(day_an_fe, day_ox_fe, alternative="two-sided").pvalue) if (len(day_an_fe) >= 3 and len(day_ox_fe) >= 3) else np.nan

        fold = float(an["Mn_mgL"].median() / max(ox["Mn_mgL"].median(), 1e-4)) if (an_ok and ox_ok) else np.nan
        fe_fold = float(an_fe.median() / max(ox_fe.median(), 1e-4)) if (an_fe_ok and ox_fe_ok) else np.nan
        yb_ci = _year_block_boot_diff(dfp, "Mn_mgL") if (an_ok and ox_ok) else None
        yb_ci_fe = _year_block_boot_diff(dfp, "Fe_mgL") if (an_fe_ok and ox_fe_ok) else None

        an_months = {int(k): int(v) for k, v in pd.Series([d.month for d in an["date"]]).value_counts().sort_index().items()} if an_ok else None
        ox_months = {int(k): int(v) for k, v in pd.Series([d.month for d in ox["date"]]).value_counts().sort_index().items()} if ox_ok else None
        return dict(
            name=name,
            inference_note="Exploratory within-reservoir associations; does not represent independent basin-level replication.",
            n_total=int(len(dfp)),
            n_fe=int(len(pf)),
            n_waterbody_days=int(len(day_df)),
            n_years=int(len({d.year for d in dfp["date"]})),
            year_min=int(min(d.year for d in dfp["date"])),
            year_max=int(max(d.year for d in dfp["date"])),
            depth_min_m=round(float(dfp["depth_m"].min()), 1),
            depth_max_m=round(float(dfp["depth_m"].max()), 1),
            n_oxic=int(len(ox)),
            n_anox=int(len(an)),
            n_oxic_days=int(len(day_ox)),
            n_anox_days=int(len(day_an)),
            anox_suppressed_small_cell=not an_ok,
            oxic_Mn_med=round(float(ox["Mn_mgL"].median()), 4) if ox_ok else np.nan,
            anox_Mn_med=round(float(an["Mn_mgL"].median()), 4) if an_ok else np.nan,
            anox_Mn_fold=round(fold, 2) if np.isfinite(fold) else np.nan,
            anox_Mn_gt005_pct=round(100.0 * float((an["Mn_mgL"] > 0.05).mean()), 1) if an_ok else np.nan,
            anox_Mn_gt008_pct=round(100.0 * float((an["Mn_mgL"] > 0.08).mean()), 1) if an_ok else np.nan,
            anox_Mn_gt005_zero_pct=round(100.0 * float((an["Mn_zero_mgL"] > 0.05).mean()), 1) if an_ok else np.nan,
            oxic_Fe_med=round(float(ox_fe.median()), 4) if ox_fe_ok else np.nan,
            anox_Fe_med=round(float(an_fe.median()), 4) if an_fe_ok else np.nan,
            anox_Fe_fold=round(fe_fold, 2) if np.isfinite(fe_fold) else np.nan,
            anox_Fe_gt030_pct=round(100.0 * float((an_fe > 0.30).mean()), 1) if an_fe_ok else np.nan,
            row_spearman_DO_Mn_rho=round(float(r_mn), 3),
            row_spearman_DO_Mn_p=float(f"{p_mn:.3e}"),
            row_spearman_DO_Fe_rho=round(float(r_fe), 3) if np.isfinite(r_fe) else np.nan,
            row_spearman_DO_Fe_p=float(f"{p_fe:.3e}") if np.isfinite(p_fe) else np.nan,
            row_mwu_two_sided_Mn_p=float(f"{u_p2:.3e}") if np.isfinite(u_p2) else np.nan,
            row_mwu_two_sided_Fe_p=float(f"{u_p2_fe:.3e}") if np.isfinite(u_p2_fe) else np.nan,
            day_spearman_DO_Mn_rho=round(float(rd_mn), 3),
            day_spearman_DO_Mn_p=float(f"{pd_mn:.3e}"),
            day_spearman_DO_Fe_rho=round(float(rd_fe), 3) if np.isfinite(rd_fe) else np.nan,
            day_spearman_DO_Fe_p=float(f"{pd_fe:.3e}") if np.isfinite(pd_fe) else np.nan,
            day_mwu_two_sided_Mn_p=float(f"{ud_p2:.3e}") if np.isfinite(ud_p2) else np.nan,
            day_mwu_two_sided_Fe_p=float(f"{ud_p2_fe:.3e}") if np.isfinite(ud_p2_fe) else np.nan,
            year_block_boot95_Mn_diff_mgL=yb_ci,
            year_block_boot95_Fe_diff_mgL=yb_ci_fe,
            anox_month_counts=an_months,
            oxic_month_counts=ox_months,
        )

    # MAR00002 method-code split (provider metadata for ICP-AES-Xtr is internally inconsistent)
    mar2_methods = {}
    for meth, g in p_mar2_tot.groupby("method"):
        ox, an = g[g["DO_mgL"] >= 4.0], g[g["DO_mgL"] < 1.0]
        mar2_methods[str(meth)] = dict(
            n=int(len(g)),
            year_span=f"{min(d.year for d in g['date'])}-{max(d.year for d in g['date'])}",
            n_oxic=int(len(ox)), oxic_Mn_med=round(float(ox["Mn_mgL"].median()), 3) if len(ox) >= MIN_CELL_N else np.nan,
            n_anox=int(len(an)), anox_Mn_med=round(float(an["Mn_mgL"].median()), 3) if len(an) >= MIN_CELL_N else np.nan,
            anox_Mn_gt005_pct=round(100.0 * float((an["Mn_mgL"] > 0.05).mean()), 1) if len(an) >= MIN_CELL_N else np.nan,
        )

    # MAR00002 sensitivity dropping the single high oxic Mn outlier (> 5 mg L^-1)
    mar2_no_out = p_mar2_tot[p_mar2_tot["Mn_mgL"] < 5.0]
    ox_no = mar2_no_out[mar2_no_out["DO_mgL"] >= 4.0]
    an_no = mar2_no_out[mar2_no_out["DO_mgL"] < 1.0]
    r_no, p_no = spearmanr(mar2_no_out["DO_mgL"], mar2_no_out["Mn_mgL"])

    # ARG00008 alkalinity unit-era split (2000-2004 me/L vs 1986-2006 mg/L), QA-clean + censored
    a8 = alk[(alk["sid"] == "ARG00008") & (alk["z"] >= 5.0) & alk["row_qa_clean"]].copy()
    a8_me = a8[a8["Unit"].astype(str).str.lower().str.contains("me/l")]
    a8_mg = a8[a8["Unit"].astype(str).str.lower().str.contains("mg/l")]

    h_dir = hashlib.sha256()
    for p_item in sorted(GEM_DIR.iterdir()):
        if p_item.is_file():
            h_dir.update(p_item.name.encode("utf-8"))
            h_dir.update(p_item.read_bytes())
    bundle_sha = h_dir.hexdigest()

    an_res2 = p_res2_tot[p_res2_tot["DO_mgL"] < 1.0]
    an_res2_fe = an_res2["Fe_mgL"].dropna()
    ar_blk = _stats_block(p_arg_tot, "San Roque Dam (AR, total unfiltered)")
    ma2_blk = _stats_block(p_mar2_tot, "Sidi Mohamed Ben Abdellah Dam (MA, total unfiltered)")
    ma3_blk = _stats_block(p_mar3_tot, "Al Massira Dam (MA, total unfiltered; anoxic n<3 suppressed)")

    syn = dict(
        source_citation="United Nations Environment Programme (2017). GEMStat database of the Global Environment Monitoring System for freshwater (GEMS/Water) Programme. International Centre for Water Resources and Global Change, Koblenz. Accessed 17 December 2026. Available upon request from GEMS/Water Data Centre: gemstat.org",
        data_policy="Controlled-access (Limited tier). Aggregate statistics only with small-cell suppression (n < 3 -> null); zero observation-level records redistributed.",
        min_cell_suppression_n=MIN_CELL_N,
        local_source_bundle_sha256=bundle_sha,
        archive_screening=dict(
            n_stations_total=int(len(st)),
            n_lake_stations=int((st["Water Type"] == "Lake station").sum()),
            n_reservoir_stations=int((st["Water Type"] == "Reservoir station").sum()),
            n_countries=int(st["Country Name"].nunique()),
            overlap_with_open_39basin_ledger=0,
            n_raw_O2_dis=int(len(o2)),
            n_raw_O2_dis_ge5m=int((o2["z"] >= 5.0).sum()),
            n_raw_Mn_dis=int(len(mnd)),
            n_raw_Mn_dis_stations=int(mnd["sid"].nunique()),
            n_raw_Mn_dis_ge5m=int((mnd["z"] >= 5.0).sum()),
            n_raw_Mn_dis_ge5m_stations=len(mnd_5_sids),
            n_anox_Mn_dis_ge5m_paired=int(anox_mnd_any_raw),
            n_anox_Mn_dis_alldepth_paired=int(anox_mnd_alldepth),
            n_raw_Fe_dis=int(len(fed)),
            n_raw_Fe_dis_ge5m=int((fed["z"] >= 5.0).sum()),
            n_raw_Mn_tot=int(len(mnt)),
            n_raw_Mn_tot_stations=int(mnt["sid"].nunique()),
            n_raw_Mn_tot_ge5m=int((mnt["z"] >= 5.0).sum()),
            n_raw_Fe_tot=int(len(fet)),
            n_raw_Fe_tot_ge5m=int((fet["z"] >= 5.0).sum()),
            n_fe_tot_only_paired_stations_no_deep_mn=len(fe_only_paired_sids),
            n_fe_tot_only_chilean_stations=len(fe_only_chl_sids),
            n_fe_tot_only_other_excluded_stations=len(fe_only_other_sids),
            n_o2_sat_only_extra_mnt_keys=int(len(sat_only_mnt)),
            o2_sat_only_extra_new_stations=int(len(set(sat_only_mnt["sid"]) - mnt_5_sids_set)),
        ),
        retained_dissolved_tier=dict(
            n_basins=1,
            n_anoxic_basins=0,
            JPN00016_Lake_Mashu=_stats_block(p_jpn_dis, "Lake Mashu (JP, 0.45 um dissolved)"),
        ),
        retained_total_tier=dict(
            n_reservoirs_total_screened_in=3,
            n_reservoirs_multi_anoxic=2,
            n_reservoirs_all3_paired_qa_clean=int(len(p_arg_tot) + len(p_mar2_tot) + len(p_mar3_tot)),
            n_reservoirs_all3_paired_raw=int(len(p_arg_tot) + len(p_mar2_tot) + len(p_mar3_raw)),
            n_reservoirs_2multianox_paired_qa_clean=int(len(p_res2_tot)),
            n_reservoirs_2multianox_anox_lt1=int(len(an_res2)),
            n_reservoirs_2multianox_anox_mn_gt005_pct=round(100.0 * float((an_res2["Mn_mgL"] > 0.05).mean()), 1),
            n_reservoirs_2multianox_anox_mn_gt008_pct=round(100.0 * float((an_res2["Mn_mgL"] > 0.08).mean()), 1),
            n_reservoirs_2multianox_anox_mn_gt005_zero_pct=round(100.0 * float((an_res2["Mn_zero_mgL"] > 0.05).mean()), 1),
            n_reservoirs_2multianox_anox_fe_n=int(len(an_res2_fe)),
            n_reservoirs_2multianox_anox_fe_gt030_pct=round(100.0 * float((an_res2_fe > 0.30).mean()), 1),
            equal_weight_2res_anox_mn_gt005_pct=round(0.5 * (ar_blk["anox_Mn_gt005_pct"] + ma2_blk["anox_Mn_gt005_pct"]), 1),
            equal_weight_2res_anox_fe_gt030_pct=round(0.5 * (ar_blk["anox_Fe_gt030_pct"] + ma2_blk["anox_Fe_gt030_pct"]), 1),
            mar00002_share_of_pooled_anox_pct=round(100.0 * float((p_mar2_tot["DO_mgL"] < 1.0).sum() / len(an_res2)), 1),
            year_min=int(min(d.year for d in p_res2_tot["date"])),
            year_max=int(max(d.year for d in p_res2_tot["date"])),
            ARG00008_San_Roque_Dam=ar_blk,
            MAR00002_Sidi_Mohamed_Ben_Abdellah_Dam=ma2_blk,
            MAR00003_Al_Massira_Dam=ma3_blk,
            JPN00016_Lake_Mashu_total=_stats_block(p_jpn_tot, "Lake Mashu (JP, total unfiltered)"),
        ),
        sensitivities=dict(
            MAR00002_method_split=mar2_methods,
            MAR00002_method_metadata_note="Provider metadata for Mn-Tot code ICP-AES-Xtr lists ICP in its name but describes acid digestion, oxidation and colorimetry; analytical equivalence with FAAS-AAc-D-NA is not asserted.",
            MAR00002_drop_high_oxic_outlier=dict(
                n_total=int(len(mar2_no_out)),
                oxic_n=int(len(ox_no)),
                oxic_Mn_med=round(float(ox_no["Mn_mgL"].median()), 4),
                anox_Mn_med=round(float(an_no["Mn_mgL"].median()), 4),
                oxic_Mn_gt005_pct=round(100.0 * float((ox_no["Mn_mgL"] > 0.05).mean()), 1),
                row_spearman_DO_Mn_rho=round(float(r_no), 3),
                row_spearman_DO_Mn_p=float(f"{p_no:.3e}"),
            ),
            fe_independent_pairing=dict(
                MAR00002_n_total=int(len(mar2_fe_ind)),
                MAR00002_n_anox=int(len(mar2_fe_ind_an)),
                MAR00002_anox_Fe_med=round(float(mar2_fe_ind_an["Fe_mgL"].median()), 4),
                MAR00002_anox_Fe_gt030_pct=round(100.0 * float((mar2_fe_ind_an["Fe_mgL"] > 0.30).mean()), 1),
                ARG00008_n_total=int(len(arg_fe_ind)),
                ARG00008_n_anox=int(len(arg_fe_ind_an)),
                ARG00008_anox_Fe_med=round(float(arg_fe_ind_an["Fe_mgL"].median()), 4),
                ARG00008_anox_Fe_gt030_pct=round(100.0 * float((arg_fe_ind_an["Fe_mgL"] > 0.30).mean()), 1),
            ),
            ARG00008_alkalinity_unit_eras_ge5m=dict(
                meL_era_n=int(len(a8_me)),
                meL_era_years=f"{str(a8_me['Sample Date'].min())[:4]}-{str(a8_me['Sample Date'].max())[:4]}",
                meL_era_med_mg_CaCO3=round(float(a8_me["val_half"].median()), 1),
                mgL_era_n=int(len(a8_mg)),
                mgL_era_years=f"{str(a8_mg['Sample Date'].min())[:4]}-{str(a8_mg['Sample Date'].max())[:4]}",
                mgL_era_med_mg_CaCO3=round(float(a8_mg["val_half"].median()), 1),
            ),
        ),
    )

    # Anti-redistribution self-check: zero date/time columns & strict small-cell suppression
    forbidden_cols = {"date", "sample date", "sample time", "datetime", "sample_date"}
    for csv_p in [
        DATA / "v6_gemstat_limited_screening_ledger.csv",
        DATA / "v6_gemstat_limited_non_euro_summary.csv",
        DATA / "v6_gemstat_limited_hydrochem_summary.csv",
    ]:
        cols_l = {c.strip().lower() for c in pd.read_csv(csv_p, nrows=0).columns}
        assert not (cols_l & forbidden_cols), f"Forbidden col in {csv_p.name}: {cols_l & forbidden_cols}"
    sc_bad = df_sum[df_sum["n_samples"] < MIN_CELL_N]
    for vcol in ("median_Mn_mgL", "iqr_Mn_p25", "iqr_Mn_p75", "exceed_EPA_Mn_005_pct", "exceed_WHO_Mn_008_pct", "year_min", "year_max"):
        assert sc_bad[vcol].isna().all(), f"Unsuppressed small cell in {vcol}!"

    syn_clean = _clean_json(syn)
    out_json = DATA / "v6_gemstat_limited_non_euro_summary.json"
    out_json.write_text(json.dumps(syn_clean, indent=2, allow_nan=False), encoding="utf-8")
    print("[OK] Generated disclosure-safe aggregate GEMStat Limited files.")
    print(f"  2 multi-anox res (AR+MA2): n={len(p_res2_tot)}, anox={len(an_res2)}, Mn>0.05={syn_clean['retained_total_tier']['n_reservoirs_2multianox_anox_mn_gt005_pct']}% (WHO {syn_clean['retained_total_tier']['n_reservoirs_2multianox_anox_mn_gt008_pct']}%), Fe>0.30={syn_clean['retained_total_tier']['n_reservoirs_2multianox_anox_fe_gt030_pct']}%")
    print(f"  Equal-wt 2 res: Mn>0.05={syn_clean['retained_total_tier']['equal_weight_2res_anox_mn_gt005_pct']}%, Fe>0.30={syn_clean['retained_total_tier']['equal_weight_2res_anox_fe_gt030_pct']}%")
    print(f"  AR day-level: rho={ar_blk['day_spearman_DO_Mn_rho']} (P={ar_blk['day_spearman_DO_Mn_p']}), day_MWU_Mn={ar_blk['day_mwu_two_sided_Mn_p']}, yb95_Mn={ar_blk['year_block_boot95_Mn_diff_mgL']}, yb95_Fe={ar_blk['year_block_boot95_Fe_diff_mgL']}")
    print(f"  MA2 day-level: rho={ma2_blk['day_spearman_DO_Mn_rho']} (P={ma2_blk['day_spearman_DO_Mn_p']}), day_MWU_Mn={ma2_blk['day_mwu_two_sided_Mn_p']}, yb95_Mn={ma2_blk['year_block_boot95_Mn_diff_mgL']}, yb95_Fe={ma2_blk['year_block_boot95_Fe_diff_mgL']}")
    print(f"  Fe-independent: MA2 n={len(mar2_fe_ind)} ({len(mar2_fe_ind_an)} anox, med={syn_clean['sensitivities']['fe_independent_pairing']['MAR00002_anox_Fe_med']}, >0.30={syn_clean['sensitivities']['fe_independent_pairing']['MAR00002_anox_Fe_gt030_pct']}%) | Fe-only CHL stns={len(fe_only_paired_sids)} | O2-sat extra keys={len(sat_only_mnt)}")
    print(df_hc[["entity", "pH_med", "alk_CaCO3_med_mgL", "ca_med_mgL", "so4_med_mgL", "dT_anox_n", "dT_anox_med_C", "anox_mn_gt005_pct", "anox_fe_gt030_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
