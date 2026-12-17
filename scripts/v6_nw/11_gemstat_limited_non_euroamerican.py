#!/usr/bin/env python3
"""Aggregate controlled-access UNEP GEMStat (2017) non-Euro-American hypolimnetic Mn/Fe screening.

DATA-POLICY & ANTI-REDISTRIBUTION CONTRACT (UNEP GEMStat Declaration of the Data User, Clause 1):
  - Controlled-access GEMS/Water observations (`GEMS-Water_data_request.zip`, extracted locally under
    gitignored `.v11_work/gemstat_received/`) are NEVER copied, redistributed, or exported at
    observation/sample level into tracked repository directories (`data/`).
  - Tracked outputs under `data/v6_gemstat_limited_*` contain EXCLUSIVELY author-derived aggregate
    summary statistics (screening counts, DO-bin medians/exceedance rates, year ranges, and
    basin-level median hydrochemistry) with conservative author-chosen small-cell suppression
    (`n < 3` yields `null`/NaN for all summary values, exceedances, IQRs, and month distributions;
    `n < 6` suppresses quartiles `p25`/`p75` so quartiles cannot directly equal single order
    statistics at `n = 4–5`; singleton bins are excluded from pooled anoxic summaries). Note that
    the GEMStat Declaration does not specify a numeric safe-harbour threshold; unlinked order
    statistics (such as the median of an odd-sized bin) remain standard summary statistics rather
    than observation-level records, and final public release of derived tables remains subject to
    written confirmation from the GEMS/Water Data Centre if required.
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
      * CHL00997 / CHL00998 (Lago Chungara, CL): paired O2-Dis rows across sampled depths are
        flagged `Data Quality = Suspect` (unconfirmed by provider).
      * CHL02062 / CHL02070 (Lagos Chapo / Todos los Santos, CL): conservative whole-station
        exclusion because unflagged percent-saturation values are co-reported under `O2-Dis` with
        unit `mg/l` alongside undefined metal method code `0` (2 oxic pairs each would otherwise
        remain after the physical DO <= 25 filter).
      * MAR00003 (Al Massira Dam, MA): one `Pending review` DO > 25 mg L^-1 outlier excluded by the
        QA/physical gate; its single (`n = 1 < 3`) anoxic paired observation is retained only in
        station counts with all summary values suppressed.
  - Within-reservoir association tests report BOTH row-level and sampling-date-averaged
    (collapsing repeated depths per date) exploratory Spearman/Mann-Whitney statistics plus
    2,000-draw year-block bootstrap 95% CIs on the anoxic-minus-oxic median Mn difference.
  - INDEPENDENT GLOBAL SOUTH SPRING-TO-SUMMER CARRYOVER REPLICATION (aggregate-only):
    * Evaluates deep (`z >= 10 m`) warm-monomictic spring-to-summer bottom-DO carryover across
      Chilean DGA lakes/reservoirs (1996–2022, zero overlap with the 588-lake open panel) plus
      San Roque (AR), Sidi Mohamed Ben Abdellah (MA) and Al Massira (MA) reservoirs.
    * Because Chilean `O2-Dis` exports co-report unflagged percent saturation alongside `mg L^-1`
      under nominal unit `mg/l` (method code 0), the primary Chilean carryover tier retains ONLY
      exact `n = 2` `Fair`-only `(station, date, depth)` pairs with concurrent temperature where
      the larger entry matches sea-level Benson–Krause `100 * v_min / O2*(T, 0)` within `<= 5.0`
      absolute saturation percentage points (pp; and `<= 10.0 pp` sensitivity; plus `Fair + Pending
      review (>100% sat)` sensitivity), taking `v_min <= 20 mg L^-1` as `O2-Dis`.
    * Holds depth strictly constant per Chilean `(station, z)` (`>= 3` paired ecological years;
      subsurface `z >= 10 m`, not strictly benthic in every deep lake), enforces one canonical fixed
      `(station, z)` per unique lake prioritizing the deepest series with `>= 5` paired years
      (falling back to `>= 3` years; plus a strictly-deepest `>= 3`-year sensitivity), and reports
      lake-clustered and `1 deg x 1 deg` tile-clustered CR1 SEs, 2,000-draw restricted Rademacher
      WCB P-values (plus exact 256-pattern Rademacher enumeration for the 8-tile clustering),
      temperature-controlled partial slopes, solubility-free `% O2 saturation` slopes, and
      leave-one-lake-out (LOLO) ranges (reporting `P_CR1`). Auxiliary AR/MA reservoirs use
      deepest-of-date QA-clean sampling (not fixed depth).
    * Outputs contain ONLY aggregate regression statistics and per-basin count metadata (`n_years`,
      `depth_m_ref`, `depth_mode`, `year_min`, `year_max`, coordinates) — no raw DO or T records.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import re
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr, t as tdist

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
WORK = ROOT / ".v11_work"
GEM_DIR = WORK / "gemstat_received"
RAW_OBS = WORK / "v6_raw_obs"

BAD_DQ = {"suspect", "pending review", "poor", "bad", "contamination", "estimated"}
MIN_CELL_N = 3  # Author-chosen small-cell suppression threshold for all bin summary metrics
MIN_IQR_N = 6   # Author-chosen threshold suppressing p25/p75 quartiles for n < 6 (avoids exact order stats at n=4-5)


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
        mn_iqr_ok = n_g >= MIN_IQR_N
        fe_iqr_ok = n_fe >= MIN_IQR_N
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
            iqr_Mn_p25=round(float(g["Mn_mgL"].quantile(0.25)), 4) if mn_iqr_ok else np.nan,
            iqr_Mn_p75=round(float(g["Mn_mgL"].quantile(0.75)), 4) if mn_iqr_ok else np.nan,
            median_Mn_zero_mgL=round(float(g["Mn_zero_mgL"].median()), 4) if mn_ok else np.nan,
            exceed_EPA_Mn_005_pct=round(100.0 * float((g["Mn_mgL"] > 0.05).mean()), 1) if mn_ok else np.nan,
            exceed_WHO_Mn_008_pct=round(100.0 * float((g["Mn_mgL"] > 0.08).mean()), 1) if mn_ok else np.nan,
            exceed_EPA_Mn_005_zero_pct=round(100.0 * float((g["Mn_zero_mgL"] > 0.05).mean()), 1) if mn_ok else np.nan,
            mn_cens_pct=round(100.0 * float(g["mn_cens"].mean()), 1) if mn_ok else np.nan,
            n_fe_samples=n_fe,
            median_Fe_mgL=round(float(fe.median()), 4) if fe_ok else np.nan,
            iqr_Fe_p25=round(float(fe.quantile(0.25)), 4) if fe_iqr_ok else np.nan,
            iqr_Fe_p75=round(float(fe.quantile(0.75)), 4) if fe_iqr_ok else np.nan,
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


def _benson_krause_o2_sat_mgL(temp_c: np.ndarray | pd.Series, elev_m: float = 0.0) -> np.ndarray:
    """Benson & Krause (1984) freshwater equilibrium O2 saturation (mg L^-1)."""
    tk = np.asarray(temp_c, dtype=float) + 273.15
    ln_c = (
        -139.34411
        + 1.575701e5 / tk
        - 6.642308e7 / (tk ** 2)
        + 1.243800e10 / (tk ** 3)
        - 8.621949e11 / (tk ** 4)
    )
    return np.exp(ln_c) * np.exp(-float(elev_m) / 8434.5)


def _parse_chl_lake_name(nm: str) -> str:
    s = str(nm).upper().strip()
    for a, b in [("Ñ", "N"), ("Á", "A"), ("É", "E"), ("Í", "I"), ("Ó", "O"), ("Ú", "U"), ("Ü", "U")]:
        s = s.replace(a, b)
    for tok in [
        " EN ", " SECTOR ", " FRENTE ", " PELAGIAL", " ZMAX", " Z MAX",
        " CENTRO", " BAHIA", " PUERTO", " NORTE", " SUR", " PLAYA", " LITORAL", "-",
    ]:
        if tok in s:
            s = s.split(tok)[0]
    s = re.sub(r"\s+", " ", s).strip()
    return re.sub(r"\s+2$", "", s)


def _haversine_km(la1: float, lo1: float, la2: float, lo2: float) -> float:
    r = 6371.0
    p1, p2 = np.radians(la1), np.radians(la2)
    dp, dl = np.radians(la2 - la1), np.radians(lo2 - lo1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return float(2.0 * r * np.arcsin(np.sqrt(a)))


def _fe_cluster_wcb(
    df: pd.DataFrame,
    fe_col: str,
    cl_col: str,
    xcol: str,
    ycol: str,
    ctrl_cols: list[str] | None = None,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    """Within-group fixed-effects OLS with CR1 clustered SE and restricted Rademacher WCB."""
    cols = [xcol, ycol] + (ctrl_cols or [])
    d = df.dropna(subset=cols).copy()
    for c in cols:
        d["d_" + c] = d[c] - d.groupby(fe_col)[c].transform("mean")
    x_names = ["d_" + c for c in ([xcol] + (ctrl_cols or []))]
    X = d[x_names].values.astype(float)
    y = d["d_" + ycol].values.astype(float)
    xtx_inv = np.linalg.pinv(X.T @ X)
    coef = xtx_inv @ (X.T @ y)
    res = y - X @ coef
    g_ids = d[cl_col].unique()
    g_n = len(g_ids)
    cl_idx = d[cl_col].map({c: i for i, c in enumerate(g_ids)}).values
    n_obs = len(d)
    k_fe = int(d[fe_col].nunique())
    p_dim = X.shape[1]
    meat = np.zeros((p_dim, p_dim))
    for g in range(g_n):
        m = cl_idx == g
        sg = X[m].T @ res[m]
        meat += np.outer(sg, sg)
    dof = (g_n / max(g_n - 1, 1)) * ((n_obs - 1) / max(n_obs - k_fe - p_dim, 1))
    vcov = dof * xtx_inv @ meat @ xtx_inv
    beta = float(coef[0])
    se = float(np.sqrt(max(vcov[0, 0], 0.0)))
    t_obs = beta / se if se > 0 else np.nan
    t_crit = float(tdist.ppf(0.975, df=max(g_n - 1, 1)))
    p_cr1 = float(2.0 * tdist.sf(abs(t_obs), df=max(g_n - 1, 1))) if np.isfinite(t_obs) else np.nan

    if ctrl_cols:
        xr = X[:, 1:]
        cr = np.linalg.pinv(xr.T @ xr) @ (xr.T @ y)
        y0_hat = xr @ cr
        r0 = y - y0_hat
    else:
        y0_hat = np.zeros_like(y)
        r0 = y.copy()

    fe_codes = d[fe_col].astype("category").cat.codes.values
    fe_cnt = np.bincount(fe_codes)
    rng = np.random.default_rng(seed)
    t_boots = []
    for _ in range(n_boot):
        w = rng.choice([-1.0, 1.0], size=g_n)
        yb = y0_hat + r0 * w[cl_idx]
        yb = yb - (np.bincount(fe_codes, weights=yb) / fe_cnt)[fe_codes]
        cb = xtx_inv @ (X.T @ yb)
        rb = yb - X @ cb
        mb = np.zeros((p_dim, p_dim))
        for g in range(g_n):
            m = cl_idx == g
            sg = X[m].T @ rb[m]
            mb += np.outer(sg, sg)
        seb = float(np.sqrt(max(dof * (xtx_inv @ mb @ xtx_inv)[0, 0], 0.0)))
        if seb > 0:
            t_boots.append(abs(cb[0] / seb))
    p_wcb = float((1 + np.sum(np.asarray(t_boots) >= abs(t_obs))) / (1 + len(t_boots))) if (len(t_boots) and np.isfinite(t_obs)) else np.nan
    p_wcb_exact = np.nan
    if g_n <= 10 and np.isfinite(t_obs):
        t_ex = []
        for wv in itertools.product((-1.0, 1.0), repeat=g_n):
            wa = np.asarray(wv, dtype=float)
            yb = y0_hat + r0 * wa[cl_idx]
            yb = yb - (np.bincount(fe_codes, weights=yb) / fe_cnt)[fe_codes]
            cb = xtx_inv @ (X.T @ yb)
            rb = yb - X @ cb
            mb = np.zeros((p_dim, p_dim))
            for g in range(g_n):
                m = cl_idx == g
                sg = X[m].T @ rb[m]
                mb += np.outer(sg, sg)
            seb = float(np.sqrt(max(dof * (xtx_inv @ mb @ xtx_inv)[0, 0], 0.0)))
            if seb > 0:
                t_ex.append(abs(cb[0] / seb))
        if t_ex:
            p_wcb_exact = float(np.mean(np.asarray(t_ex) >= abs(t_obs) - 1e-12))
    rho, p_rho = spearmanr(d["d_" + xcol].values, y)
    return dict(
        n_clusters=int(g_n),
        n_fe_groups=k_fe,
        n_obs=int(n_obs),
        beta=round(beta, 4),
        se_cr1=round(se, 4),
        ci95_lo=round(beta - t_crit * se, 4),
        ci95_hi=round(beta + t_crit * se, 4),
        p_cr1=float(f"{p_cr1:.4g}") if np.isfinite(p_cr1) else np.nan,
        p_wcb=float(f"{p_wcb:.4g}") if np.isfinite(p_wcb) else np.nan,
        p_wcb_exact=float(f"{p_wcb_exact:.4g}") if np.isfinite(p_wcb_exact) else np.nan,
        spearman_rho=round(float(rho), 3),
        spearman_p=float(f"{p_rho:.4g}"),
    )


def _build_carryover_replication(
    st: pd.DataFrame,
    o2: pd.DataFrame,
    tmp: pd.DataFrame,
    open_emp_syn: dict,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Build strictly aggregate-only Global South warm-monomictic spring->summer DO carryover checks."""
    chl_st = st[st["sid"].str.startswith("CHL")][["sid", "Station Identifier", "Water Type", "Latitude", "Longitude"]].copy()
    # Fair/Good/Unknown concurrent water temperature (z >= 0)
    cw = tmp[tmp["sid"].str.startswith("CHL") & tmp["dq_ok"] & tmp["integ_ok"] & tmp["phys_ok"]].dropna(subset=["date", "z", "val_raw"])
    cw_g = cw.groupby(["sid", "date", "z"], as_index=False)["val_raw"].mean().rename(columns={"val_raw": "T_C"})

    co_raw = o2[o2["sid"].str.startswith("CHL") & o2["integ_ok"] & (~o2["is_est_flag"]) & o2["val_raw"].notna() & (o2["val_raw"] >= 0.0)].dropna(subset=["date", "z"]).copy()
    co_raw["dq_l"] = co_raw["Data Quality"].astype(str).str.strip().str.lower()
    co_fair = co_raw[co_raw["dq_l"] == "fair"].copy()

    # Diagnostic on sea-level Benson-Krause pairing accuracy (Fair-only exact n=2 pairs)
    cg_f = co_fair.groupby(["sid", "date", "z"]).agg(n=("val_raw", "count"), vmin=("val_raw", "min"), vmax=("val_raw", "max")).reset_index()
    cg_f2 = cg_f[cg_f["n"] == 2].merge(cw_g, on=["sid", "date", "z"], how="inner")
    cg_f2["csat0"] = _benson_krause_o2_sat_mgL(cg_f2["T_C"], 0.0)
    cg_f2["err0_pct"] = (cg_f2["vmax"] - 100.0 * cg_f2["vmin"] / cg_f2["csat0"]).abs()
    bk_diag = dict(
        n_fair_exact2_with_temp=int(len(cg_f2)),
        med_abs_err_sealevel_pct=round(float(cg_f2["err0_pct"].median()), 2),
        pct_within_5pct=round(100.0 * float((cg_f2["err0_pct"] <= 5.0).mean()), 1),
        pct_within_10pct=round(100.0 * float((cg_f2["err0_pct"] <= 10.0).mean()), 1),
    )

    def _prep_chl_pairs(include_pr_gt100: bool, tol_pp: float, sum_months: list[int]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        if include_pr_gt100:
            sub = co_raw[(co_raw["dq_l"] == "fair") | ((co_raw["dq_l"] == "pending review") & (co_raw["val_raw"] > 100.0))].copy()
        else:
            sub = co_fair.copy()
        cg = sub.groupby(["sid", "date", "z"]).agg(n=("val_raw", "count"), vmin=("val_raw", "min"), vmax=("val_raw", "max")).reset_index()
        cg2 = cg[cg["n"] == 2].merge(cw_g, on=["sid", "date", "z"], how="inner").merge(chl_st, on="sid", how="inner")
        cg2["csat0"] = _benson_krause_o2_sat_mgL(cg2["T_C"], 0.0)
        cg2["err0_pp"] = (cg2["vmax"] - 100.0 * cg2["vmin"] / cg2["csat0"]).abs()
        cg2["sat_pct"] = 100.0 * cg2["vmin"] / cg2["csat0"]
        cv = cg2[(cg2["err0_pp"] <= tol_pp) & (cg2["vmin"] <= 20.0) & (cg2["z"] >= 10.0)].copy()
        cv["lake"] = cv["Station Identifier"].apply(_parse_chl_lake_name)
        cv["yr"] = [d.year for d in cv["date"]]
        cv["mo"] = [d.month for d in cv["date"]]
        cv["eco_yr"] = np.where(cv["mo"] >= 9, cv["yr"] + 1, cv["yr"])
        sp = cv[cv["mo"].isin([9, 10, 11])].groupby(["sid", "lake", "z", "eco_yr"], as_index=False).agg(
            DO_spr=("vmin", "mean"), T_spr=("T_C", "mean"), Sat_spr=("sat_pct", "mean"),
            lat=("Latitude", "first"), lon=("Longitude", "first"), wtype=("Water Type", "first"),
        )
        su = cv[cv["mo"].isin(sum_months)].groupby(["sid", "lake", "z", "eco_yr"], as_index=False).agg(
            DO_sum=("vmin", "mean"), T_sum=("T_C", "mean"), Sat_sum=("sat_pct", "mean"),
        )
        m = sp.merge(su, on=["sid", "lake", "z", "eco_yr"], how="inner")
        m["sz"] = m["sid"] + "_" + m["z"].round(2).map(lambda v: f"{v:g}") + "m"
        m["tile"] = m["lat"].apply(lambda x: int(np.floor(x))).astype(str) + "_" + m["lon"].apply(lambda x: int(np.floor(x))).astype(str)
        m["ny"] = m.groupby("sz")["eco_yr"].transform("size")
        m3 = m[m["ny"] >= MIN_CELL_N].copy()
        # Canonical 1-per-lake: deepest fixed (station, z) with ny >= 5, falling back to ny >= 3
        picks, picks_deep = [], []
        for _, g in m3.groupby("lake"):
            gu = g[["sz", "z", "ny"]].drop_duplicates()
            g5 = gu[gu["ny"] >= 5]
            pk = g5.sort_values(["z", "ny"], ascending=[False, False]).iloc[0] if len(g5) else gu.sort_values(["z", "ny"], ascending=[False, False]).iloc[0]
            picks.append(pk["sz"])
            picks_deep.append(gu.sort_values(["z", "ny"], ascending=[False, False]).iloc[0]["sz"])
        m1 = m3[m3["sz"].isin(picks)].copy()
        md = m3[m3["sz"].isin(picks_deep)].copy()
        return m1, m3, md

    # Build auxiliary warm-monomictic reservoirs (ARG00008, MAR00002, MAR00003) using deepest-of-date QA-clean DO
    def _prep_res_co(sid: str, sh: bool, z_min: float, spr_mos: list[int], sum_mos: list[int]) -> pd.DataFrame:
        s = o2[(o2["sid"] == sid) & (o2["z"] >= z_min) & o2["row_qa_clean"]].dropna(subset=["date", "z", "val_half"]).copy()
        s = s.sort_values("z").groupby("date", as_index=False).last()
        s["yr"] = [d.year for d in s["date"]]
        s["mo"] = [d.month for d in s["date"]]
        s["eco_yr"] = np.where(sh & (s["mo"] >= 9), s["yr"] + 1, s["yr"])
        sp = s[s["mo"].isin(spr_mos)].groupby("eco_yr", as_index=False)["val_half"].mean().rename(columns={"val_half": "DO_spr"})
        su = s[s["mo"].isin(sum_mos)].groupby("eco_yr", as_index=False)["val_half"].mean().rename(columns={"val_half": "DO_sum"})
        m = sp.merge(su, on="eco_yr", how="inner")
        sr = st[st["sid"] == sid].iloc[0]
        m["sid"] = sid
        m["lake"] = sid
        m["sz"] = f"{sid}_deepest"
        m["z"] = round(float(s["z"].median()), 1)
        m["lat"] = float(sr["Latitude"])
        m["lon"] = float(sr["Longitude"])
        m["tile"] = f"{int(np.floor(m['lat'].iloc[0]))}_{int(np.floor(m['lon'].iloc[0]))}"
        m["wtype"] = "Reservoir"
        return m

    r_ar = _prep_res_co("ARG00008", True, 5.0, [9, 10, 11], [1, 2, 3])
    r_m2 = _prep_res_co("MAR00002", False, 5.0, [3, 4, 5], [7, 8, 9])
    r_m3 = _prep_res_co("MAR00003", False, 5.0, [3, 4, 5], [7, 8, 9])
    r_all = pd.concat([r_ar, r_m2, r_m3], ignore_index=True)

    # Primary strict specification: Fair-only, tol <= 5.0 pp (absolute saturation percentage points), SON -> JFM
    m1_f5_jfm, m3_f5_jfm, md_f5_jfm = _prep_chl_pairs(False, 5.0, [1, 2, 3])
    m1_f5_djf, _, _ = _prep_chl_pairs(False, 5.0, [12, 1, 2])
    m1_f10_jfm, m3_f10_jfm, _ = _prep_chl_pairs(False, 10.0, [1, 2, 3])
    m1_f10_djf, _, _ = _prep_chl_pairs(False, 10.0, [12, 1, 2])
    m1_pr5_jfm, _, _ = _prep_chl_pairs(True, 5.0, [1, 2, 3])
    m1_pr10_jfm, _, _ = _prep_chl_pairs(True, 10.0, [1, 2, 3])

    # Verify minimum pairwise separation among canonical unique Chilean lakes
    uc = m1_f5_jfm.groupby("lake", as_index=False).agg(lat=("lat", "first"), lon=("lon", "first"))
    min_sep_km = 1e9
    for i in range(len(uc)):
        for j in range(i + 1, len(uc)):
            min_sep_km = min(min_sep_km, _haversine_km(uc.loc[i, "lat"], uc.loc[i, "lon"], uc.loc[j, "lat"], uc.loc[j, "lon"]))
    assert min_sep_km >= 10.0, f"Unexpectedly close canonical Chilean lakes: {min_sep_km:.2f} km"

    # Leave-one-lake-out (LOLO) range on primary 14-lake spec (Fair-only, tol <= 5%, 1-canon, JFM)
    lolo_betas = []
    lolo_p_cr1 = []
    for lk in sorted(m1_f5_jfm["lake"].unique()):
        rr = _fe_cluster_wcb(m1_f5_jfm[m1_f5_jfm["lake"] != lk], "lake", "lake", "DO_spr", "DO_sum", n_boot=500, seed=42)
        lolo_betas.append(rr["beta"])
        lolo_p_cr1.append(rr["p_cr1"])

    spec_rows = []
    def _add_spec(key: str, label: str, tier: str, n_lakes: int, cluster_unit: str, res: dict, note: str = ""):
        spec_rows.append(dict(spec_key=key, label=label, tier=tier, n_lakes=int(n_lakes), cluster_unit=cluster_unit, **res, note=note))

    # Reference benchmarks from open 293-lake carryover archive (no new computation, exact canonical values)
    reg_map = {r["test_name"]: r for r in open_emp_syn["regressions"]}
    for rkey, skey, slbl in [
        ("CARRYOVER_dDOsum_dDOspr_Warm_Monomictic_Marginal", "OPEN_WARM_MONOMICTIC", "Open panel: Warm-monomictic (NA/EU/NZ)"),
        ("CARRYOVER_dDOsum_dDOspr_Temperate_Boreal_Ice", "OPEN_TEMP_BOREAL", "Open panel: Temperate–boreal (NA/EU)"),
    ]:
        rr = reg_map[rkey]
        tc = float(tdist.ppf(0.975, df=max(rr["n_clusters"] - 1, 1)))
        spec_rows.append(dict(
            spec_key=skey, label=slbl, tier="Open_Panel_Benchmark",
            n_lakes=int(rr["n_lakes"]), cluster_unit="1deg_tile",
            n_clusters=int(rr["n_clusters"]), n_fe_groups=int(rr["n_lakes"]), n_obs=int(rr["n_obs"]),
            beta=round(float(rr["beta"]), 4), se_cr1=round(float(rr["se_cr1"]), 4),
            ci95_lo=round(float(rr["beta"]) - tc * float(rr["se_cr1"]), 4),
            ci95_hi=round(float(rr["beta"]) + tc * float(rr["se_cr1"]), 4),
            p_cr1=float(rr["p_cr1"]), p_wcb=float(rr["p_wcb"]), p_wcb_exact=np.nan,
            spearman_rho=np.nan, spearman_p=np.nan,
            note="Main Fig. 3d open-archive benchmark (0 South American lakes in full 588-lake panel).",
        ))

    _add_spec("CHL_F5_JFM_1CAN_LAKE", "Chile 14 lakes: 1-canon (≥5yr-first), Fair ≤5 pp (JFM)", "GEMStat_Limited_Primary",
              m1_f5_jfm["lake"].nunique(), "lake", _fe_cluster_wcb(m1_f5_jfm, "lake", "lake", "DO_spr", "DO_sum"),
              f"LOLO beta [{min(lolo_betas):.3f}, {max(lolo_betas):.3f}], all P_CR1 <= {max(lolo_p_cr1):.4f} (CR1, not WCB)")
    _add_spec("CHL_F5_JFM_1CAN_TILE", "Chile 14 lakes: 1-canon, 1°×1° tile cluster", "GEMStat_Limited_Sens",
              m1_f5_jfm["lake"].nunique(), "1deg_tile", _fe_cluster_wcb(m1_f5_jfm, "lake", "tile", "DO_spr", "DO_sum"),
              "Includes exact 2^8 = 256 Rademacher sign enumeration (p_wcb_exact).")
    _add_spec("CHL_F5_JFM_PUREDEEP_LAKE", "Chile 14 lakes: strictly deepest ≥3yr, ≤5 pp (JFM)", "GEMStat_Limited_Sens",
              md_f5_jfm["lake"].nunique(), "lake", _fe_cluster_wcb(md_f5_jfm, "lake", "lake", "DO_spr", "DO_sum"),
              "No >=5-yr preference (shifts La Paloma, Lanalhue, Maihue & Villarrica deeper).")
    _add_spec("CHL_F5_JFM_PUREDEEP_TILE", "Chile 14 lakes: strictly deepest ≥3yr, tile cluster", "GEMStat_Limited_Sens",
              md_f5_jfm["lake"].nunique(), "1deg_tile", _fe_cluster_wcb(md_f5_jfm, "lake", "tile", "DO_spr", "DO_sum"))
    _add_spec("CHL_F10_JFM_1CAN_LAKE", "Chile 14 lakes: 1-canon, Fair ≤10 pp (JFM)", "GEMStat_Limited_Sens",
              m1_f10_jfm["lake"].nunique(), "lake", _fe_cluster_wcb(m1_f10_jfm, "lake", "lake", "DO_spr", "DO_sum"))
    _add_spec("CHL_F5_DJF_1CAN_LAKE", "Chile 14 lakes: 1-canon, Fair ≤5 pp (DJF)", "GEMStat_Limited_Sens",
              m1_f5_djf["lake"].nunique(), "lake", _fe_cluster_wcb(m1_f5_djf, "lake", "lake", "DO_spr", "DO_sum"))
    _add_spec("CHL_F10_DJF_1CAN_LAKE", "Chile 14 lakes: 1-canon, Fair ≤10 pp (DJF)", "GEMStat_Limited_Sens",
              m1_f10_djf["lake"].nunique(), "lake", _fe_cluster_wcb(m1_f10_djf, "lake", "lake", "DO_spr", "DO_sum"))
    _add_spec("CHL_PR5_JFM_1CAN_LAKE", "Chile 14 lakes: 1-canon, Fair+PR>100% ≤5 pp", "GEMStat_Limited_Sens",
              m1_pr5_jfm["lake"].nunique(), "lake", _fe_cluster_wcb(m1_pr5_jfm, "lake", "lake", "DO_spr", "DO_sum"))
    _add_spec("CHL_PR10_JFM_1CAN_LAKE", "Chile 14 lakes: 1-canon, Fair+PR>100% ≤10 pp", "GEMStat_Limited_Sens",
              m1_pr10_jfm["lake"].nunique(), "lake", _fe_cluster_wcb(m1_pr10_jfm, "lake", "lake", "DO_spr", "DO_sum"))
    _add_spec("CHL_F5_JFM_1CAN_TCTRL", "Chile 14 lakes: 1-canon | T_spr, T_sum", "GEMStat_Limited_Sens",
              m1_f5_jfm["lake"].nunique(), "lake", _fe_cluster_wcb(m1_f5_jfm, "lake", "lake", "DO_spr", "DO_sum", ["T_spr", "T_sum"]),
              "Partial carryover controlling for spring & summer temperature (marginal under N=69).")
    _add_spec("CHL_F5_JFM_1CAN_SAT", "Chile 14 lakes: 1-canon, O2 sat. % (sol.-free)", "GEMStat_Limited_Sens",
              m1_f5_jfm["lake"].nunique(), "lake", _fe_cluster_wcb(m1_f5_jfm, "lake", "lake", "Sat_spr", "Sat_sum"),
              "Solubility-free % saturation carryover (marginal WCB under N=69).")
    _add_spec("CHL_F10_JFM_1CAN_SAT", "Chile 14 lakes: 1-canon ≤10 pp, O2 sat. %", "GEMStat_Limited_Sens",
              m1_f10_jfm["lake"].nunique(), "lake", _fe_cluster_wcb(m1_f10_jfm, "lake", "lake", "Sat_spr", "Sat_sum"))
    _add_spec("CHL_F5_JFM_ALLSZ_LAKE", "Chile 14 lakes: all fixed (stn,z), cl=lake", "GEMStat_Limited_Sens",
              m3_f5_jfm["lake"].nunique(), "lake", _fe_cluster_wcb(m3_f5_jfm, "sz", "lake", "DO_spr", "DO_sum"))
    _add_spec("CHL_F5_JFM_ALLSZ_TCTRL", "Chile 14 lakes: all fixed (stn,z) | T_spr, T_sum", "GEMStat_Limited_Sens",
              m3_f5_jfm["lake"].nunique(), "lake", _fe_cluster_wcb(m3_f5_jfm, "sz", "lake", "DO_spr", "DO_sum", ["T_spr", "T_sum"]))
    _add_spec("CHL_F5_JFM_ALLSZ_SAT", "Chile 14 lakes: all fixed (stn,z), O2 sat. %", "GEMStat_Limited_Sens",
              m3_f5_jfm["lake"].nunique(), "lake", _fe_cluster_wcb(m3_f5_jfm, "sz", "lake", "Sat_spr", "Sat_sum"))

    comb_1c = pd.concat([m1_f5_jfm[["lake", "sz", "tile", "eco_yr", "DO_spr", "DO_sum"]], r_all[["lake", "sz", "tile", "eco_yr", "DO_spr", "DO_sum"]]], ignore_index=True)
    comb_all = pd.concat([m3_f5_jfm[["lake", "sz", "tile", "eco_yr", "DO_spr", "DO_sum"]], r_all[["lake", "sz", "tile", "eco_yr", "DO_spr", "DO_sum"]]], ignore_index=True)
    _add_spec("SAAF_17_1CAN_LAKE", "Chile 14 1-canon + AR/MA 3 deepest-of-date", "GEMStat_Limited_Sens",
              comb_1c["lake"].nunique(), "lake", _fe_cluster_wcb(comb_1c, "lake", "lake", "DO_spr", "DO_sum"),
              "AR/MA use deepest-of-date sampling (not fixed depth); MAR00002 chronically anoxic bottom flattens OLS.")
    _add_spec("SAAF_17_ALLSZ_LAKE", "Chile 14 fixed + AR/MA 3 deepest-of-date", "GEMStat_Limited_Sens",
              comb_all["lake"].nunique(), "lake", _fe_cluster_wcb(comb_all, "sz", "lake", "DO_spr", "DO_sum"),
              "AR/MA use deepest-of-date sampling (not fixed depth); symmetric CR1 CI slightly crosses 0 while WCB P=0.003.")

    df_co_sum = pd.DataFrame(spec_rows)
    df_co_sum.to_csv(DATA / "v6_gemstat_limited_carryover_summary.csv", index=False)

    # Per-basin metadata/counts ONLY (ZERO raw DO/temperature values or concentrations!)
    b_rows = []
    for lk, g in m1_f5_jfm.groupby("lake"):
        wt_raw = str(g["wtype"].iloc[0]).lower()
        wb_t = "Reservoir" if ("reservoir" in wt_raw or lk.startswith("EMBALSE")) else "Lake"
        b_rows.append(dict(
            basin_name=lk.title(),
            canonical_station_id=str(g["sid"].iloc[0]),
            country="Chile",
            continent="South America",
            waterbody_type=wb_t,
            lat=round(float(g["lat"].iloc[0]), 4),
            lon=round(float(g["lon"].iloc[0]), 4),
            depth_m_ref=round(float(g["z"].iloc[0]), 1),
            depth_mode="fixed_depth",
            n_paired_years=int(len(g)),
            year_min=int(g["eco_yr"].min()),
            year_max=int(g["eco_yr"].max()),
            role="Primary_Chile_14lake_carryover",
        ))
    for sid, nm, ctry, cont, df_r in [
        ("ARG00008", "San Roque Dam", "Argentina", "South America", r_ar),
        ("MAR00002", "Sidi Mohamed Ben Abdellah Dam", "Morocco", "Africa", r_m2),
        ("MAR00003", "Al Massira Dam", "Morocco", "Africa", r_m3),
    ]:
        b_rows.append(dict(
            basin_name=nm, canonical_station_id=sid, country=ctry, continent=cont,
            waterbody_type="Reservoir",
            lat=round(float(df_r["lat"].iloc[0]), 4), lon=round(float(df_r["lon"].iloc[0]), 4),
            depth_m_ref=round(float(df_r["z"].iloc[0]), 1),
            depth_mode="deepest_of_date_median_z",
            n_paired_years=int(len(df_r)),
            year_min=int(df_r["eco_yr"].min()), year_max=int(df_r["eco_yr"].max()),
            role="Auxiliary_SA_Africa_reservoir_sensitivity",
        ))
    df_co_basins = pd.DataFrame(b_rows).sort_values(["role", "lat"], ascending=[True, False]).reset_index(drop=True)
    assert (df_co_basins["n_paired_years"] >= MIN_CELL_N).all(), "Small cell in carryover basins!"
    df_co_basins.to_csv(DATA / "v6_gemstat_limited_carryover_basins.csv", index=False)

    # Individual exploratory aggregate rank correlations for the 3 auxiliary reservoirs (n >= 7)
    aux_res = {}
    for sid, df_r in [("ARG00008", r_ar), ("MAR00002", r_m2), ("MAR00003", r_m3)]:
        rr, pp = spearmanr(df_r["DO_spr"], df_r["DO_sum"])
        zff = df_r[df_r["DO_sum"] >= 0.5]
        rz, pz = spearmanr(zff["DO_spr"], zff["DO_sum"]) if len(zff) >= 5 else (np.nan, np.nan)
        aux_res[sid] = dict(
            n_paired_years=int(len(df_r)),
            n_zff_ge05=int(len(zff)),
            frac_sum_lt05_pct=round(100.0 * float((df_r["DO_sum"] < 0.5).mean()), 1),
            ols_beta=round(float(np.polyfit(df_r["DO_spr"], df_r["DO_sum"], 1)[0]), 3),
            spearman_rho=round(float(rr), 3),
            spearman_p=float(f"{pp:.3g}"),
            zff_spearman_rho=round(float(rz), 3) if np.isfinite(rz) else None,
            zff_spearman_p=float(f"{pz:.3g}") if np.isfinite(pz) else None,
        )

    co_syn = dict(
        benson_krause_disambiguation=bk_diag,
        n_chl_unique_lakes_primary=int(m1_f5_jfm["lake"].nunique()),
        n_chl_reservoirs_primary=int((df_co_basins[df_co_basins["country"] == "Chile"]["waterbody_type"] == "Reservoir").sum()),
        n_chl_natural_lakes_primary=int((df_co_basins[df_co_basins["country"] == "Chile"]["waterbody_type"] == "Lake").sum()),
        min_pairwise_sep_km=round(min_sep_km, 1),
        lat_range_deg=[round(float(uc["lat"].min()), 2), round(float(uc["lat"].max()), 2)],
        year_span=f"{int(m1_f5_jfm['eco_yr'].min())}-{int(m1_f5_jfm['eco_yr'].max())}",
        primary_lolo_beta_range=[round(min(lolo_betas), 4), round(max(lolo_betas), 4)],
        primary_lolo_max_p_cr1=round(max(lolo_p_cr1), 4),
        specs={r["spec_key"]: {k: v for k, v in r.items() if k != "spec_key"} for r in spec_rows},
        auxiliary_reservoirs=aux_res,
        caveat="Chilean O2-Dis co-reports unflagged % saturation alongside mg L^-1 under unit mg/l (method code 0); primary analysis uses strictly Fair-only exact n=2 pairs matching sea-level Benson-Krause saturation within <=5.0 absolute saturation percentage points (1 canonical fixed (station, z) per unique lake, prioritizing deepest ny>=5 else ny>=3; subsurface z>=10 m, not strictly benthic). Auxiliary AR/MA reservoirs use deepest-of-date sampling (not fixed depth). No observation-level records are redistributed.",
    )
    return df_co_sum, df_co_basins, co_syn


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
    ec = _prep(_rd("Electrical_Conductivity.csv"), kind="ec")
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
            reason="All paired O2-Dis rows across sampled depths are flagged Data Quality = Suspect (unconfirmed by provider); undefined metal method code 0.",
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

    # Open-tier aggregate hydrochemistry aligned directly with `v6_multiregion_redox_hydrochem.csv`
    open_hc_path = DATA / "v6_multiregion_redox_hydrochem.csv"
    if open_hc_path.is_file():
        ohc = pd.read_csv(open_hc_path)

        def _add_open_group(label: str, scope_id: str, setting: str, sub_hc: pd.DataFrame, sub_obs: pd.DataFrame, ca_frac_lbl: str):
            def _bm(col: str):
                s = pd.to_numeric(sub_hc[col], errors="coerce").dropna()
                if len(s) == 0:
                    return 0, np.nan, np.nan, np.nan
                return int(len(s)), round(float(s.median()), 2), round(float(s.quantile(0.25)), 2), round(float(s.quantile(0.75)), 2)

            n_ph, ph_m, ph_25, ph_75 = _bm("pH_med")
            n_ak, ak_m, ak_25, ak_75 = _bm("Alk_mgCaCO3_med")
            n_ca, ca_m, ca_25, ca_75 = _bm("Ca_med_mgL")
            n_s4, s4_m, s4_25, s4_75 = _bm("SO4_med_mgL")
            an_s = sub_obs[sub_obs["DO_mgL"] < 1.0]
            an_fe = an_s["SFe_mgL"].dropna()
            hc_rows.append(dict(
                entity=label, station_or_scope=scope_id, tier="Open_Tier", setting=setting,
                context_scope="all_year_hypolimnetic_context", n_unit="basins", ca_fraction=ca_frac_lbl,
                n_ph=n_ph, pH_med=ph_m, pH_p25=ph_25, pH_p75=ph_75,
                n_alk=n_ak, alk_CaCO3_med_mgL=ak_m, alk_CaCO3_p25=ak_25, alk_CaCO3_p75=ak_75,
                n_ca=n_ca, ca_med_mgL=ca_m, ca_p25=ca_25, ca_p75=ca_75,
                n_so4=n_s4, so4_med_mgL=s4_m, so4_p25=s4_25, so4_p75=s4_75,
                n_temp=0, temp_med_C=np.nan, dT_all_med_C=np.nan, dT_all_p90_C=np.nan, dT_anox_n=0, dT_anox_med_C=np.nan,
                anox_n_mn=int(len(an_s)),
                anox_mn_gt005_pct=round(100.0 * float((an_s["SMn_mgL"] > 0.05).mean()), 1) if len(an_s) else np.nan,
                anox_n_fe=int(len(an_fe)),
                anox_fe_gt030_pct=round(100.0 * float((an_fe > 0.30).mean()), 1) if len(an_fe) else np.nan,
            ))

        _add_open_group(
            "EU GFQA 27 basins (diss.)", "GFQA_v3_27stns", "Carbonate/Alpine/calcareous",
            ohc[ohc["source"] == "UNEP_GEMStat_GFQA_v3"], open_obs[open_obs["source"] == "UNEP_GEMStat_GFQA_v3"],
            "19 Ca-Tot, 1 Ca-Dis",
        )
        _add_open_group(
            "USGS carb./montane 6 basins (diss.)", "USGS_CARB_MONTANE_6", "Carbonate/montane",
            ohc[(ohc["source"] == "USGS_WQP_NWIS") & (ohc["geology_guild"] == "Carbonate / Alpine & Calcareous")],
            open_obs[(open_obs["source"] == "USGS_WQP_NWIS") & (open_obs["geology_guild"] == "Carbonate / Alpine & Calcareous")],
            "Ca-Dis",
        )
        _add_open_group(
            "USGS soft/alluvial 4 res. (diss.)", "USGS_SOFT_ALLUV_4", "Soft-water siliciclastic/alluvial",
            ohc[(ohc["source"] == "USGS_WQP_NWIS") & (ohc["geology_guild"] == "Soft-Water Siliciclastic / Crystalline")],
            open_obs[(open_obs["source"] == "USGS_WQP_NWIS") & (open_obs["geology_guild"] == "Soft-Water Siliciclastic / Crystalline")],
            "Ca-Dis",
        )
        _add_open_group(
            "Virginia LTREB 2 res. (diss.)", "LTREB_FCR_BVR", "Soft-water crystalline",
            ohc[ohc["source"] == "Virginia_LTREB_EDI"], open_obs[open_obs["source"] == "Virginia_LTREB_EDI"],
            "Ca-Dis",
        )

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

    # ARG00008 alkalinity unit-era split (2000-2004 me/L vs 1986/2005-2006 mg/L), plus era EC & Ca proof
    a8 = alk[(alk["sid"] == "ARG00008") & (alk["z"] >= 5.0) & alk["row_qa_clean"]].copy()
    a8_me = a8[a8["Unit"].astype(str).str.lower().str.contains("me/l")]
    a8_mg = a8[a8["Unit"].astype(str).str.lower().str.contains("mg/l")]
    a8_ec = ec[(ec["sid"] == "ARG00008") & (ec["z"] >= 5.0) & ec["row_qa_clean"]].copy()
    a8_ca = ca[(ca["sid"] == "ARG00008") & (ca["z"] >= 5.0) & ca["row_qa_clean"]].copy()
    a8_ec["yr"] = [d.year for d in a8_ec["date"]]
    a8_ca["yr"] = [d.year for d in a8_ca["date"]]
    ec_me = a8_ec[a8_ec["yr"].between(2000, 2004)]["val_half"]
    ec_mg = a8_ec[a8_ec["yr"].isin([1986, 2005, 2006])]["val_half"]
    ca_me = a8_ca[a8_ca["yr"].between(2000, 2004)]["val_half"]
    ca_mg = a8_ca[a8_ca["yr"].isin([1986, 2005, 2006])]["val_half"]

    # 5. Independent Global South warm-monomictic spring->summer DO carryover replication (aggregate-only)
    open_emp_syn = json.loads((DATA / "v6_global_dedup_empirical_summary.json").read_text(encoding="utf-8"))
    df_co_sum, df_co_basins, co_syn = _build_carryover_replication(st, o2, tmp, open_emp_syn)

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
        data_policy="Controlled-access (Limited tier). Author-derived aggregate statistics only, with author-chosen small-cell suppression (n < 3 -> null for all summary metrics; n < 6 -> null for quartiles p25/p75; singleton bins excluded from pooled anoxic rates). No observation-level records are transferred; note the GEMStat Declaration Clause 1 does not specify a numeric safe-harbour threshold.",
        min_cell_suppression_n=MIN_CELL_N,
        min_iqr_suppression_n=MIN_IQR_N,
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
                meL_era_EC_med_uScm=round(float(ec_me.median()), 1) if len(ec_me) >= MIN_CELL_N else None,
                meL_era_Ca_med_mgL=round(float(ca_me.median()), 1) if len(ca_me) >= MIN_CELL_N else None,
                mgL_era_n=int(len(a8_mg)),
                mgL_era_years=f"{str(a8_mg['Sample Date'].min())[:4]}-{str(a8_mg['Sample Date'].max())[:4]}",
                mgL_era_med_mg_CaCO3=round(float(a8_mg["val_half"].median()), 1),
                mgL_era_EC_med_uScm=round(float(ec_mg.median()), 1) if len(ec_mg) >= MIN_CELL_N else None,
                mgL_era_Ca_med_mgL=round(float(ca_mg.median()), 1) if len(ca_mg) >= MIN_CELL_N else None,
                note="Era-level EC and Ca-Dis summaries do not double across eras, suggesting an unconfirmed reporting-era/method-unit shift rather than a doubling of hardness (not sample-matched proof); Ca-Dis (unit-consistent) and pH serve as primary cross-basin indicators.",
            ),
        ),
        carryover_replication=co_syn,
    )

    # Anti-redistribution self-check: zero date/time/raw-value columns & strict small-cell suppression
    forbidden_cols = {
        "date", "sample date", "sample time", "datetime", "sample_date", "sample_time",
        "value", "do", "do_mgl", "do_spr", "do_sum", "temp", "t_c", "mn_mgl", "fe_mgl", "smn_mgl", "sfe_mgl",
    }
    for csv_p in [
        DATA / "v6_gemstat_limited_screening_ledger.csv",
        DATA / "v6_gemstat_limited_non_euro_summary.csv",
        DATA / "v6_gemstat_limited_hydrochem_summary.csv",
        DATA / "v6_gemstat_limited_carryover_summary.csv",
        DATA / "v6_gemstat_limited_carryover_basins.csv",
    ]:
        cols_l = {c.strip().lower() for c in pd.read_csv(csv_p, nrows=0).columns}
        assert not (cols_l & forbidden_cols), f"Forbidden col in {csv_p.name}: {cols_l & forbidden_cols}"
    sc_bad = df_sum[df_sum["n_samples"] < MIN_CELL_N]
    for vcol in ("median_Mn_mgL", "iqr_Mn_p25", "iqr_Mn_p75", "exceed_EPA_Mn_005_pct", "exceed_WHO_Mn_008_pct", "year_min", "year_max"):
        assert sc_bad[vcol].isna().all(), f"Unsuppressed small cell in {vcol}!"
    assert df_sum[df_sum["n_samples"] < MIN_IQR_N][["iqr_Mn_p25", "iqr_Mn_p75"]].isna().all().all(), "Unsuppressed Mn IQR for n < 6!"
    assert df_sum[df_sum["n_fe_samples"] < MIN_IQR_N][["iqr_Fe_p25", "iqr_Fe_p75"]].isna().all().all(), "Unsuppressed Fe IQR for n < 6!"
    assert (df_co_basins["n_paired_years"] >= MIN_CELL_N).all(), "Small cell in carryover basins!"

    syn_clean = _clean_json(syn)
    out_json = DATA / "v6_gemstat_limited_non_euro_summary.json"
    out_json.write_text(json.dumps(syn_clean, indent=2, allow_nan=False), encoding="utf-8")
    print("[OK] Generated disclosure-safe aggregate GEMStat Limited files.")
    print(f"  2 multi-anox res (AR+MA2): n={len(p_res2_tot)}, anox={len(an_res2)}, Mn>0.05={syn_clean['retained_total_tier']['n_reservoirs_2multianox_anox_mn_gt005_pct']}% (WHO {syn_clean['retained_total_tier']['n_reservoirs_2multianox_anox_mn_gt008_pct']}%), Fe>0.30={syn_clean['retained_total_tier']['n_reservoirs_2multianox_anox_fe_gt030_pct']}%")
    print(f"  Equal-wt 2 res: Mn>0.05={syn_clean['retained_total_tier']['equal_weight_2res_anox_mn_gt005_pct']}%, Fe>0.30={syn_clean['retained_total_tier']['equal_weight_2res_anox_fe_gt030_pct']}%")
    print(f"  AR day-level: rho={ar_blk['day_spearman_DO_Mn_rho']} (P={ar_blk['day_spearman_DO_Mn_p']}), day_MWU_Mn={ar_blk['day_mwu_two_sided_Mn_p']}, yb95_Mn={ar_blk['year_block_boot95_Mn_diff_mgL']}, yb95_Fe={ar_blk['year_block_boot95_Fe_diff_mgL']}")
    print(f"  MA2 day-level: rho={ma2_blk['day_spearman_DO_Mn_rho']} (P={ma2_blk['day_spearman_DO_Mn_p']}), day_MWU_Mn={ma2_blk['day_mwu_two_sided_Mn_p']}, yb95_Mn={ma2_blk['year_block_boot95_Mn_diff_mgL']}, yb95_Fe={ma2_blk['year_block_boot95_Fe_diff_mgL']}")
    print(f"  Fe-independent: MA2 n={len(mar2_fe_ind)} ({len(mar2_fe_ind_an)} anox, med={syn_clean['sensitivities']['fe_independent_pairing']['MAR00002_anox_Fe_med']}, >0.30={syn_clean['sensitivities']['fe_independent_pairing']['MAR00002_anox_Fe_gt030_pct']}%) | Fe-only CHL stns={len(fe_only_chl_sids)} (other={len(fe_only_other_sids)}) | O2-sat extra keys={len(sat_only_mnt)}")
    print(f"  Carryover Chile primary ({co_syn['n_chl_unique_lakes_primary']} unique basins, min sep {co_syn['min_pairwise_sep_km']} km): {co_syn['specs']['CHL_F5_JFM_1CAN_LAKE']} | LOLO={co_syn['primary_lolo_beta_range']}")
    print(f"  ARG00008 alk eras: {syn_clean['sensitivities']['ARG00008_alkalinity_unit_eras_ge5m']}")
    print(df_hc[["entity", "n_ph", "pH_med", "n_alk", "alk_CaCO3_med_mgL", "n_ca", "ca_med_mgL", "so4_med_mgL", "anox_mn_gt005_pct", "anox_fe_gt030_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
