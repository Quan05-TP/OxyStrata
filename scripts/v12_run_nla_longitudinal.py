"""V12 Within-lake multi-cycle longitudinal analysis of US EPA NLA (contributing cycles: 2012, 2017, 2022).
Tests whether within-lake temporal changes in algal chlorophyll (ln Chl-a) vs humic color
(ln Color / ln DOC) over 5-10 years reproduce the cross-sectional optical-oxygen bifurcation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from v11_simstrat import ASSETS, DATA


def fit_within_lake_fe(df: pd.DataFrame, ycol: str, opt_col: str, two_way: bool = True) -> dict:
    """Proper dummy-variable lake FE (and optional survey-cycle FE) with lake-clustered SE."""
    d = df.dropna(subset=[ycol, "ln_chla", opt_col, "t_surf", "z_prof_max"]).copy()
    yr_cnt = d.groupby("geo_key")["cycle"].nunique()
    d = d[d["geo_key"].isin(yr_cnt[yr_cnt >= 2].index)].copy()
    formula = f"{ycol} ~ ln_chla + {opt_col} + t_surf + z_prof_max + C(geo_key)"
    if two_way:
        formula += " + C(cycle)"
    # Cluster-robust finite-sample covariance with explicit cluster-t reference (df = n_clusters - 1)
    m = smf.ols(formula, data=d).fit(
        cov_type="cluster",
        cov_kwds={"groups": d["geo_key"], "use_correction": True},
        use_t=True,
    )
    ci = m.conf_int()
    wt = m.t_test(f"ln_chla - {opt_col} = 0")
    out = {
        "spec": "TwoWay_Lake_Cycle_FE" if two_way else "Lake_FE",
        "opt_proxy": opt_col,
        "outcome": ycol,
        "inference_ref": f"cluster_t_df_{int(d['geo_key'].nunique()) - 1}",
        "n_visits": int(m.nobs),
        "n_lakes": int(d["geo_key"].nunique()),
        "years": "|".join(str(y) for y in sorted(d["year"].unique())),
        "beta_chla": float(m.params["ln_chla"]),
        "se_chla": float(m.bse["ln_chla"]),
        "lo_chla": float(ci.loc["ln_chla", 0]),
        "hi_chla": float(ci.loc["ln_chla", 1]),
        "p_chla": float(m.pvalues["ln_chla"]),
        "beta_opt": float(m.params[opt_col]),
        "se_opt": float(m.bse[opt_col]),
        "lo_opt": float(ci.loc[opt_col, 0]),
        "hi_opt": float(ci.loc[opt_col, 1]),
        "p_opt": float(m.pvalues[opt_col]),
        "beta_diff_chla_minus_opt": float(m.params["ln_chla"] - m.params[opt_col]),
        "p_diff_chla_vs_opt": float(wt.pvalue),
    }
    return out


def main():
    nla = pd.read_csv(ASSETS / "nla_s2_raw/epa_nla_all4_summary.csv")
    nla["year"] = pd.to_datetime(nla["date"]).dt.year
    # Preserve missing oxygen instead of coercing NaN to 0
    nla["bottom_anoxia"] = np.where(nla["o_bot"].notna(), (nla["o_bot"] < 1.0).astype(float), np.nan)
    nla["is_strat"] = (nla["t_surf"] - nla["t_bot"]) >= 2.0

    # Clean positive optical proxies (note: 2007 lacks non-missing color_pt; contributing cycles are 2012, 2017, 2022)
    base = nla[(nla["chla_ugl"] > 0) & (nla["color_pt"] > 0)].copy()
    base["ln_chla"] = np.log(base["chla_ugl"])
    base["ln_color"] = np.log(base["color_pt"])
    base["ln_doc"] = np.where(base["doc_mgl"] > 0, np.log(base["doc_mgl"]), np.nan)

    fe_rows = []
    cohorts = [
        ("deep_6m", base[base["z_prof_max"] >= 6.0]),
        ("deep_6m_strat", base[(base["z_prof_max"] >= 6.0) & base["is_strat"]]),
        ("deep_8m", base[base["z_prof_max"] >= 8.0]),
    ]
    outcomes = ["H17", "H20", "t_bot", "o_bot", "z_th", "bottom_anoxia"]
    for cname, cdf in cohorts:
        for opt_col in ("ln_color", "ln_doc"):
            for two_way in (False, True):
                for ycol in outcomes:
                    rec = fit_within_lake_fe(cdf, ycol, opt_col, two_way=two_way)
                    rec["cohort"] = cname
                    fe_rows.append(rec)

    df_fe = pd.DataFrame(fe_rows)
    df_fe.to_csv(DATA / "v12_nla_longitudinal_fe.csv", index=False)

    # First-difference earliest-to-latest survey cycle per lake on deep_6m,
    # selecting ENTIRE earliest and latest cycle rows so NaN endpoints are preserved (no false zero differences!).
    d6 = base[base["z_prof_max"] >= 6.0].dropna(subset=["H17", "o_bot", "t_bot", "ln_chla", "ln_color"]).sort_values(["geo_key", "cycle", "date"])
    yr_cnt = d6.groupby("geo_key")["cycle"].nunique()
    d6 = d6[d6["geo_key"].isin(yr_cnt[yr_cnt >= 2].index)].copy()
    val_cols = ["year", "z_prof_max", "t_surf", "t_bot", "o_bot", "z_th", "H17", "H20", "ln_chla", "ln_color", "ln_doc", "bottom_anoxia"]
    cyc = d6.groupby(["geo_key", "cycle"], as_index=False)[val_cols].median().sort_values(["geo_key", "cycle"])
    first = cyc.drop_duplicates("geo_key", keep="first").set_index("geo_key")
    last = cyc.drop_duplicates("geo_key", keep="last").set_index("geo_key")
    assert first.index.equals(last.index) and len(first) == 200
    diff = (last[val_cols] - first[val_cols]).reset_index()
    diff["year_first"] = first["year"].values.astype(int)
    diff["year_last"] = last["year"].values.astype(int)
    diff["span_years"] = diff["year_last"] - diff["year_first"]
    assert int(diff["z_th"].notna().sum()) == 175, f"Expected 175 finite z_th diffs, got {diff['z_th'].notna().sum()}"
    diff.to_csv(DATA / "v12_nla_longitudinal_diffs.csv", index=False)

    print("=== V12 NLA WITHIN-LAKE LONGITUDINAL (2012, 2017, 2022) HEADLINES ===")
    print(f"Deep (>=6m) repeat-cycle lakes: {len(diff)} (span {diff.span_years.min()}-{diff.span_years.max()} yr, median {diff.span_years.median():.0f} yr; finite z_th diffs: {diff.z_th.notna().sum()})")
    sub = df_fe[(df_fe.cohort == "deep_6m") & (df_fe.opt_proxy == "ln_color")]
    for spec, g in sub.groupby("spec"):
        print(f"\n  [{spec}]")
        for r in g.itertuples():
            print(f"    {r.outcome:13s} (n={r.n_visits:3d}, L={r.n_lakes:3d}): chla={r.beta_chla:+.3f} (p={r.p_chla:.4f}) | color={r.beta_opt:+.3f} (p={r.p_opt:.4f}) | diff p={r.p_diff_chla_vs_opt:.4f}")

    print("\n  [First-difference earliest->latest cycle, HC3]")
    for ycol in outcomes:
        dd = diff.dropna(subset=[ycol, "ln_chla", "ln_color", "t_surf", "z_prof_max"])
        m = smf.ols(f"{ycol} ~ ln_chla + ln_color + t_surf + z_prof_max", data=dd).fit(cov_type="HC3", use_t=True)
        wt = m.t_test("ln_chla - ln_color = 0")
        print(f"    d_{ycol:13s} (L={len(dd):3d}): chla={m.params['ln_chla']:+.3f} (p={m.pvalues['ln_chla']:.4f}) | color={m.params['ln_color']:+.3f} (p={m.pvalues['ln_color']:.4f}) | diff p={float(wt.pvalue):.4f}")


if __name__ == "__main__":
    main()
