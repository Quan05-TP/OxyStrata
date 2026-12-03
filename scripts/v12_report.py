"""Regenerate bilingual TeX values from staged physical and field results."""
from __future__ import annotations

import shutil
import statsmodels.formula.api as smf
from v12_run_glm_diode import RAIN_RATE_M_D, SNOW_RATE_M_D, WIND_2M_TO_10M
from v11_simstrat import DATES
import itertools
from pathlib import Path
import numpy as np
import pandas as pd

from v11_run_seasonal_diode import exact
from v11_simstrat import DATA, ROOT
import v11_report


def read_rt(fname: str) -> pd.DataFrame:
    return pd.read_csv(DATA / fname, float_precision="round_trip")


def fmt_p(p: float) -> str:
    if p < 1e-3:
        exp = int(np.floor(np.log10(p)))
        mant = p / (10.0 ** exp)
        return f"{mant:.2f} \\times 10^{{{exp}}}"
    if p < 0.01:
        return f"{p:.4f}"
    return f"{p:.3f}"


def compute_v12_values() -> tuple[dict[str, str], list[str]]:
    # Ensure V11 report & base values are up-to-date first
    (ROOT / "tex").mkdir(exist_ok=True)
    v11_report.run(write_summary=False)
    shutil.copyfile(ROOT / "tex/v11_values.tex", ROOT / "tex/values_primary.tex")
    v: dict[str, str] = {}
    lines: list[str] = ["# V12.1 audit results"]

    # 1. Simstrat Ice-Cap Energy Budget & Two-Gate Baseline
    base = read_rt("v12_simstrat_22lakes_ice_energy_baseline.csv")
    feas = read_rt("v11_seasonal_feasibility_summary.csv").query("window=='Overturn'")
    mb = base.merge(feas[["lake_id", "feasibility_25"]], on="lake_id", validate="one_to_one")
    weak = mb[mb.feasibility_25 == "unbracketed_outside_tolerance"]
    prim = mb[mb.feasibility_25 == "attained_primary_tolerance"]
    near = mb[mb.feasibility_25 == "bracketed_outside_tolerance"]
    v.update(
        IceGateWeakIceDays=f"{weak.ice_days_yr.median():.1f}",
        IceGateWeakIceM=f"{weak.ov_ice_m.median():.3f}",
        IceGateWeakIceFrac=f"{100.0 * weak.ov_ice_frac.median():.0f}",
        IceGateWeakQnet=f"{weak.ov_qnet_wm2.median():+.1f}",
        IceGatePrimIceDays=f"{prim.ice_days_yr.median():.1f}",
        IceGatePrimIceM=f"{prim.ov_ice_m.median():.3f}",
        IceGatePrimIceFrac=f"{100.0 * prim.ov_ice_frac.median():.0f}",
        IceGatePrimQnet=f"{prim.ov_qnet_wm2.median():+.1f}",
        IceGateNearIceDays=f"{near.ice_days_yr.median():.1f}",
        IceGateNearIceM=f"{near.ov_ice_m.median():.3f}",
        IceGateNearQnet=f"{near.ov_qnet_wm2.median():+.1f}",
        IceGateSeasonalIceN=str(int(base.has_seasonal_ice.sum())),
        IceGateIceFreeN=str(int((~base.has_seasonal_ice).sum())),
        IceGateMinOpenGap=str(int(base.openmix_onset_gap_d.min())),
        IceGateMaxIceOverall=f"{base.max_ice_m.max():.2f}",
    )

    # 2. Simstrat Isolated Single-Year Pulses (2017, 2019, 2021)
    sim_iso = read_rt("v12_simstrat_22lakes_isolated_pulses.csv")
    sA = sim_iso[sim_iso.protocol == "A_isolated"].groupby(["lake_id", "window"], as_index=False)[
        ["d_qh_7", "d_qh_30", "d_qh_90", "d_qh_180", "d_qh_365", "d_qh_summer", "d_avd_30"]
    ].mean()

    for w1, w2, tag in [("Overturn", "Onset", "IsoOvOn"), ("OpenMix", "Onset", "IsoOmOn")]:
        for lag, ltag in [("7", "Seven"), ("30", "Thirty"), ("90", "Ninety"), ("180", "HalfYr"), ("365", "OneYr")]:
            pv = sA.pivot(index="lake_id", columns="window", values=f"d_qh_{lag}")
            d = pv[w1] - pv[w2]
            p_ex = exact(d.to_numpy())
            v[f"{tag}{ltag}Mean"] = f"{d.mean():+.2f}"
            v[f"{tag}{ltag}Med"] = f"{d.median():+.2f}"
            v[f"{tag}{ltag}Pos"] = str(int((d > 0).sum()))
            v[f"{tag}{ltag}P"] = fmt_p(p_ex)
            v[f"{tag}{ltag}Praw"] = f"{p_ex:.4g}"

    # Isolated Protocol B (+25.0 ± 0.25 MJ m^-2 on 2019)
    sB = sim_iso[sim_iso.protocol == "B_isolated"]
    ok_b = sB.pivot(index="lake_id", columns="window", values="matched_025")
    for w, wt in [("Overturn", "Ov"), ("OpenMix", "Om"), ("Onset", "On"), ("August", "Au")]:
        v[f"IsoBMatch{wt}"] = str(int(ok_b[w].sum()))
    for w1, w2, tag in [("Overturn", "Onset", "IsoBOvOn"), ("OpenMix", "Onset", "IsoBOmOn")]:
        ids = ok_b.index[ok_b[w1] & ok_b[w2]]
        p30 = sB.pivot(index="lake_id", columns="window", values="d_qh_30").loc[ids]
        pa30 = sB.pivot(index="lake_id", columns="window", values="d_avd_30").loc[ids]
        d = p30[w1] - p30[w2]
        da = pa30[w1] - pa30[w2]
        v[f"{tag}N"] = str(len(ids))
        v[f"{tag}Mean"] = f"{d.mean():+.2f}"
        v[f"{tag}Med"] = f"{d.median():+.2f}"
        v[f"{tag}Lo"] = f"{d.quantile(0.25):+.2f}"
        v[f"{tag}Hi"] = f"{d.quantile(0.75):+.2f}"
        v[f"{tag}Pos"] = str(int((d > 0).sum()))
        v[f"{tag}P"] = fmt_p(exact(d.to_numpy()))
        v[f"{tag}Praw"] = f"{exact(d.to_numpy()):.4g}"
        v[f"{tag}OxyP"] = f"{exact(da.to_numpy()):.3f}"

    # 3. Realized vs Prescribed AED2 Sediment Oxygen Flux
    sod = read_rt("v12_simstrat_22lakes_realized_sod.csv")
    for gval, gtag in [(0.0, "Zero"), (0.25, "Qtr"), (0.50, "Half"), (0.85, "High"), (1.38, "Max")]:
        g = sod[np.isclose(sod.gamma, gval)]
        v[f"SodPresc{gtag}"] = f"{g.prescribed_ratio.iloc[0]:.3f}"
        v[f"SodReal{gtag}"] = f"{g.realized_ratio.median():.3f}"
        v[f"SodRealLo{gtag}"] = f"{g.realized_ratio.quantile(0.25):.3f}"
        v[f"SodRealHi{gtag}"] = f"{g.realized_ratio.quantile(0.75):.3f}"
    g_max = sod[np.isclose(sod.gamma, 1.38)]
    damp_pct = 100.0 * (1.0 - g_max.realized_ratio.median() / g_max.prescribed_ratio.iloc[0])
    v["SodMaxDampPct"] = f"{damp_pct:.1f}"

    # 4. Independent Second Physical Model: GLM v3.0.5 (22 Lakes)
    glm_iso = read_rt("v12_glm_22lakes_isolated_pulses.csv")
    gA = glm_iso[glm_iso.protocol == "A_isolated_GLM"].groupby(["lake_id", "window"], as_index=False)[
        ["d_qh_7", "d_qh_30", "d_qh_90", "d_qh_own_30", "d_qh_summer"]
    ].mean()
    for lag, ltag in [("7", "Seven"), ("30", "Thirty"), ("90", "Ninety")]:
        gp = gA.pivot(index="lake_id", columns="window", values=f"d_qh_{lag}")
        sp = sA.pivot(index="lake_id", columns="window", values=f"d_qh_{lag}")
        gd = gp["OpenMix"] - gp["Onset"]
        sd = sp["OpenMix"] - sp["Onset"]
        p_g = exact(gd.to_numpy())
        v[f"Glm{ltag}Mean"] = f"{gd.mean():+.2f}"
        v[f"Glm{ltag}Med"] = f"{gd.median():+.2f}"
        v[f"Glm{ltag}Pos"] = str(int((gd > 0).sum()))
        v[f"Glm{ltag}P"] = fmt_p(p_g)
        v[f"Glm{ltag}Praw"] = f"{p_g:.4g}"
        v[f"CrossRho{ltag}"] = f"{sd.corr(gd, method='spearman'):.3f}"

    gp_own = gA.pivot(index="lake_id", columns="window", values="d_qh_own_30")
    gd_own = gp_own["OpenMix"] - gp_own["Onset"]
    v["GlmOwnThirtyMean"] = f"{gd_own.mean():+.2f}"
    v["GlmOwnThirtyPos"] = str(int((gd_own > 0).sum()))
    v["GlmOwnThirtyP"] = fmt_p(exact(gd_own.to_numpy()))

    # Regime breakdown (6 ice-free/weak vs 16 seasonal-ice)
    sp30 = sA.pivot(index="lake_id", columns="window", values="d_qh_30")
    gp30 = gA.pivot(index="lake_id", columns="window", values="d_qh_30")
    bidx = base.set_index("lake_id")
    for mask_val, rtag in [(False, "IceFree"), (True, "IceCov")]:
        ids = bidx.index[bidx.has_seasonal_ice == mask_val]
        sd = sp30.loc[ids, "OpenMix"] - sp30.loc[ids, "Onset"]
        gd = gp30.loc[ids, "OpenMix"] - gp30.loc[ids, "Onset"]
        v[f"Sim{rtag}N"] = str(len(ids))
        v[f"Sim{rtag}Mean"] = f"{sd.mean():+.2f}"
        v[f"Sim{rtag}Pos"] = str(int((sd > 0).sum()))
        v[f"Sim{rtag}P"] = fmt_p(exact(sd.to_numpy()))
        v[f"Glm{rtag}Mean"] = f"{gd.mean():+.2f}"
        v[f"Glm{rtag}Pos"] = str(int((gd > 0).sum()))
        v[f"Glm{rtag}P"] = fmt_p(exact(gd.to_numpy()))

    # GLM conductive sediment heat exchange sensitivity (2019)
    g0 = glm_iso[(glm_iso.protocol == "A_isolated_GLM") & (glm_iso.target_year == 2019)].pivot(index="lake_id", columns="window", values="d_qh_30")
    g1 = glm_iso[glm_iso.protocol == "A_isolated_GLM_sed"].pivot(index="lake_id", columns="window", values="d_qh_30")
    d0 = g0["OpenMix"] - g0["Onset"]
    d1 = g1["OpenMix"] - g1["Onset"]
    v["GlmSedOffMean"] = f"{d0.mean():+.2f}"
    v["GlmSedOffPos"] = str(int((d0 > 0).sum()))
    v["GlmSedOffP"] = fmt_p(exact(d0.to_numpy()))
    v["GlmSedOnMean"] = f"{d1.mean():+.2f}"
    v["GlmSedOnPos"] = str(int((d1 > 0).sum()))
    v["GlmSedOnP"] = fmt_p(exact(d1.to_numpy()))
    v["GlmSedDampPct"] = f"{100.0 * (1.0 - d1.mean() / d0.mean()):.1f}"

    v["SedChange"] = f"{100*(d1.mean()/d0.mean()-1):.4f}"
    v["SedDisplayChange"] = f"{100*(float(v['GlmSedOnMean'])/float(v['GlmSedOffMean'])-1):.1f}"

    # GLM Protocol B matched (2019)
    gB = glm_iso[glm_iso.protocol == "B_isolated_GLM"]
    ok_gb = gB.pivot(index="lake_id", columns="window", values="matched_025")
    ids_gb = ok_gb.index[ok_gb["OpenMix"] & ok_gb["Onset"]]
    pgb = gB.pivot(index="lake_id", columns="window", values="d_qh_30").loc[ids_gb]
    dgb = pgb["OpenMix"] - pgb["Onset"]
    v["GlmBMatchN"] = str(len(ids_gb))
    v["GlmBMean"] = f"{dgb.mean():+.2f}"
    v["GlmBMed"] = f"{dgb.median():+.2f}"
    v["GlmBPos"] = str(int((dgb > 0).sum()))
    v["GlmBP"] = f"{exact(dgb.to_numpy()):.4f}"

    # 5. EPA NLA 2007-2022 Within-Lake Longitudinal Panel (200 deep repeat lakes)
    nla_fe = read_rt("v12_nla_longitudinal_fe.csv")
    nla_diff = read_rt("v12_nla_longitudinal_diffs.csv")
    v["NlaRepLakes"] = str(len(nla_diff))
    v["NlaRepSpanMax"] = str(int(nla_diff.span_years.max()))
    v["NlaRepSpanMed"] = str(int(nla_diff.span_years.median()))
    sub_fe = nla_fe[(nla_fe.cohort == "deep_6m") & (nla_fe.opt_proxy == "ln_color")]
    for spec, stag in [("Lake_FE", "NlaLfe"), ("TwoWay_Lake_Cycle_FE", "NlaTwfe")]:
        g = sub_fe[sub_fe.spec == spec].set_index("outcome")
        v[f"{stag}Visits"] = str(int(g.loc["H17", "n_visits"]))
        for ycol, ytag in [("H17", "H17"), ("o_bot", "DO"), ("t_bot", "Tbot"), ("z_th", "Zth"), ("bottom_anoxia", "Anox")]:
            r = g.loc[ycol]
            v[f"{stag}{ytag}Chl"] = f"{r.beta_chla:+.3f}"
            v[f"{stag}{ytag}ChlP"] = f"{r.p_chla:.4f}"
            v[f"{stag}{ytag}Col"] = f"{r.beta_opt:+.3f}"
            v[f"{stag}{ytag}ColP"] = f"{r.p_opt:.4f}"


    # Protocol settings used for the archived experiments and sampling designs.
    v.update(SimVersion="3.05", GlmVersion="3.0.5", StepSim=30,
             SpinYear=DATES[0].year, EndYear=DATES[-1].year, PulseAmp=4, PulseDays=14,
             SearchStart=1, SearchEnd=182, Drho="0.10", Dtemp="1.5", Cells=96,
             TargetHeat="25.0", MatchTol="0.25", WindowAfter=4, LowTarget=10, AltTarget=15,
             AnoxLimit=1, IceMin="0.01", IceDays=5, IceYears=5, Cold=17, Cool=20, OxyLimit=3,
             Thin=1, HeatQuant=90, BiwaDepth=65, BiwaBand=10, CrossDepth=8,
             DoyStart=152, DoyEnd=273, RepeatDepth=6, NlaFirst=2007, NlaEnd=2022,
             DarkCut="0.85", HighSSP="SSP5-8.5", MidSSP="SSP2-4.5",
             EffPartial=60, EffFull=100, ClimateModels=5, Confidence=95,
             OptTailLo=35, OptTailHi=65, OptFolds=5, RootZero=0,
             RainRate=f"{RAIN_RATE_M_D:.4f}", SnowRate=f"{SNOW_RATE_M_D:.4f}",
             WindHeight=f"{WIND_2M_TO_10M:.2f}")
    for tag, lag in zip(("Seven", "Thirty", "Ninety", "Half", "Year"), (7, 30, 90, 180, 365)):
        assert f"d_qh_{lag}" in sim_iso
        v["Lag"+tag] = lag
    for tag, year in zip(("Early", "Middle", "Late"), sorted(sim_iso.query("protocol=='A_isolated'").target_year.unique()), strict=True):
        v["Year"+tag] = year

    historical_values(v)
    diag = read_rt("v12_glm_22lakes_baseline_diagnostics.csv")
    frac = base.loc[base.has_seasonal_ice, "om_ice_frac"]
    v.update(DrawMax=f"{diag.glm_max_drawdown_m.max():.3f}", DrawMed=f"{diag.glm_max_drawdown_m.median():.3f}",
             NativeIceN=(diag.glm_ice_days_yr > 0).sum(), NativeIceMax=f"{diag.glm_max_ice_m.max():.3f}",
             NativeDaysMax=f"{diag.glm_ice_days_yr.max():.1f}", FallbackN=diag.fallback_geometry.sum(),
             AdjacentN=base.openmix_onset_gap_d.eq(1).sum(), OmIceMed=f"{frac.median():.3f}",
             OmIceMin=f"{frac.min():.3f}", OmIceMax=f"{frac.max():.3f}", OmIceHalf=frac.ge(.5).sum(),
             SedPairedP=f"{exact((d1-d0).to_numpy()):.3f}", GlmSedOffP=f"{exact(d0.to_numpy()):.4f}",
             SimAbsolutePos=sp30.OpenMix.gt(0).sum(), GlmNe=f"{(gp30.OpenMix-gp30.Onset)['CH_1339']:+.4f}",
             SimNe=f"{(sp30.OpenMix-sp30.Onset)['CH_1339']:+.4f}")
    winter = sim_iso.query("protocol=='A_isolated' and window=='Overturn'").groupby("lake_id").mean(numeric_only=True)
    for tag, group in [("Weak", weak), ("Match", prim), ("Near", near)]:
        selected = winter.loc[group.lake_id]
        v[tag+"Flux"] = f"{selected.d_qnet_win_wm2.median():+.1f}"
        v[tag+"Storage"] = f"{selected.d_qt_post5.median():+.2f}"
        v[tag+"DaysLo"] = f"{group.ice_days_yr.min():.1f}"
        v[tag+"DaysHi"] = f"{group.ice_days_yr.max():.1f}"
    comp = read_rt("v12_twomodel_diode_comparison.csv").set_index(["protocol", "metric"])
    for window, tag in [("Overturn", "Ov"), ("OpenMix", "Om")]:
        own = gp_own[window] - gp_own.Onset
        v.update({tag+"FixedMean":f"{own.mean():+.2f}", tag+"FixedMed":f"{own.median():+.2f}",
                  tag+"FixedPos":own.gt(0).sum(), tag+"FixedP":f"{exact(own.to_numpy()):.6f}"})
        for lag in (7, 30, 90):
            metric = f"d_qh_{lag}"
            row = comp.loc[(f"A_isolated_{window}_minus_Onset", metric)]
            series = []
            for model, frame in [("Sim", sA), ("Glm", gA)]:
                wide = frame.pivot(index="lake_id", columns="window", values=metric)
                delta = wide[window] - wide.Onset
                series.append(delta)
                p = exact(delta.to_numpy())
                prefix = "simstrat" if model=="Sim" else "glm"
                np.testing.assert_allclose([delta.mean(), delta.gt(0).sum(), p],
                                          row[[prefix+"_mean", prefix+"_pos", prefix+"_p"]].to_numpy(float))
                key = f"{tag}{lag}{model}"
                v.update({key+"Mean":f"{delta.mean():+.2f}", key+"Pos":delta.gt(0).sum(), key+"P":format_sig_p(p)})
            rho = series[0].corr(series[1], method="spearman")
            np.testing.assert_allclose(rho, row.cross_model_spearman)
            v[f"{tag}{lag}Rho"] = f"{rho:.3f}"
    common = ids_gb.intersection(ok_b.index[ok_b.OpenMix & ok_b.Onset])
    v["CommonN"] = len(common)
    for tag, data in [("Sim", sB), ("Glm", gB)]:
        q = data.pivot(index="lake_id", columns="window", values="d_qh_30").loc[common]
        d = q.OpenMix-q.Onset
        v[tag+"CommonMean"] = f"{d.mean():+.2f}"
        v[tag+"CommonP"] = f"{exact(d.to_numpy()):.4g}"

    lfe = sub_fe.query("spec=='Lake_FE'").set_index("outcome")
    fit = smf.ols("z_th ~ ln_chla + ln_color + t_surf + z_prof_max", data=nla_diff).fit(cov_type="HC3", use_t=True)
    v.update(NlaAnalyticYears=", ".join(lfe.loc["o_bot","years"].split("|")),
             NlaDof=lfe.loc["o_bot","n_lakes"]-1, NlaZLakes=lfe.loc["z_th","n_lakes"],
             NlaZVisits=lfe.loc["z_th","n_visits"], NlaDiffN=int(fit.nobs), NlaDiffDf=int(fit.df_resid),
             NlaFive=nla_diff.span_years.eq(5).sum(), NlaTen=nla_diff.span_years.eq(10).sum())
    for col, tag in [("ln_chla","Chl"),("ln_color","Col")]:
        v["Diff"+tag] = f"{fit.params[col]:+.3f}"
        v["Diff"+tag+"P"] = f"{fit.pvalues[col]:.4f}"
    cross = v11_report.read("nla_ols_clean").set_index(["target","driver"])
    reversals = []
    for (target, driver), r in cross.iterrows():
        suffix = "chla" if driver=="ln_chla" else "opt"
        other = lfe.loc[target]
        if r.beta * other["beta_"+suffix] < 0:
            assert r.lo < 0 < r.hi and other["lo_"+suffix] < 0 < other["hi_"+suffix]
            key = "Rev"+{"z_th":"Zth","H17":"H17","bottom_anoxia":"Anox"}[target]
            v[key+"Cross"] = f"{r.beta:+.3f}"
            v[key+"Within"] = f"{other['beta_'+suffix]:+.3f}"
            reversals.append(f"{driver}, {target} ({v[key+'Cross']} to {v[key+'Within']})")
    assert len(reversals)==3
    macros = [r"\newcommand{\VT}[1]{\csname StudyExt#1\endcsname}"]
    macros.extend(r"\expandafter\def\csname StudyExt"+k+r"\endcsname{"+str(val)+"}" for k,val in sorted(v.items()))
    content = "\n".join(macros)+"\n"
    for name in ("v12_values.tex", "values_extended.tex"):
        (ROOT/"tex"/name).write_text(content, encoding="utf-8")
    lines.extend([
        f"Winter fixed-pulse median flux anomalies were {v['WeakFlux']} and {v['MatchFlux']} W/m² in unbracketed and matched groups. Retained storage medians were {v['WeakStorage']} and {v['MatchStorage']} MJ/m².",
        f"GLM formed ice in {v['NativeIceN']} lakes. Maximum baseline drawdown was {v['DrawMax']} m. Fixed-boundary day-30 OpenMix minus Onset was {v['OmFixedMean']} MJ/m². Day-90 common-boundary agreement was weak (rho {v['Om90Rho']}).",
        f"Matched in both models (n={len(common)}), mean contrasts were {v['SimCommonMean']} and {v['GlmCommonMean']} MJ/m². The 2019 sediment-on change was {v['SedChange']}% ({v['SedDisplayChange']}% from the displayed {v['GlmSedOffMean']} and {v['GlmSedOnMean']} means), paired P={v['SedPairedP']}.",
        f"Three analytical survey cycles contributed. The thermocline difference had {v['NlaDiffN']} finite endpoints. Sign reversals with intervals spanning zero: "+", ".join(reversals),
    ])
    lines.extend([
        f"In Simstrat, {v['IsoBMatchOv']} winter, {v['IsoBMatchOm']} pre-onset and {v['IsoBMatchOn']} onset pulses matched the isolated target. The {v['IsoBOmOnN']} joint pre-onset/onset matches averaged {v['IsoBOmOnMean']} MJ/m² (P={v['IsoBOmOnPraw']}). Cumulative anoxia gave P={v['IsoBOmOnOxyP']}.",
        f"The 2019 GLM matched result across {v['GlmBMatchN']} lakes was {v['GlmBMean']} MJ/m² (P={v['GlmBP']}). Across the {v['CommonN']} common matches the respective exact tests gave P={v['SimCommonP']} and P={v['GlmCommonP']}. Neuchâtel had opposite fixed-forcing day-30 contrasts (Simstrat {v['SimNe']}, GLM {v['GlmNe']} MJ/m²).",
        f"At the highest elasticity, the prescribed sediment oxygen-demand ratio was {v['SodPrescMax']} and the realized median was {v['SodRealMax']} (IQR {v['SodRealLoMax']}–{v['SodRealHiMax']}). Realized uptake depends on oxygen and temperature.",
        f"Lake fixed effects across {v['NlaRepLakes']} lakes and {v['NlaLfeVisits']} visits gave bottom-oxygen slopes of {v['NlaLfeDOChl']} (chlorophyll, P={v['NlaLfeDOChlP']}) and {v['NlaLfeDOCol']} (colour, P={v['NlaLfeDOColP']}) using cluster t with {v['NlaDof']} df. Adding cycle effects gave {v['NlaTwfeDOChl']} for chlorophyll (P={v['NlaTwfeDOChlP']}).",
        f"Thermocline first differences used one endpoint pair per lake. HC3 with residual t ({v['NlaDiffDf']} df) gave {v['DiffChl']} (P={v['DiffChlP']}) and {v['DiffCol']} (P={v['DiffColP']}) for chlorophyll and colour.",
        f"Frozen prediction SHA-256: {v11_report.FREEZE_SHA256}.",
    ])
    (ROOT/"V12_Execution_Summary.md").write_text("\n\n".join(lines)+"\n",encoding="utf-8")
    print(f"Generated {len(v)} extended definitions and both neutral TeX inputs.")
    return v, lines


def format_sig_p(p):
    if p < .001:
        exp = int(np.floor(np.log10(p)))
        return f"{p / 10**exp:.2f}" + r"\times 10^{" + str(exp) + "}"
    return f"{p:.3g}"


def historical_values(v):
    read = v11_report.read
    roots = read("gamma_star_22lakes_multidose").drop_duplicates(["lake_id","kd_fraction"]).pivot(
        index="lake_id", columns="kd_fraction", values="gamma_star_h17")
    correlations = [roots[a].corr(roots[b],method="spearman") for a,b in itertools.combinations(roots.columns,2)]
    eq = read("gamma_star_equation").iloc[0]
    l1 = read("l1_strata").query("feature=='water_hw_surf'").set_index("outcome")
    nz = read("nz_fe_logit_clean").query("analysis=='FE_logit' and outcome=='anoxic' and predictor=='z_days_since_winter'").iloc[0]
    par = read("nz_par_correlations").query("assignment=='exclude_ambiguous' and outcome=='do_late' and test=='pearson'").iloc[0]
    biwa = read("biwa_statistics").iloc[0]
    kills = read("us_kills_date_bootstrap").query("metric=='spring_advance_days'").iloc[0]
    summer = read_rt("v7_hygienic_5state_fishkills.csv").query("category=='HYGIENIC_NATURAL' and 7<=month<=9")
    assert len(summer)==kills.n
    sw = read("sweden_fe").query("feature=='jja_silent_anom_p5'").iloc[0]
    cv = read("sweden_cv_clean").query("endpoint=='lost_cold'")
    gain = cv.query("scheme=='stratified' and model=='depth_TP_TOC'").gain_vs_depth
    space = cv.query("scheme=='spatial'").set_index("model").auc
    h = read("nla_hurdle_clean").set_index("regime")
    bench = read("v5_benchmarks")
    eu = bench[bench.label.str.contains("M2b") & bench.label.str.contains("LCO: North_America -> Europe")]
    cohort = read("global_map")
    cn = read("china_oxygen").set_index("dual_decline")
    grid = read("unseen16_calibration_grid")
    gamma = sorted(read_rt("v12_simstrat_22lakes_realized_sod.csv").gamma.unique())
    v.update(RankLo=f"{min(correlations):.3f}", RankHi=f"{max(correlations):.3f}",
             Intercept=f"{eq.intercept:.5f}", CoefO=f"{eq.do_bot:.5f}", CoefZ=f"{abs(eq.ln_zmax):.5f}",
             CoefK=f"{abs(eq.ln_kd):.5f}", TrainR=f"{eq.lolo_log_r2:.3f}",
             CoolOR=f"{l1.loc['Obs_H20_Collapse','or_val']:.2f}", AnoxOR=f"{l1.loc['Obs_Bottom_Anoxia_1mg','or_val']:.2f}",
             NzTimeOR=f"{nz.estimate:.2f}", BiwaR=f"{biwa.annual_spearman:.2f}", BiwaP=f"{biwa.p_exact:.3f}",
             ParR=f"{par.r:.3f}", ParP=f"{par.p:.4f}", KillN=len(summer), ColdKills=summer.is_coldwater.sum(),
             Advance=f"{kills.estimate:.2f}", SwSlope=f"{sw.beta:.3f}", SwP=f"{sw.p:.3f}",
             CvGain=f"{gain.median():+.3f}", CVLo=f"{gain.quantile(.025):+.3f}", CVHi=f"{gain.quantile(.975):+.3f}",
             SpaceDepth=f"{space['depth']:.3f}", SpaceChem=f"{space['depth_TP_TOC']:.3f}",
             HumicYes=h.loc["Humic-Dark","positive"], HumicN=h.loc["Humic-Dark","n_lakes"],
             AlgalYes=h.loc["Algal-Dark","positive"], AlgalN=h.loc["Algal-Dark","n_lakes"],
             SurvP=fmt_p(h.p_fisher.iloc[0]), EuFone=f"{eu.T17_O3_f1.item():.1f}",
             GlobalN=len(cohort), CohortBase=f"{cohort.c17_0.mean():.2f}", TargetDelta=f"{cohort.dc17_tp_targeted_only.mean():+.2f}",
             WesternN=cohort.macro_v5.str.contains("NA_|Europe").sum(), ChinaDualYes=cn.loc[True,"oxygen_increase"],
             ChinaDualN=cn.loc[True,"n"], ChinaOtherYes=cn.loc[False,"oxygen_increase"], ChinaOtherN=cn.loc[False,"n"],
             ChinaP=f"{cn.p.iloc[0]:.4f}", YearRef=read("cmip6").year_mid.min(),
             WindGrid=", ".join(f"{x:g}" for x in sorted(grid.fw.unique())),
             DemandGrid="$"+", ".join(f"{x:g}" for x in sorted(grid.fs.unique(),reverse=True))+"$",
             GammaGrid=", ".join(f"{x:.2f}" if x else "0" for x in gamma),
             GammaHalf=f"{gamma[2]:.2f}", GammaHigh=f"{gamma[-1]:.2f}")
    for key, dose in zip(("Low","Mid","Top"),sorted(roots.columns),strict=True):
        v["Dose"+key]=int(dose*100)


if __name__=="__main__":
    compute_v12_values()

