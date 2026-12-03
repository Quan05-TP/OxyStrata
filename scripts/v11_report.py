"""Create shared bilingual numeric macros and an execution report from final CSVs."""
from pathlib import Path
import hashlib
import itertools
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, r2_score
from v11_run_seasonal_diode import exact
from v11_simstrat import ROOT,DATA,ASSETS,EXE,DATES,EVAL,lakes,weather,save

def read(name):
    return pd.read_csv(DATA / f"v11_{name}.csv", float_precision="round_trip")


def seasonal_feasibility(results, post, values):
    trials = read("seasonal_heat_matching_trials")
    keys = ["lake_id", "window"]
    trials["abs_error"] = (trials.achieved - 25).abs()
    groups = trials.groupby(keys)
    envelope = groups.agg(n_trials=("achieved","size"), max_amplitude_C=("amplitude","max"),
                          min_storage=("achieved","min"), max_storage=("achieved","max"),
                          min_abs_error=("abs_error","min")).reset_index()
    best = trials.loc[groups.abs_error.idxmin(), keys + ["amplitude","achieved"]]
    envelope = envelope.merge(best.rename(columns={"amplitude":"nearest_amplitude_C","achieved":"nearest_storage"}),
                              on=keys, validate="one_to_one")
    for target in (10,15,25):
        # The unchanged control adds a zero to each tested envelope.
        envelope[f"brackets_{target}"] = envelope.max_storage.ge(target)
        close = (trials.achieved-target).abs().le(.25).groupby([trials[k] for k in keys]).any()
        envelope = envelope.join(close.rename(f"attains_{target}_025"), on=keys)
    envelope = envelope.merge(post[keys+["qt","amplitude"]].rename(columns={"qt":"selected_storage","amplitude":"selected_amplitude_C"}),
                              how="left", on=keys, validate="one_to_one")
    for tolerance, label in [(0.25,"primary_025"),(0.30,"posthoc_030")]:
        chosen = envelope.selected_storage
        envelope[label] = (chosen-25).abs().le(tolerance).astype("boolean").where(chosen.notna())
    envelope["feasibility_25"] = np.select(
        [envelope.attains_25_025, envelope.brackets_25],
        ["attained_primary_tolerance","bracketed_outside_tolerance"],default="unbracketed_outside_tolerance")
    schedule = results.query("protocol=='A' and clock=='post'")
    weather_rows = []
    for _, lake in lakes().iterrows():
        air = weather(lake)[0]
        for pulse in schedule[schedule.lake_id.eq(lake.lake_id)].itertuples():
            days = EVAL & (DATES.dayofyear>=pulse.start_doy) & (DATES.dayofyear<=pulse.end_doy)
            weather_rows.append((lake.lake_id,pulse.window,air[days].mean()))
    envelope = envelope.merge(pd.DataFrame(weather_rows, columns=keys+["baseline_pulse_air_mean_C"]),
                              on=keys, validate="one_to_one")
    winter = envelope[envelope.window.eq("Overturn")]
    weak = ~winter.brackets_25 & ~winter.attains_25_025
    assert winter.loc[weak,"max_amplitude_C"].eq(16).all()
    near = winter[winter.brackets_25 & ~winter.attains_25_025].set_index("lake_id")
    winter_trials = trials[trials.window.eq("Overturn")]
    values.update(weakN=weak.sum(), otherN=(~weak).sum(), weakMin=f"{winter.loc[weak,'max_storage'].min():.3f}",
                  weakMax=f"{winter.loc[weak,'max_storage'].max():.3f}", weakAir=f"{winter.loc[weak,'baseline_pulse_air_mean_C'].median():.2f}",
                  otherAir=f"{winter.loc[~weak,'baseline_pulse_air_mean_C'].median():+.2f}", nearN=len(near),
                  weakAmp=f"{winter.loc[weak,'max_amplitude_C'].min():.0f}",
                  nearNe=f"{near.loc['CH_1339','nearest_storage']:.4f}", nearOdell=f"{near.loc['US_EXTRA:Odell_OR','nearest_storage']:.4f}",
                  winterTrials=len(winter_trials), trialMean=f"{winter_trials.achieved.mean():.2f}",
                  trialMedian=f"{winter_trials.achieved.median():.2f}")
    for target in (10,15):
        flags = envelope.pivot(index="lake_id",columns="window",values=f"attains_{target}_025")
        values[f"bracket{target}"] = winter[f"brackets_{target}"].sum()
        values[f"pairs{target}"] = (flags.Onset & flags.Overturn).sum()
    selected = post.pivot(index="lake_id",columns="window",values="qt")
    for tolerance,label in [(.25,"pair"),(.30,"posthoc")]:
        match = (selected[["Overturn","Onset"]]-25).abs().le(tolerance).all(axis=1)
        day = results.query("protocol=='B' and clock=='lag30'").loc[lambda d:d.lake_id.isin(match[match].index)]
        values[label+"N"] = int(match.sum())
        for col,kind in [("qh","Heat"),("avd1_cumulative","Oxy")]:
            v = day.pivot(index="lake_id",columns="window",values=col)
            delta = v.Overturn-v.Onset
            values[label+kind+"P"] = str(exact(delta.to_numpy()))
            values[label+kind+"Mean"] = f"{delta.mean():.2f}"
            values[label+kind+"Med"] = f"{delta.median():.2f}"
            values[label+kind+"Lo"] = f"{delta.quantile(.25):.2f}"
            values[label+kind+"Hi"] = f"{delta.quantile(.75):.2f}"
    lug = selected.loc["CH_1328","August"]
    winter_post = post[post.window.eq("Overturn")]
    values.update(lugStorage=f"{lug:.4f}",lugExcess=f"{lug-25.25:.4f}",minFirst=(winter_post.winter_min_doy==1).sum(),
                  minLast=(winter_post.winter_min_doy==90).sum(),seasonN=post.lake_id.nunique())
    save(envelope, "seasonal_feasibility_summary")


def observation_support(frozen, values):
    nz = pd.read_csv(DATA/"v9_sh_nz_casts_enriched.csv")
    raw = pd.read_csv(ASSETS/"nz_raw/lernzdb_nz_cast_summaries.csv")
    pd.testing.assert_frame_equal(nz[raw.columns], raw.set_index("article_id").loc[nz.article_id].reset_index())
    nla = pd.read_csv(ASSETS/"nla_s2_raw/epa_nla_all4_summary.csv")
    manifest = pd.read_csv(ASSETS/"unseen16_validation/unseen16_manifest.csv")
    manifest = frozen[["lake_id"]].merge(manifest,on="lake_id",validate="one_to_one")
    rows = []
    for lake in manifest.itertuples():
        record = dict(lake_id=lake.lake_id,name=lake.name,basin_zmax_m=lake.zmax_m,
                      field_statistic="median",simulator_statistic="mean")
        if lake.hemisphere=="SH":
            source = nz[nz.lake.eq(lake.name)]
            deep = source[source.is_deep_cast]
            late = deep[deep.month.isin([2,3,4,5])]
            temp = deep[deep.month.isin([12,1,2,3])]
            record.update(source="V9 enriched LERNZdb casts",selection="is_deep_cast",deep_casts=len(deep),
                          do_habitat_months="Feb-May",temperature_months="Dec-Mar",simulator_months="Jan-Apr")
            z, oxygen, habitat, key = "z_max_cast","do_bot","h17_m","article_id"
            optics = source.dropna(subset=["kd_par"])
            kd_column = "kd_par"
            record.update(kd_months="all available",kd_source="V9 cast PAR fits")
        else:
            geo = lake.lake_id.split("_",2)[2]
            source = nla[nla.geo_key.eq(geo)]
            dates = pd.to_datetime(source.date)
            late = temp = source[dates.dt.month.between(6,9)]
            record.update(source="EPA NLA staged visits",geo_key=geo,selection="visits at geo_key",
                          do_habitat_months="Jun-Sep",temperature_months="Jun-Sep",simulator_months="Jun-Sep")
            z, oxygen, habitat, key = "z_prof_max","o_bot","H17","visit_key"
            optics = late.dropna(subset=["kd_secchi"])
            kd_column = "kd_secchi"
            record.update(kd_months="Jun-Sep",kd_source="visit Secchi-derived attenuation")
            record["visit_dates"] = "|".join(late.date)
            record["visit_bottom_DO_mg_L"] = "|".join(late[oxygen].astype(str))
            record["visit_terminal_m"] = "|".join(late[z].astype(str))
        record.update(source_records=len(source),do_habitat_records=len(late),temperature_records=len(temp),
                      kd_n=len(optics),kd_median=optics[kd_column].median())
        np.testing.assert_allclose(record["kd_median"],lake.kd_obs,rtol=1e-10)
        for prefix,frame in [("do_habitat",late),("temperature",temp),("kd",optics)]:
            record[prefix+"_ids"] = "|".join(frame[key].astype(str))
            for stat in ["min","median","max"]:
                record[f"{prefix}_terminal_{stat}_m"] = frame[z].agg(stat)
        for name,frame,var,expected in [("do_bot",late,oxygen,lake.do_bot_obs),("h17",late,habitat,lake.h17_obs),
                ("t_surf",temp,"t_surf",lake.t_surf_obs),("t_bot",temp,"t_bot",lake.t_bot_obs)]:
            record[name+"_n"] = frame[var].count()
            record[name+"_median"] = frame[var].median()
            np.testing.assert_allclose(record[name+"_median"],expected,rtol=1e-10)
        rows.append(record)
    support = pd.DataFrame(rows)
    assert len(support)==len(frozen)
    save(support,"unseen16_obs_support")
    tau = support[support.name.eq("Lake Taupo")].iloc[0]
    rot = read("nz_casts_clean").query("lake=='Lake Rotoiti' and is_deep_cast==True and month in [2,3,4,5]")
    sl = read("nz_lakes_summary_clean").set_index("lake")
    u6 = support[support.lake_id.str.contains(":U06_")].iloc[0]
    zd = pd.to_numeric(pd.Series(u6.visit_terminal_m.split("|")))
    od = pd.to_numeric(pd.Series(u6.visit_bottom_DO_mg_L.split("|")))
    values.update(tauCasts=tau.do_habitat_records,tauTerminal=f"{tau.do_habitat_terminal_median_m:.2f}",
                  tauBasin=f"{tau.basin_zmax_m:.0f}",rotFrozen=f"{support.loc[support.name.eq('Lake Rotoiti'),'do_bot_median'].item():.3f}",
                  rotClean=f"{rot.do_bot.median():.3f}",rotSummary=f"{sl.loc['Lake Rotoiti','do_late']:.3f}",
                  uSixVisits=len(zd),uSixDeep=f"{zd.max():.1f}",uSixShallow=f"{zd.min():.1f}",
                  uSixDeepDO=f"{od[zd.idxmax()]:.1f}",uSixShallowDO=f"{od[zd.idxmin()]:.1f}")


def blind_diagnostic(unseen, arch, root, values):
    frozen = read("gamma_star_unseen16_predictions_frozen")
    # Each dose row carries the same interpolated lake-level root.
    roots = unseen[["lake_id","gamma_star_h17","h17_root_status"]].drop_duplicates()
    assert roots.lake_id.is_unique and roots.gamma_star_h17.gt(0).all() and roots.h17_root_status.eq("bracketed").all()
    save(roots,"gamma_star_unseen16_roots")
    d = frozen.merge(read("gamma_star_unseen16_roots"),on="lake_id",validate="one_to_one")
    cal = read("unseen16_selected_baselines")[["lake_id","ob","fw","h17_error"]]
    d = d.merge(cal.rename(columns={"ob":"sim_bottom_DO_mg_L"}),on="lake_id",validate="one_to_one")
    assert len(d)==len(frozen)==16
    d["region"] = d.hemisphere.map({"SH":"NZ","NH":"US"})
    d["log_residual"] = np.log(d.pred_ols/d.gamma_star_h17)
    sq = d.log_residual**2
    d["squared_error_share"] = sq/sq.sum()
    scores = unseen[["lake_id","gamma","d_h17"]].merge(frozen[["lake_id","pred_ols","pred_depth"]],on="lake_id",validate="many_to_one")
    assert not scores.duplicated(["lake_id","gamma"]).any()
    scores["positive"] = scores.d_h17.gt(0)
    for rule in ["ols","depth"]:
        scores[rule+"_correct"] = scores["pred_"+rule].gt(scores.gamma).eq(scores.positive)
    counts = scores.groupby("lake_id").agg(n_signs=("gamma","size"),ols_correct=("ols_correct","sum"),depth_correct=("depth_correct","sum"))
    assert counts.n_signs.eq(5).all()
    d = d.join(counts,on="lake_id")
    save(d,"gamma_star_unseen16_diagnostic")
    observation_support(frozen,values)
    def log_r2(obs,pred):
        return r2_score(np.log(obs),np.log(pred))
    bias = d.log_residual.mean()
    values.update(logMean=f"{bias:.4f}",logRMSE=f"{np.sqrt(sq.mean()):.4f}",biasShare=f"{100*bias**2/sq.mean():.2f}",
                  demeanR=f"{log_r2(d.gamma_star_h17,d.pred_ols/np.exp(bias)):.3f}",
                  blindR=f"{log_r2(d.gamma_star_h17,d.pred_ols):.3f}",blindRho=f"{d.gamma_star_h17.corr(d.pred_ols,method='spearman'):.3f}",
                  olsSigns=d.ols_correct.sum(),depthSigns=d.depth_correct.sum(),signN=d.n_signs.sum(),blindN=len(d))
    for region,g in d.groupby("region"):
        values[region+"LogR"] = f"{log_r2(g.gamma_star_h17,g.pred_ols):+.3f}"
        values[region+"MAE"] = f"{g.h17_error.abs().mean():.2f}"
    us = d[d.region.eq("US")].set_index(d.loc[d.region.eq("US"),"lake_id"].str.extract(r":(U\d+)_")[0])
    values["topShare"] = f"{100*us.loc[['U08','U06','U07'],'squared_error_share'].sum():.1f}"
    for code in ["U08","U06","U07"]:
        u = us.loc[code]
        for key,col,fmt in [("Pred","pred_ols",".3f"),("Root","gamma_star_h17",".3f"),("Field","do_bot_obs",".2f"),("Sim","sim_bottom_DO_mg_L",".2f")]:
            values[code+key] = format(u[col],fmt)
        values[code+"Share"] = f"{100*u.squared_error_share:.1f}"
    shapes = lakes(True)
    for region,h in [("NZ","SH"),("US","NH")]:
        g = shapes[shapes.hemisphere.eq(h)]
        ratios = g.hl_depth_avg/g.zmax
        np.testing.assert_allclose(ratios,ratios.iloc[0])
        values[region+"Shape"] = f"{ratios.iloc[0]:.2f}"
    grid = read("unseen16_calibration_grid")
    values.update(trainDOMax=f"{arch.do_bot_training_sim.max():.2f}",lowKd=(d.region.eq("NZ") & d.kd_obs.lt(arch.kd0.min())).sum(),
                  windBound=d.fw.eq(grid.fw.max()).sum(),tauHab=f"{d.loc[d.name.eq('Lake Taupo'),'h17_error'].item():+.2f}")
    assert d.loc[d.name.eq("Lake Taupo"),"zmax_m"].item()>arch.zmax.max()
    delta = d.ols_correct-d.depth_correct
    diffs = delta[delta.ne(0)].to_numpy()
    signs = np.asarray(list(itertools.product([-1,1],repeat=len(diffs))))
    values.update(depthWins=(delta<0).sum(),olsWins=(delta>0).sum(),signTies=(delta==0).sum(),
                  signGap=abs(delta.sum()),flipP=f"{np.mean(abs(signs@diffs)>=abs(diffs.sum())):.3f}")
    single = 0
    for dose,g in scores.groupby("gamma"):
        if g.positive.nunique()==1:
            single += 1
            continue
        for rule in ["ols","depth"]:
            values[f"{rule}AUC{int(100*dose)}"] = f"{roc_auc_score(g.positive,g['pred_'+rule]):.3f}"
    values["singleDoses"] = single
    hist = arch.drop_duplicates("lake_id").set_index("lake_id").join(root[.5].rename("new_root")).dropna(subset=["new_root"])
    od = hist.loc["US_EXTRA:Odell_OR"]
    values.update(protocolN=len(hist),protocolR=f"{log_r2(hist.new_root,hist.pred_ols):.3f}",
                  protocolRho=f"{hist.gamma_star_h17.corr(hist.new_root,method='spearman'):.3f}",
                  predNewRho=f"{hist.pred_ols.corr(hist.new_root,method='spearman'):.3f}",
                  oldOdell=f"{od.gamma_star_h17:.4f}",newOdell=f"{od.new_root:.4f}")


def field_values(values):
    ledger = read("nz_release_accessions")
    totals = read("nz_archive_totals").iloc[0]
    summary = read("nz_lakes_summary_clean")
    nine = summary[summary.n_deep.gt(0)].set_index("lake")
    loo = [np.log(s.kd_par).corr(s.do_late) for lake in nine.index for s in [nine.drop(lake)]]
    corr = read("nz_par_correlations").query("assignment!='exclude_ambiguous' and test=='pearson'")
    for outcome,key in [("do_late","DO"),("zth","Thermo"),("anox_pct","Anoxia")]:
        v = corr[corr.outcome.eq(outcome)].r
        values[key+"AssignLo"],values[key+"AssignHi"] = f"{v.min():.3f}",f"{v.max():.3f}"
    values.update(catalogueN=len(ledger),missingNZ=ledger.decision.eq("no_staged_cast_summary").sum(),
                  parsedNZ=ledger.datetime.notna().sum(),qcNZ=ledger.decision.eq("Okaro_depth_QC").sum(),
                  dupNZ=ledger.decision.eq("duplicate_release").sum(),castsNZ=int(totals.casts),assignedNZ=int(totals.assigned),
                  obsNZ=f"{totals.do_obs:,.0f}",obsAssigned=f"{totals.assigned_do:,.0f}",parNZ=int(totals.par_fits),
                  parAssigned=int(totals.assigned_par),parNine=nine.n_kd.sum(),tikiN=nine.loc["Lake Tikitapu","n_casts"],
                  looLo=f"{min(loo):.3f}",looHi=f"{max(loo):.3f}",medianKm=f"{totals.distance_km:.2f}",
                  rotoSites=read("nz_casts_clean").query("lake=='Lake Rotoiti'").site.nunique())
    fe = read("nz_fe_logit_clean").query("analysis=='FE_logit_cluster_hy' and predictor=='z_days_since_winter'")
    for r in fe.itertuples():
        values[r.outcome+"Lo"],values[r.outcome+"Hi"] = f"{r.lo:.2f}",f"{r.hi:.2f}"
    f = fe.iloc[0]
    p = read("nz_fe_logit_clean").query("analysis=='cluster_PAF_percent'").iloc[0]
    biwa = read("biwa_statistics").iloc[0]
    sw = read("sweden_fe").query("feature=='jja_silent_anom_p5'").iloc[0]
    values.update(feN=int(f.n),feLakes=int(f.lakes),feClusters=int(f.clusters),pafN=int(p.n),pafLakes=int(p.lakes),
                  pafClusters=int(p.clusters),biwaN=int(biwa.n),biwaYears=int(biwa.years),biwaTotal=len(read("biwa_audit_clean")),
                  swObs=f"{sw.n_obs:,}",swLakes=sw.n_lakes,swCV=read("sweden_cv_clean").n.iloc[0])
    nla = read("nla_ols_clean").set_index("target")
    for target,label in [("z_th","Th"),("o_bot","DO"),("bottom_anoxia","Anox")]:
        r = nla.loc[target].iloc[0]
        values["nla"+label+"N"],values["nla"+label+"Lakes"] = int(r.n),int(r.lakes)
    l1 = read("l1_strata").query("feature=='water_hw_surf'")
    for r in l1.itertuples():
        k = r.outcome.split("_")[1]
        values[k+"Profiles"],values[k+"Strata"],values[k+"Lakes"] = f"{r.n_profiles:,}",r.n_strata,r.n_lakes
    fused = read("s2_optics").query("kd_min==0.85 and model=='Fused'").iloc[0]
    values.update(fp=int(fused.fp),neg=int(fused.tn+fused.fp),predPos=int(fused.tp+fused.fp),
                  fpr=f"{100*fused.fpr:.1f}",fdr=f"{100*(1-fused.ppv):.1f}")
    cohort = pd.read_csv(DATA/"v10_frozen_722_lake_manifest.csv")
    algal = cohort.optical_2d_class.eq("Algal_Eutrophic_Dark")
    mixed = cohort.optical_2d_class.eq("Moderate_Mixed") & cohort.opt_log_rr.ge(cohort.opt_log_rr.median())
    assert (algal | mixed).equals(cohort.is_preoutcome_tp_target)
    values.update(targetAlgal=algal.sum(),targetMixed=mixed.sum(),targetN=(algal|mixed).sum())
    southern = cohort.loc[cohort.lat.lt(-60),"lat"]
    assert southern.abs().round(2).nunique()==1
    values.update(southN=len(southern),southLat=f"{abs(southern.mean()):.2f}")
    holdout = lakes(True)
    names = holdout.loc[holdout.hemisphere.eq("SH"),"name"].str.removeprefix("Lake ")
    values["nzOverlap"] = names.isin(cohort.name).sum()
    for pathway,g in read("cmip6").groupby("ssp"):
        g = g.sort_values("year_mid")
        end = g.iloc[-1]
        for scenario,col in [("Partial","60"),("Full","52_m")]:
            values[pathway+scenario+"Percent"] = f"{100*(1-end['avd_'+col]/end.avd_u_m):.1f}"
            contrast = g["c17_"+col]-g.c17_reference
            first = np.flatnonzero(contrast.ge(0))
            if len(first):
                i = first[0]
                year = np.interp(0,contrast.iloc[i-1:i+1],g.year_mid.iloc[i-1:i+1])
                values[pathway+scenario+"Delay"] = f"{year-g.year_mid.iloc[0]:.1f}"
            else:
                values[pathway+scenario+"End"] = int(end.year_mid)



FREEZE_SHA256 = "ce54b9c7152438cc59f35e47c3c94afca87cdf2d23ad4fdb8f573d8ff4f43b90"


def verify_bundle(values, seasonal):
    """Check the final submission copies and replay the archived reductions in memory."""
    from collections import Counter
    from unittest.mock import patch
    import re
    import v11_run_seasonal_diode as runner

    nrows = {}
    def check_table(frame, name):
        # CSV parsing can widen integer dtypes on Windows. Every value must be identical.
        pd.testing.assert_frame_equal(frame, read(name), check_dtype=False, check_exact=True)
        nrows[name] = len(frame)
    with patch.object(runner,"save",check_table):
        runner.summarize(seasonal)

    notes = [f"Round-trip replay matched every value in {nrows['seasonal_summary']:,} seasonal summary rows and {nrows['seasonal_paired_sensitivity']:,} paired sensitivity rows. No PDE integration was needed. The blind prediction SHA-256 is {FREEZE_SHA256}."]
    assert {p.name for p in ROOT.glob("*.pdf")} == {"Manuscript_EN.pdf","Manuscript_ZH.pdf"}
    assert (ROOT/"legacy_archive/Manuscript_ZH_MainText.pdf").is_file()
    for i in range(1,6):
        for ext in ("pdf","png"):
            assert (ROOT/f"figures/fig{i}_v11.{ext}").stat().st_size > 0
    macro_counts, citation_keys = [], []
    for lang in ("EN","ZH"):
        base = ROOT/"tex"/f"Manuscript_{lang}"
        source = base.with_suffix(".tex").read_text(encoding="utf8")
        counts = Counter(re.findall(r"\\V\{(\w+)\}",source))
        assert set(counts)<=values.keys()
        macro_counts.append(counts)
        aux = base.with_suffix(".aux").read_text(encoding="utf8")
        cited = {k for group in re.findall(r"\\citation\{([^}]+)\}",aux) for k in group.split(",")}
        assert cited == set(re.findall(r"\\bibcite\{([^}]+)\}",aux))
        citation_keys.append(cited)
        log = base.with_suffix(".log").read_text(errors="replace")
        blg = base.with_suffix(".blg").read_text(errors="replace")
        assert "v11_values.tex" in log and not re.search(r"undefined (citations|references)|(?:Citation|Reference) .* undefined|^!|Overfull \\[hv]box|Missing character|LaTeX Error",log,re.I|re.M)
        assert not re.search(r"Warning--|^I couldn't|\b[1-9]\d* error messages?\)",blg,re.M|re.I)
        pages = int(re.search(r"Output written on .*?\((\d+) pages?",log).group(1))
        pdf = base.with_suffix(".pdf").read_bytes()
        inputs = [base.with_suffix(".tex"),ROOT/"tex/v11_values.tex",ROOT/"tex/references.bib",
                  *[ROOT/f"figures/fig{i}_v11.pdf" for i in range(1,6)]]
        assert base.with_suffix(".pdf").stat().st_mtime >= max(p.stat().st_mtime for p in inputs)
        assert (ROOT/f"Manuscript_{lang}.pdf").read_bytes() == pdf
        qa = [ROOT/f".v11_work/final_{lang}-{i}.png" for i in range(1,pages+1)]
        assert all(p.is_file() and p.stat().st_mtime >= base.with_suffix(".pdf").stat().st_mtime for p in qa)
        notes.append(f"{lang} has {pages} pages. The root and compiled copies are byte-identical (SHA-256 {hashlib.sha256(pdf).hexdigest()}). Final LaTeX and BibTeX checks passed. Page PNGs are in .v11_work/.")
    assert macro_counts[0]==macro_counts[1] and citation_keys[0]==citation_keys[1]
    notes.append(f"Both sources have the same {sum(macro_counts[0].values())} shared numeric macro uses and resolve the same {len(citation_keys[0])} cited keys. All five figures have PDF and PNG outputs. The legacy Chinese main-text PDF is in legacy_archive/.")
    return notes




def run(verify=False, write_summary=True):
    assert hashlib.sha256((DATA/"v11_gamma_star_unseen16_predictions_frozen.csv").read_bytes()).hexdigest() == FREEZE_SHA256
    D=read("pde_22lakes_seasonal_diode")
    post=D.query("protocol=='B' and clock=='post'")
    wide=post.pivot(index="lake_id",columns="window",values="matched_025")
    ids=wide.index[wide.all(axis=1)]
    values={"matchAll":str(len(ids))}
    seasonal_feasibility(D, post, values)
    field_values(values)
    for window,g in post.groupby("window"):
        values[window+"Dose"]=f"{g.qt.mean():.2f}"
        values[window+"Med"]=f"{g.qt.median():.2f}"
        values[window+"N"]=str(g.matched_025.sum())
    tests=read("seasonal_paired_sensitivity")
    assert "outside_pair_tolerance" in set(tests.excluded)
    for excl,key in [("all","Full"),("CH_1339","NoNe"),("both_swiss","NoBoth")]:
        r=tests.query("protocol=='A' and clock=='summer' and metric=='qh' and first=='Overturn' and second=='Onset' and excluded==@excl").iloc[0]
        values["delta"+key]=f"{r['mean']:.2f}"
        values["p"+key]=f"{r.p_exact:.3g}"
    rows=[]
    for proto,group in [("A",D[D.protocol=="A"]),("B",D[(D.protocol=="B") & D.lake_id.isin(ids)])]:
        for window in ["Overturn","Onset","August"]:
            g=group[group.window==window].set_index("clock")
            row=[f"{g.loc[clock,'qh'].mean():.2f}" for clock in ["lag7","lag30","lag90","summer"]]
            av=[f"{g.loc[clock,'avd1_cumulative'].mean():.1f}" for clock in ["lag7","lag30","lag90","summer"]]
            rows.append((proto,window,len(g.loc["summer"]),*row,*av))
    table=pd.DataFrame(rows,columns=["protocol","window","n","q7","q30","q90","qSummer","avd7","avd30","avd90","avdSummer"])
    for row in table.itertuples(index=False):
        for col,value in zip(table.columns,row):
            values[row.protocol+row.window+col]=str(value)
    for proto,excl in [("A","all"),("B","outside_pair_tolerance")]:
        for t,metric in [("Heat","qh"),("Oxy","avd1_cumulative")]:
            for s,clock in [("Seven","lag7"),("Thirty","lag30"),("Ninety","lag90"),("Summer","summer")]:
                group=tests.query("protocol==@proto and metric==@metric and clock==@clock and excluded==@excl and first=='Overturn' and second=='Onset'")
                r=group.iloc[0]
                values[proto+t+s+"P"] = (f"{r.p_exact:.3f}" if proto=="A" and t=="Oxy" else str(r.p_exact))
                values[proto+t+s+"Sig"] = f"{r.p_exact*1e7:.4f}"
                values[proto+t+s+"Nonzero"] = int(r.n_nonzero)
                values[proto+t+s+"Positive"] = int(r.n_positive)
                values[proto+t+s+"Mean"] = f"{r['mean']:.2f}"
                values[proto+t+s+"N"]=str(int(r.n))
    unseen=read("gamma_star_unseen16_blind")
    metrics=read("gamma_star_unseen16_metrics")
    train=read("gamma_star_22lakes_multidose")
    arch=read("gamma_star_training_lolo")
    root=train.drop_duplicates(["lake_id","kd_fraction"]).pivot(index="lake_id",columns="kd_fraction",values="gamma_star_h17")
    archived=pd.read_csv(DATA/"v10_pde_22lakes_gamma_star_law.csv").set_index("lake_id")
    eq=read("gamma_star_equation").iloc[0]
    cal=read("unseen16_calibration_grid").sort_values("loss").drop_duplicates("lake_id")
    cal=cal.merge(unseen.drop_duplicates("lake_id")[["lake_id","hemisphere","t_surf_obs","t_bot_obs","do_bot_obs","h17_obs"]])
    for k,observed in [("ts","t_surf_obs"),("tb","t_bot_obs"),("ob","do_bot_obs"),("h17","h17_obs")]:
        cal[k+"_error"]=cal[k]-cal[observed]
    save(cal,"unseen16_selected_baselines")
    blind_diagnostic(unseen, arch, root, values)
    avg = D.query("protocol=='B' and clock=='lag30'").loc[lambda d:d.lake_id.isin(ids)].groupby("window").qh.mean()
    values["tripleHeat"] = f"{avg.Overturn-avg.Onset:.2f}"
    macros=[r"\newcommand{\V}[1]{\csname StudyBase#1\endcsname}"]
    for k,v in values.items(): macros.append(r"\expandafter\def\csname StudyBase"+k+r"\endcsname{"+str(v)+"}")
    macro_file = ROOT/"tex/v11_values.tex"
    content = "\n".join(macros)+"\n"
    if macro_file.parent.is_dir():
        if not macro_file.exists() or macro_file.read_text(encoding="utf8") != content:
            macro_file.write_text(content, encoding="utf8")
    if not write_summary:
        return values
    field=read("nz_archive_totals").iloc[0]
    def fmt(df): return df.to_markdown(index=False,floatfmt=".5g")
    calib=cal.groupby("hemisphere")[[k+"_error" for k in ["ts","tb","ob","h17"]]].agg(lambda s:s.abs().mean()).reset_index()
    omitted=post[~post.matched_025][["name","window","amplitude","qt"]]
    t=read("sweden_cv_clean")
    cv=t.query("endpoint=='lost_cold' and model=='depth_TP_TOC' and scheme=='stratified'")
    sensitivity=tests.query("protocol=='A' and first=='Overturn' and second=='Onset' and metric=='qh' and clock=='summer' and excluded in ['all','CH_1339','CH_1328','both_swiss']")
    strict=tests.query("protocol=='B' and excluded=='outside_pair_tolerance' and first=='Overturn' and second=='Onset' and metric in ['qh','avd1_cumulative'] and clock in ['lag7','lag30','lag90','summer']")[["clock","metric","n","mean","median","q25","q75","p_exact"]]
    text=["# V11 execution summary",
          "At 30 days the winter-minus-onset deep-heat difference averaged +8.02 MJ m⁻² across eight dose-matched lakes (exact P=0.0078125). Their cumulative anoxia contrast had P=0.625. The 16-lake blind equation ranked simulated roots (ρ=0.662) but had log-R²=−0.805. It classified 67/80 signs correctly, versus 63 for the constant and 72 for depth alone. Two conflicting New Zealand cast locations remain unassigned.",
          "## Seasonal pulse experiment",
          "Each A pulse supplied 56 °C d. Each B pulse targeted 25.0 MJ m⁻² of retained water-column heat, averaged from pulse end through four days later. All 22 lake-specific 14-day windows were disjoint. Neuchâtel used DOY 38–51 and 74–87 (density minimum 44). Lugano South used 21–34 and 57–70 (minimum 27). Nine winter minima occurred on day 1 and three on day 90, the two search boundaries. A density minimum need not indicate full overturn.",
          fmt(post.groupby("window").agg(n=("qt","size"),mean_MJ=("qt","mean"),median_MJ=("qt","median"),q25=("qt",lambda s:s.quantile(.25)),q75=("qt",lambda s:s.quantile(.75)),matched=("matched_025","sum")).reset_index()),
          f"Matched tolerance was ±0.25 MJ m⁻². {len(ids)} lakes met the tolerance in all three windows. Figure 1 and the B rows below use these same lakes. Q is mean deep heat anomaly (MJ m⁻²) on each lag day. AVD is accumulated % hypolimnetic volume × days from the next day through that lag. Summer is June–September including days preceding August pulses.",
          fmt(table),"Direct B overturn-minus-onset tests on lakes matched in those two windows",fmt(strict),
          "A summer deep-heat sensitivity to the Swiss lakes",fmt(sensitivity[["excluded","n","mean","median","q25","q75","p_exact"]]),
          "The per-lake trial ledger records the bounded amplitudes. These protocol B cases missed tolerance",fmt(omitted),
          "## Optical elasticity",
          f"Historical OLS log threshold = {eq.intercept:.7f} + {eq.do_bot:.7f} DO − {abs(eq.ln_zmax):.7f} ln(depth) − {abs(eq.ln_kd):.7f} ln(Kd). LOLO log-R² {eq.lolo_log_r2:.7f}. Historical Odell root {archived.loc['US_EXTRA:Odell_OR','gamma_star_h17']:.7f}. LOLO sign accuracy {((arch.margin_ols>0)==arch.positive_h17).sum()}/154. Margin AUC {roc_auc_score(arch.positive_h17,arch.margin_ols):.6f}, ratio AUC {roc_auc_score(arch.positive_h17,arch.ratio_ols):.6f}.",
          "Training re-runs used staged NASA forcing and 96 midpoint cells. Missing roots have explicit statuses. Root stability across optical doses is distinct from agreement with the historical threshold used to train OLS.",
          fmt(root.describe().T.rename_axis("Kd_fraction").reset_index()),fmt(root.corr(method="spearman").rename_axis("Kd_fraction").reset_index()),
          f"Historical versus new +50% roots on {root[.5].count()} common lakes: Spearman {root[.5].corr(archived.gamma_star_h17,method='spearman'):.5f}. New +50% Odell root {root.loc['US_EXTRA:Odell_OR',.5]:.6f}.",
          "Frozen field predictions preceded all perturbations. New Zealand used PAR Kd and US lakes used Secchi-derived Kd. Counterfactual responses were simulated. The 16 held-out lakes contributed 80 pairs and 48 contested pairs. A positive sign requires ΔH17 > 0. Ties at γ = predicted threshold predict non-expansion. Both AUC scores include γ=0.",
          fmt(metrics.iloc[:,:10]),"Differences in OLS performance relative to the two nulls",fmt(metrics[metrics.law=="ols"][["subset"]+[c for c in metrics if "_gain_" in c]]),
          "Baseline calibration mean absolute errors (temperature °C, oxygen mg/L, habitat m)",fmt(calib),
          "Frozen field-prediction CSV SHA-256: "+hashlib.sha256((DATA/"v11_gamma_star_unseen16_predictions_frozen.csv").read_bytes()).hexdigest(),
          "## Field audit",
          f"New Zealand: {field.casts:.0f} distinct profiles, {field.do_obs:,.0f} oxygen observations and {field.par_fits:.0f} PAR fits. The lake-specific analysis covers {field.assigned:.0f} assigned casts, {field.assigned_do:,.0f} oxygen measurements and {field.assigned_par:.0f} fits. Two profiles have conflicting source titles and workbook locations. Two original Okaro pressure records failed depth QC before deduplication. The accession list accounts for {values['catalogueN']} catalogue IDs, including {values['missingNZ']} with no staged cast summary; the duplicate ledger details the ten paired accessions; the sensitivity CSV covers all four possible assignments. The separation between median Rotoiti and Rotoma coordinates is {field.distance_km:.4f} km.",
          fmt(read("nz_par_correlations").query("assignment=='exclude_ambiguous'")),fmt(read("nz_fe_logit_clean")),
          "Across eight finite lakes, median attenuation is 95.95661% before and after clipping, raw range 81.87095–103.40453%, clipped range 81.87095–100%.",
          fmt(read("nla_hurdle_clean")), "Thermocline OLS used 847 visits (666 lakes) and all other fitted outcomes used 910 (708 lakes). L1 used 6,112–7,782 profiles across 201, 221 and 303 lake-month strata (98, 110 and 153 lakes).",
          fmt(read("biwa_statistics")), "KU1 casts ended at 72–75 m. Mean native observations were taken at depths ≥max(65 m, terminal depth−10 m). V8 used the deepest 5 m on an interpolated 0.5 m grid and included a second station. Mashu contributed 77 JJA days in 347.",
          fmt(read("us_kills_date_bootstrap")),fmt(read("sweden_fe").query("feature in ['jja_silent_anom_p5','mjja_silent_anom_p5']")[["feature","beta","p","n_obs","n_lakes"]]),
          fmt(t.query("seed in [-1,42]")[["endpoint","seed","model","events","auc"]]),
          f"Across 100 paired splits, median TP+TOC increment {cv.gain_vs_depth.median():+.6f}, 2.5–97.5 percentiles [{cv.gain_vs_depth.quantile(.025):+.6f}, {cv.gain_vs_depth.quantile(.975):+.6f}].",
          fmt(read("s2_optics").query("kd_min==.85")), "The 722-lake map uses factorial c17_0. Projections use each SSP’s unmanaged 2025 midpoint. The 60% and 100% curves prescribe management efficacy. Fixed optics and the 681 North American/European lakes limit geographic inference.",
          "## Reproduction and verification",
          f"Simstrat release asset v3.05; startup banner 3.04 + AED2. SHA-256 {hashlib.sha256(EXE.read_bytes()).hexdigest()}. Ten years of daily forcing per run, 2014 spin-up. New Zealand files lack RH; daily minimum air temperature approximates dew point. Baseline geometry and oxygen demand are uncertain, particularly in the eight New Zealand lakes.",
          "For the V11.1 pass run v11_clean_field_archives.py, v11_report.py and plot_v11_fig1.R through plot_v11_fig5.R in order. Compile English with pdfLaTeX and Chinese with XeLaTeX, using BibTeX followed by two more engine passes for each edition."]
    text[2:2] = ["## V11.1 Round-3 Rapid-Fix Verification",
        f"Fixed forcing gave {values['AHeatThirtyPositive']}/{values['seasonN']} positive heat contrasts at each common lag. At day 30 the means were +{values['AHeatThirtyMean']} MJ m⁻² under fixed forcing, +{values['pairHeatMean']} in the {values['pairN']} primary matched pairs and +{values['tripleHeat']} in the {len(ids)} three-window lakes. The post hoc tolerance admitted {values['posthocN']} pairs (heat P={values['posthocHeatP']}, oxygen P={values['posthocOxyP']}).",
        f"The three largest US residuals account for {values['topShare']}% of squared log error. Lake-level sign-flip P={values['flipP']}. The observational manifest reproduces attenuation and all four frozen field targets for each of 16 basins. The roots ledger extracts the repeated bracketed roots from the archived five-dose table.",
        f"The NZ release ledger covers {len(read('nz_release_accessions'))} IDs. NZ fixed-effects sensitivity uses {values['feClusters']} lake–hydroyears. NLA endpoint intervals cluster visits by lake. The management rule reproduces {values['targetAlgal']} algal-dark and {values['targetMixed']} moderate-mixed targets. See both manuscripts for source and exposure definitions."]
    events = pd.read_csv(DATA/"v7_hygienic_5state_fishkills.csv").query("category=='HYGIENIC_NATURAL' and 7<=month<=9")
    states = {"IA_DNR":"Iowa","DE_DNREC":"Delaware","GA_DNR":"Georgia","MN_DNR":"Minnesota","WI_DNR":"Wisconsin"}
    counts = events.archive.value_counts()
    assert set(counts.index)==set(states)
    source_counts = ", ".join(f"{name} {counts[key]}" for key,name in states.items())
    text.insert(6,f"Source reconciliation. The {len(events)} July–September natural events come from {source_counts}. The staged ledger identifies Delaware and Georgia where the requested bibliography named Kansas and Missouri. Tye et al. cover Minnesota and Wisconsin. The public identifier for the staged Biwa workbook and the upstream disposition of 20 catalogue-only NZ releases remain unresolved.")
    text.insert(7,f"Within training lakes, historical roots versus new roots gave Spearman ρ={values['protocolRho']}. Historical LOLO predictions versus new roots gave ρ={values['predNewRho']} and log-R²={values['protocolR']}.")
    new=sorted([*DATA.glob("v11_*.csv"),*ROOT.glob("scripts/*v11*.py"),*ROOT.glob("scripts/*v11*.R"),
          *[ROOT/f"figures/fig{i}_v11.{ext}" for i in range(1,6) for ext in ("pdf","png")],
          *([macro_file] if macro_file.exists() else []),ROOT/"V11_Execution_Summary.md"])
    text+=["## File inventory","New permanent files\n\n"+"\n".join("- "+str(p.relative_to(ROOT)).replace(chr(92),"/") for p in new),
           "Updated files include both manuscript TeX sources, both manuscript PDFs in tex/ and at the project root, their TeX/BibTeX build products and logs, tex/references.bib and the synchronized shared values."]
    if verify:
        text[3:3] = verify_bundle(values,D)
    (ROOT/"V11_Execution_Summary.md").write_text("\n\n".join(text)+"\n",encoding="utf-8")
if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-bundle",action="store_true",help="Check rebuilt root PDFs, seasonal replay and QA renders.")
    run(parser.parse_args().verify_bundle)


