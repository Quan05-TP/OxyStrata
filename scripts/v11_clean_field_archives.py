"""Reconstruct field analyses offline from archived measurements and visit identifiers."""
import itertools,json
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, LeaveOneGroupOut, cross_val_predict
from v11_simstrat import ASSETS,DATA,save

DEPTH={"Taupo":60,"Rotoiti":50,"Tarawera":50,"Rotoma":50,"Okataina":45,"Okareka":24,
       "Rotokakahi":22,"Tikitapu":20,"Okaro":12}
DEPTH={"Lake "+k:v for k,v in DEPTH.items()}
def nz_lakes(c):
    rows=[]
    for lake,all_casts in c.groupby("lake"):
        g=all_casts[all_casts.z_max_cast>=DEPTH.get(lake,np.inf)]
        win=g[g.month.isin([6,7,8])]; summer=g[g.month.isin([12,1,2,3])]
        late=g[g.month.isin([2,3,4,5])].dropna(subset=["do_bot"])
        ds=summer.t_surf.median()-win.t_surf.median()
        db=summer.t_bot.median()-win.t_bot.median()
        attenuation=100*(1-db/ds) if ds>2 else np.nan
        rows.append(dict(lake=lake,lat=all_casts.lat.median(),lon=all_casts.lon.median(),
            n_casts=len(all_casts),n_do_obs=all_casts.n_do_obs.sum(),n_kd=all_casts.kd_par.count(),
            kd_par=all_casts.kd_par.median(),n_deep=len(g),n_late=len(late),
            zth=summer.z_thermo.median(),do_late=late.do_bot.median(),anox_pct=100*(late.do_bot<1).mean(),
            surface_change=ds,bottom_change=db,attenuation_raw=attenuation,attenuation_clipped=np.clip(attenuation,0,100)))
    return pd.DataFrame(rows)
def correlations(lk,assignment):
    g=lk[lk.lake.isin(DEPTH)]
    out=[]
    for key in ["do_late","zth","anox_pct"]:
        x,y=np.log(g.kd_par),g[key]
        assert len(g)==9 and y.notna().all()
        for label,fn in [("pearson",stats.pearsonr),("spearman",stats.spearmanr)]:
            r,p=fn(x,y); out.append(dict(assignment=assignment,outcome=key,test=label,n=len(g),r=r,p=p))
    return out
def new_zealand():
    raw=pd.read_csv(ASSETS/"nz_raw/lernzdb_nz_cast_summaries.csv").set_index("article_id")
    enriched=pd.read_csv(DATA/"v9_sh_nz_casts_enriched.csv").set_index("article_id")
    pd.testing.assert_frame_equal(raw.loc[enriched.index],enriched[raw.columns])
    enriched=raw.loc[enriched.index].join(enriched.drop(columns=raw.columns),validate="one_to_one")
    # Two previously rejected releases were absent from the enriched analysis archive.
    assert set(raw.index)-set(enriched.index)=={16486380,16486425}
    pf=pd.read_csv(ASSETS/"nz_raw/lernzdb_nz_profiles_1m.csv")
    metadata=pd.DataFrame([json.loads(p.read_text()) for p in (ASSETS/"nz_raw/dup_meta").glob("*.json")]).set_index("article_id")
    paired=[(16499178,16499301),(16499184,16499307),(16499187,16499343),(16458828,16458831),(16458972,16458981)]
    ledger=[]
    for first,second in paired:
        fields=["z_bin","temp","do_mgL","do_sat","par","chl","bmtran"]
        a,b=[pf[pf.article_id==i].sort_values("z_bin")[fields] for i in (first,second)]
        pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True), check_exact=True)
        ambiguous=raw.loc[first,"lake"]!=raw.loc[second,"lake"]
        for i in [first,second]:
            ledger.append(dict(article_id=i,pair=first,release_title=metadata.loc[i,"title"],doi=metadata.loc[i,"doi"],
                    file_id=metadata.loc[i,"file_id"],recorded_lake=raw.loc[i,"lake"],retained_profile=i==first,
                    owner="unresolved" if ambiguous else raw.loc[i,"lake"]))
    save(pd.DataFrame(ledger),"nz_duplicate_release_audit")
    c=enriched.drop(index=[b for a,b in paired]).copy()
    c["source_lake"]=c.lake
    c["ownership"]="assigned"
    for col in ["in_table3","is_deep_cast","is_strat_deep"]:
        c[col]=c[col].astype("boolean")
    for a,b in paired[-2:]:
        c.loc[a,"ownership"]="unresolved"
        # Remove suspect site metadata and lake-specific derived covariates.
        c.loc[a,["lake","lat","lon","site","elev_m","zmax_lake","site_zmax","in_table3","is_deep_cast","is_strat_deep"]]=np.nan
    save(c.reset_index(),"nz_casts_clean")
    accessions=raw[["doi","lernz_link","lake","datetime"]].copy()
    accessions["canonical_id"]=accessions.index
    accessions["decision"]="assigned"
    for a,b in paired:
        accessions.loc[b,"canonical_id"]=a
        accessions.loc[b,"decision"]="duplicate_release"
    accessions.loc[[a for a,b in paired[-2:]],"decision"]="retained_unassigned"
    accessions.loc[[16486380,16486425],"decision"]="Okaro_depth_QC"
    catalogue = pd.read_json(ASSETS / "nz_raw/lernzdb_catalog.json").set_index("article_id", verify_integrity=True)
    assert raw.index.is_unique and raw.index.isin(catalogue.index).all()
    pd.testing.assert_series_equal(catalogue.loc[raw.index,"doi"], raw.doi)
    accessions = catalogue[["doi","title","file_id"]].join(accessions.drop(columns="doi"), validate="one_to_one")
    absent = accessions.decision.isna()
    accessions.loc[absent,"decision"] = "no_staged_cast_summary"
    accessions.loc[absent,"upstream_disposition"] = "unknown"
    accessions["canonical_id"] = accessions.canonical_id.astype("Int64")
    save(accessions.reset_index(),"nz_release_accessions")
    good=c[c.ownership=="assigned"].copy()
    lk=nz_lakes(good)
    save(lk,"nz_lakes_summary_clean")
    cor=correlations(lk,"exclude_ambiguous")
    for x,y in itertools.product(paired[-2],paired[-1]):
        alt=pd.concat([good,enriched.loc[[x,y]]])
        cor.extend(correlations(nz_lakes(alt),str(x)+"_"+str(y)))
    save(pd.DataFrame(cor),"nz_par_correlations")
    dd=good[good.z_max_cast>=good.lake.map(DEPTH)]
    prof=pf[pf.article_id.isin(dd.index)&pf.lake.isin(["Lake Rotoiti","Lake Rotoma"])&pf.month.isin([2,3,4,5,6,7,8])].copy()
    prof["season"]=np.where(prof.month.isin([6,7,8]),"Winter","Late summer")
    profiles=prof.groupby(["lake","season","z_bin"]).agg(n=("article_id","size"),do_med=("do_mgL","median"),
              do_q25=("do_mgL",lambda s:s.quantile(.25)),do_q75=("do_mgL",lambda s:s.quantile(.75)),temp_med=("temp","median")).reset_index()
    save(profiles[profiles.n>=2],"nz_profiles_clean")
    d=dd.dropna(subset=["t_surf","do_bot","t2m_anom_7d","winter_JJA_T"]).copy()
    anomaly=d.t_surf-d.groupby(["lake","month"]).t_surf.transform("mean")
    d["water_hw"]=(anomaly>anomaly.quantile(.9)).astype(int)
    result=[]
    for threshold,outcome in [(1,"anoxic"),(3,"hypoxic")]:
        d[outcome]=(d.do_bot<threshold).astype(int)
        ev=d.groupby("lake")[outcome].nunique()
        sub=d[d.lake.isin(ev[ev==2].index)].copy()
        for k in ["days_since_winter","t2m_anom_7d"]:
            sub["z_"+k]=(sub[k]-sub[k].mean())/sub[k].std()
        terms=["z_days_since_winter","z_t2m_anom_7d","water_hw"]
        model = smf.logit(outcome+" ~ "+" + ".join(terms)+" + C(lake)",sub)
        clusters = sub.groupby(["lake","hydro_yr"]).ngroup()
        for analysis,fit in [("FE_logit",model.fit(disp=False)),
                ("FE_logit_cluster_hy",model.fit(disp=False,cov_type="cluster",cov_kwds={"groups":clusters}))]:
            for k in terms:
                lo,hi=np.exp(fit.conf_int().loc[k])
                result.append(dict(analysis=analysis,outcome=outcome,predictor=k,n=len(sub),lakes=sub.lake.nunique(),
                    clusters=clusters.nunique(),estimate=np.exp(fit.params[k]),lo=lo,hi=hi,p=fit.pvalues[k]))
        strat=d[d.month.isin([11,12,1,2,3,4,5])].copy()
        for k in ["water_hw","hw5_7d"]:
            strat["unexposed"]=(strat[k]==0).astype(int)
            strat["unexposed_ev"]=strat.unexposed*strat[outcome]
            group=strat.groupby(["lake","hydro_yr"]).agg(n=(k,"size"),ev=(outcome,"sum"),n0=("unexposed","sum"),ev0=("unexposed_ev","sum")).to_numpy()
            def paf(v):
                n,ev,n0,ev0=v.T
                return 100*(1-(ev0/n0)/(ev/n))
            idx=np.random.default_rng(42).integers(0,len(group),(2000,len(group)))
            lo,hi=np.nanquantile(paf(group[idx].sum(axis=1)),[.025,.975])
            result.append(dict(analysis="cluster_PAF_percent",outcome=outcome,predictor=k,n=len(strat),
                    lakes=strat.lake.nunique(),clusters=len(group),estimate=paf(group.sum(axis=0)),lo=lo,hi=hi))
    save(pd.DataFrame(result),"nz_fe_logit_clean")

def biwa():
    raw=pd.read_excel(ASSETS/"biwa_raw/LakeBiwa_CTD.xlsx",sheet_name="KU1_CTD")
    ref=pd.read_csv(DATA/"v10_biwa_ku1_clean.csv").set_index("date")
    rows=[]
    for date,g in raw.dropna(subset=["Depth_m","Water_temperature_C","DO_mg_L"]).groupby("Date"):
        z=g.Depth_m
        if len(g)<10 or z.max()<60: continue
        top=g[z<=3]; bottom=g[z>=max(65,z.max()-10)]
        if top.empty or bottom.empty: continue
        date=pd.Timestamp(date); key=date.strftime("%Y-%m-%d")
        rows.append(dict(date=key,year=date.year,month=date.month,zmax=z.max(),bottom_min=max(65,z.max()-10),
            n_bottom=len(bottom),tb=bottom.Water_temperature_C.mean(),ob=bottom.DO_mg_L.mean(),ts=top.Water_temperature_C.mean(),
            jfm=ref.loc[key,"jfm_t"]))
    d=pd.DataFrame(rows)
    assert len(d)==105 and not d.duplicated(["ts","tb"]).any()
    np.testing.assert_allclose(d.ob,ref.loc[d.date,"do_bot"])
    d["tsa"]=d.ts-d.groupby("month").ts.transform("mean")
    st=d[d.month.between(5,11)].copy()
    for k in ["jfm","tsa"]: st["z"+k]=(st[k]-st[k].mean())/st[k].std()
    m=smf.ols("tb~C(month)+zjfm+ztsa",st).fit(cov_type="cluster",cov_kwds={"groups":st.year},use_t=True)
    within=1-m.ssr/smf.ols("tb~C(month)",st).fit().ssr
    a=d[d.month.between(7,11)].groupby("year").agg(n=("ob","size"),jfm=("jfm","first"),ob=("ob","min"),ts=("ts","mean")).query("n>=2")
    rho=stats.spearmanr(a.jfm,a.ob).statistic
    x=stats.rankdata(a.jfm); y=stats.rankdata(a.ob)
    x-=x.mean();y-=y.mean()
    refdist=np.asarray(list(itertools.permutations(y)))@x
    p=(abs(refdist)>=abs(x@y)-1e-12).mean()
    save(d,"biwa_audit_clean")
    save(pd.DataFrame([dict(n=len(st),years=st.year.nunique(),predictor=k,beta=m.params[k],se=m.bse[k],p=m.pvalues[k],
           r2=m.rsquared,r2_within=within,n_annual=len(a),annual_spearman=rho,p_exact=p) for k in ["zjfm","ztsa"]]),"biwa_statistics")
    save(a.reset_index(),"biwa_annual")
def nla():
    raw=pd.read_csv(ASSETS/"nla_s2_raw/epa_nla_all4_summary.csv")
    raw=raw[raw.z_prof_max.ge(8)].dropna(subset=["chla_ugl","color_pt","H17"]).copy()
    raw["doy"]=pd.to_datetime(raw.date).dt.dayofyear
    raw=raw[raw.doy.between(152,273)].copy()
    dk=raw[raw.kd_secchi.ge(.85)].copy()
    ratio=dk.color_pt.clip(1,500)/dk.chla_ugl.clip(.2,500)
    dk["dark_group"]=np.select([ratio<=ratio.quantile(.35),ratio>=ratio.quantile(.65)],["Algal-Dark","Humic-Dark"],default="Mixed-Dark")
    archived=pd.read_csv(DATA/"r_fig4_nla_dark_lakes.csv").set_index("visit_key").sort_index()
    pd.testing.assert_series_equal(dk.set_index("visit_key").dark_group.sort_index(),archived.dark_group)
    dk=dk[dk.dark_group.isin(["Humic-Dark","Algal-Dark"])]
    ng=dk.groupby("geo_key").dark_group.nunique()
    assert (ng>1).sum()==6
    keep=dk[dk.geo_key.isin(ng[ng==1].index)]
    rr=[]
    for k,g in keep.groupby("dark_group"):
        lake=g.groupby("geo_key").H17.mean()
        rr.append(dict(regime=k,n_lakes=len(lake),positive=sum(lake>0),lake_weighted_mean=lake.mean(),lake_median=lake.median(),
            positive_lake_median=lake[lake>0].median(),n_visits=len(g),visit_positive=sum(g.H17>0),visit_weighted_mean=g.H17.mean(),switchers=6))
    r=pd.DataFrame(rr)
    r["p_fisher"]=stats.fisher_exact(np.stack([r.positive,r.n_lakes-r.positive],axis=1)).pvalue
    save(r,"nla_hurdle_clean")
    raw["ln_chla"]=np.log(raw.chla_ugl.clip(lower=.1))
    raw["ln_color"]=np.log(raw.color_pt.clip(lower=1))
    raw["ln_zmax"]=np.log(raw.z_prof_max)
    raw["ln_elev"]=np.log1p(raw.elev_m.clip(lower=0))
    lookup=pd.read_csv(DATA/"r_fig4_nla_obs_partial_ols.csv")
    raw["bottom_anoxia"] = (raw.o_bot < 1).where(raw.o_bot.notna()).astype(float)
    terms = ["ln_chla","ln_color","ln_zmax","lat","ln_elev","doy"]
    rows=[]
    for target in [*lookup.target.unique(),"bottom_anoxia"]:
        sub = raw.dropna(subset=[target,"geo_key",*terms])
        model = smf.ols(target+" ~ "+" + ".join(terms),sub)
        fit = model.fit(cov_type="cluster",cov_kwds={"groups":sub.geo_key},use_t=True)
        for driver in terms[:2]:
            info = lookup[(lookup.target==target)&(lookup.driver==driver)]
            if not info.empty:
                record = info.iloc[0].to_dict()
                assert fit.nobs==record["n"] and np.isclose(fit.params[driver],record["beta"])
            else:
                record = dict(target=target,target_label="Bottom anoxia (probability)",driver=driver,
                              driver_label=lookup.loc[lookup.driver==driver,"driver_label"].iloc[0])
            lo,hi = fit.conf_int().loc[driver]
            rows.append(dict(record,beta=fit.params[driver],se=fit.bse[driver],pval=fit.pvalues[driver],
                             lo=lo,hi=hi,n=int(fit.nobs),lakes=sub.geo_key.nunique(),cluster="geo_key"))
    save(pd.DataFrame(rows),"nla_ols_clean")
def sweden():
    d=pd.read_csv(DATA/"v7_sweden_extirpation_chem_span8.csv")
    for k in ["tp","toc","zmax"]:d["log_"+k]=np.log10(d[k].clip(lower=1 if k=="zmax" else .5))
    coords=np.column_stack([d.lat,d.lon*np.cos(np.deg2rad(d.lat.mean()))])
    blocks=KMeans(n_clusters=5,random_state=42,n_init=20).fit_predict(coords)
    specs={"depth":["log_zmax"],"depth_TP_TOC":["log_zmax","log_tp","log_toc"],"climate":["sil_jja_p5","hw_jja_p5"]}
    rows=[]
    for target in ["lost_cold","lost_cold_strict2"]:
        y=d[target]
        for seed in range(-1,100):
            cv=list(LeaveOneGroupOut().split(d,y,blocks) if seed==-1 else StratifiedKFold(5,shuffle=True,random_state=seed).split(d,y))
            for label,cols in specs.items():
                pipe=make_pipeline(StandardScaler(),LogisticRegression(C=1))
                pred=cross_val_predict(pipe,d[cols],y,cv=cv,method="predict_proba")[:,1]
                rows.append(dict(endpoint=target,model=label,seed=seed,scheme="spatial" if seed==-1 else "stratified",n=len(y),events=y.sum(),
                                 auc=roc_auc_score(y,pred),brier=brier_score_loss(y,pred)))
    out=pd.DataFrame(rows)
    base=out[out.model=="depth"].set_index(["endpoint","seed"]).auc
    out["gain_vs_depth"]=out.auc-out.set_index(["endpoint","seed"]).index.map(base)
    save(out,"sweden_cv_clean")
    fe=pd.read_csv(DATA/"v7_sweden_s1_vs_hw_fe_panel.csv")
    save(fe[fe.outcome=="Cold-Water log(CPUE)"],"sweden_fe")
def synthesis():
    man=pd.read_csv(DATA/"v10_frozen_722_lake_manifest.csv")
    save(man[["lake_id","lat","lon","macro_v5","c17_0","dc17_tp_targeted_only","is_preoutcome_tp_target"]],"global_map")
    c=pd.read_csv(DATA/"v5_cmip6_ensemble_clean722_summary.csv")
    a=pd.read_csv(DATA/"v6_cmip6_5gcm_anoxia_heat_summary.csv")
    c=c.merge(a,on=["year_mid","decade","ssp"],validate="one_to_one")
    for k in ["avd","c17"]:
        c[k+"_60"]=c[k+"_u_m"]-.6*(c[k+"_u_m"]-c[k+"_52_m"])
        c[k+"_reference"]=c.ssp.map(c[c.year_mid==2025].set_index("ssp")[k+"_u_m"])
    save(c,"cmip6")
    l=pd.read_csv(DATA/"v6_l1_obs_water_hw_case_crossover.csv")
    save(l[l.spec=="WithinLakeMonth_BinaryHW"],"l1_strata")
    f=pd.read_csv(DATA/"v7_hygienic_5state_case_crossover.csv")
    save(f[f.spec=="3var"],"us_kills")
    e=pd.read_csv(DATA/"v7_hygienic_5state_fishkills.csv")
    results=[]
    for name,g in e.groupby("category"):
        results.append(dict(category=name,n=len(g),n_dates=g.date.nunique(),n_lakes=g.lake_uid.nunique(),june=(g.month==6).sum(),coldwater=g.is_coldwater.sum()))
    save(pd.DataFrame(results),"us_kill_counts")
    mashu=pd.read_csv(DATA/"v8_asia_mashu_212m_thermal_diode.csv")
    jja=mashu[mashu.month.isin([6,7,8])]
    save(pd.DataFrame([dict(days=len(mashu),jja_days=len(jja),z=z,swing=jja[z].max()-jja[z].min()) for z in ["0","205"]]),"mashu")
def optics():
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.metrics import confusion_matrix
    from sklearn.impute import SimpleImputer
    path=ASSETS/"nla_s2_raw"
    lab=pd.read_csv(path/"epa_nla_all4_summary.csv").groupby("geo_key",as_index=False).agg(
        kd=("kd_secchi","median"),chla=("chla_ugl","median"),color=("color_pt","median"),doc=("doc_mgl","median"))
    oli=pd.read_csv(path/"epa_nla_satellite_2d_optics.csv")
    s2=pd.read_csv(path/"v5_sentinel2_rededge_optics.csv")
    x=lab.merge(oli,on="geo_key").merge(s2,on="lake_id").dropna(subset=["chla","color","doc"])
    rows=[]
    for cutoff in [0,.60,.85]:
        sub=x[x.kd.fillna(0)>=cutoff]
        ratio=sub.color.clip(1,500)/sub.chla.clip(.2,500)
        keep=(ratio>=ratio.quantile(.65))|(ratio<=ratio.quantile(.35))
        y=(ratio[keep]<=ratio.quantile(.35)).astype(int)
        sets={"OLI":["opt_log_rb","opt_log_rg","opt_log_rr","opt_log_rnir","opt_hue"],
              "S2":["s2_ndci","s2_ci_re","s2_ln_re_r","s2_ln_g_b","s2_ln_r_g","s2_b04","s2_b05","s2_b06"],
              "Fused":["opt_log_rb","opt_log_rg","opt_log_rr","opt_hue","s2_ndci","s2_ci_re","s2_ln_re_r","s2_ln_g_b","s2_ln_r_g"]}
        for name,cols in sets.items():
            model=make_pipeline(SimpleImputer(strategy="median"),GradientBoostingClassifier(max_depth=2,n_estimators=60,learning_rate=.05,random_state=42))
            p=cross_val_predict(model,sub.loc[keep,cols],y,method="predict_proba",cv=StratifiedKFold(5,shuffle=True,random_state=42))[:,1]
            tn,fp,fn,tp=confusion_matrix(y,p>=.5).ravel()
            rows.append(dict(kd_min=cutoff,model=name,n=len(y),auc=roc_auc_score(y,p),tn=tn,fp=fp,fn=fn,tp=tp,
                             fpr=fp/(fp+tn),ppv=tp/(tp+fp)))
    save(pd.DataFrame(rows),"s2_optics")

def supporting_evidence():
    fk=pd.read_csv(DATA/"v7_hygienic_5state_fishkills.csv")
    peak=fk[(fk.category=="HYGIENIC_NATURAL") & fk.month.between(7,9)]
    gr=peak.groupby("date").agg(n=("date","size"),spring=("early_spring_days","sum"),hw=("hw5","sum"),bg=("bg_hw5","sum")).to_numpy()
    rng=np.random.default_rng(42)
    boot=gr[rng.integers(0,len(gr),(3000,len(gr)))].sum(axis=1)
    def est(v):
        n,s,hw,bg=v.T
        return np.array([s/n,(hw-bg)/(n-bg)*100])
    low,high=np.quantile(est(boot),[.025,.975],axis=1)
    save(pd.DataFrame(dict(metric=["spring_advance_days","HW5_attributable_pct"],n=len(peak),dates=len(gr),
                estimate=est(gr.sum(axis=0)),lo=low,hi=high)),"us_kills_date_bootstrap")
    china=pd.read_csv(DATA/"v8_asia_china_354lakes_do_trends.csv")
    ch=china[china.Temp>0]
    tab=pd.crosstab((ch.TP<0)&(ch.BOD<0),ch.DO>0).reindex(index=[True,False],columns=[True,False])
    odds,p=stats.fisher_exact(tab)
    save(pd.DataFrame(dict(dual_decline=[True,False],oxygen_increase=tab.iloc[:,0].values,n=tab.sum(axis=1).values,
                           fisher_or=odds,p=p,archive=len(china))),"china_oxygen")
    bm=pd.read_csv(DATA/"v5_mechanistic_benchmarks.csv")
    ext=pd.read_csv(DATA/"v5_nla_external_zeroshot.csv")
    save(pd.concat([bm.assign(archive="benchmarks"),ext.assign(archive="external")],ignore_index=True),"v5_benchmarks")
    casts=pd.read_csv(DATA/"v11_nz_casts_clean.csv")
    sl=pd.read_csv(DATA/"v11_nz_lakes_summary_clean.csv").set_index("lake")
    coords=np.radians(sl.loc[["Lake Rotoiti","Lake Rotoma"],["lat","lon"]].to_numpy())
    dlat,dlon=coords[1]-coords[0]
    km=12742*np.arcsin(np.sqrt(np.sin(dlat/2)**2+np.cos(coords[0,0])*np.cos(coords[1,0])*np.sin(dlon/2)**2))
    save(pd.DataFrame([dict(casts=len(casts),assigned=casts.lake.notna().sum(),do_obs=casts.n_do_obs.sum(),
        par_fits=casts.kd_par.count(),assigned_do=sl.n_do_obs.sum(),assigned_par=sl.n_kd.sum(),distance_km=km)]),"nz_archive_totals")
if __name__=="__main__":
    new_zealand()
    biwa()
    nla()
    synthesis()
    sweden()

    optics()


    supporting_evidence()

