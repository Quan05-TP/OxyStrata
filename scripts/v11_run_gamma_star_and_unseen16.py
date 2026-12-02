"""Freeze historical 22-lake OLS predictions, calibrate baselines and evaluate independent sweeps."""
import itertools
import json
import os
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.metrics import accuracy_score, r2_score, roc_auc_score
from v11_simstrat import experiment_cache, ASSETS, CACHE, DATA, GAMMAS, daily, lakes, model, safe, save, seasonal_means, weather

ENDPOINTS = ["h17","c17","avd1","zt17","zo3"]
def crossing(g, v, descending=True):
    # A plateau at zero with no directional change does not identify a crossover.
    g,v = np.asarray(g),np.asarray(v)
    finite = np.isfinite(v)
    if not finite.any() or np.all(v[finite]==0):
        return np.nan,"unidentified"
    for i in range(len(v)-1):
        a,b = v[i:i+2]
        if np.isfinite([a,b]).all() and a!=b and ((a>=0>=b) or (not descending and a<=0<=b)):
            return g[i]-a*(g[i+1]-g[i])/(b-a),"bracketed"
    if (v[finite]>0).all(): return np.nan,"above_grid"
    if (v[finite]<0).all(): return np.nan,"below_grid"
    return np.nan,"unresolved"

def features(df):
    return np.column_stack((df.do_bot_obs,np.log(df.zmax),np.log(df.kd0)))

def add_scores(df):
    for suffix in ["ols","depth","constant"]:
        df["margin_"+suffix] = df["pred_"+suffix]-df.gamma
        df["ratio_"+suffix] = df["pred_"+suffix]/(df.gamma+.05)
    df["positive_h17"] = df.d_h17>0
    return df

def freeze():
    frozen=pd.read_csv(DATA/"v10_pde_22lakes_gamma_star_law.csv").rename(columns={"ob0":"do_bot_obs"})
    archive=pd.read_csv(DATA/"v6_pde_22lakes_earth_system.csv")
    archive=archive[archive.gamma_lab.isin(GAMMAS+[1.25,1.65]) & ~archive.scenario.str.contains("Clearing")]
    for lid,group in archive.sort_values("gamma_lab").groupby("lake_id"):
        assert len(group)==7
        h,_=crossing(group.gamma_lab,group.d_h17)
        assert np.isclose(h,frozen.set_index("lake_id").loc[lid,"gamma_star_h17"])
    x,y=features(frozen),np.log(frozen.gamma_star_h17)
    unseen=lakes(True)
    obs=unseen.copy()
    assert len(obs)==16 and obs.hemisphere.value_counts().to_dict()=={"SH":8,"NH":8}
    # Check geography in addition to the disjoint source identifiers.
    train=lakes()
    for r in obs.itertuples():
        assert np.hypot(train.lat-r.lat,(train.lon-r.lon)*np.cos(np.deg2rad(r.lat))).min()>.02
    for suffix,cols in [("ols",[0,1,2]),("depth",[1])]:
        est=LinearRegression().fit(x[:,cols],y)
        obs["pred_"+suffix]=np.exp(est.predict(features(obs)[:,cols]))
        frozen["pred_"+suffix]=np.exp(cross_val_predict(LinearRegression(),x[:,cols],y,cv=LeaveOneOut()))
        if suffix=="ols":
            save(pd.DataFrame([dict(intercept=est.intercept_,do_bot=est.coef_[0],ln_zmax=est.coef_[1],ln_kd=est.coef_[2],lolo_log_r2=r2_score(y,np.log(frozen.pred_ols)))]),"gamma_star_equation")
    frozen["pred_constant"]=obs["pred_constant"]=.25
    cols=["lake_id","pred_ols","pred_depth","pred_constant"]
    blind=obs[["lake_id","name","hemisphere","do_bot_obs","zmax","kd0",*cols[1:]]].rename(columns={"zmax":"zmax_m","kd0":"kd_obs"})
    path=DATA/"v11_gamma_star_unseen16_predictions_frozen.csv"
    if path.exists():
        pd.testing.assert_frame_equal(pd.read_csv(path),blind.reset_index(drop=True),check_exact=False,rtol=1e-13,atol=1e-14)
    else:
        save(blind,"gamma_star_unseen16_predictions_frozen")
    scores=archive.rename(columns={"gamma_lab":"gamma","d_avd1_pct_d":"d_avd1"}).merge(frozen[cols+["do_bot_obs","zmax","kd0","gamma_star_h17","gamma_star_pi1"]],on="lake_id",suffixes=("","_training"),validate="many_to_one")
    scores=scores.rename(columns={"do_bot_obs":"do_bot_training_sim"})
    save(add_scores(scores)[["lake_id","gamma","zmax","kd0","do_bot_training_sim","gamma_star_h17","gamma_star_pi1","d_h17","d_zt17","d_zo3","d_c17","d_avd1","positive_h17",*cols[1:],*[p+k for p in ["margin_","ratio_"] for k in ["ols","depth","constant"]]]],"gamma_star_training_lolo")
    return frozen,obs

def simulate_lake(r,unseen):
    met=weather(r)
    def run(fw,fs,kd,zth=None):
        return daily(r,model(r,met,fw,fs,kd),zth)
    trials=[]
    if unseen:
        for fw,fs in itertools.product([.4,.75,1.1],[-10.,-40.,-80.]):
            day=run(fw,fs,r.kd0)
            mean=seasonal_means(day)
            # Equal residual weights per 2 C, 2 C and 2 mg/L.
            loss=sum(((mean[key]-target)/2)**2 for key,target in
                     [("ts",r.t_surf_obs),("tb",r.t_bot_obs),("ob",r.do_bot_obs)])
            trials.append(dict(lake_id=r.lake_id,fw=fw,fs=fs,loss=loss,zth=day["zth"],**mean))
        best=min(trials,key=lambda d:d["loss"])
        fw,fs,zth=best["fw"],best["fs"],best["zth"]
        base=best
    else:
        fw,fs,zth=r.cal_fwind,r.cal_fsed,r.zth_ref
        base=seasonal_means(run(fw,fs,r.kd0))
    rows=[]
    for amp in ([.5] if unseen else [.25,.5,1.]):
        dose_rows=[]
        for gamma in GAMMAS+[1.65,2.5,4.]:
            if gamma>1.38 and dose_rows[-1]["d_h17"]<=0: break
            mean=seasonal_means(run(fw,fs*(1+amp)**gamma,r.kd0*(1+amp),zth))
            dose_rows.append(dict(lake_id=r.lake_id,name=r["name"],hemisphere=r.hemisphere,
                                  kd_fraction=amp,gamma=gamma,primary=gamma in GAMMAS,fw=fw,fs=fs,
                                  zth=zth,base_h17=base["h17"],**{"d_"+k:mean[k]-base[k] for k in ENDPOINTS}))
        g=pd.DataFrame(dose_rows)
        h,hs=crossing(g.gamma,g.d_h17)
        pi=g.d_zo3/g.d_zt17.where(abs(g.d_zt17)>1e-4)
        p,ps=crossing(g.gamma,pi-1,False)
        for record in dose_rows:
            record.update(gamma_star_h17=h,h17_root_status=hs,gamma_star_pi1=p,pi_root_status=ps)
        rows.extend(dose_rows)
    return rows,trials

def cached_job(arg):
    r,unseen=arg
    fp=experiment_cache("gamma")/("gamma_"+safe(r.lake_id)+".json")
    if not fp.exists():
        result=simulate_lake(r,unseen)
        tmp=fp.with_suffix(".tmp")
        tmp.write_text(json.dumps(result))
        tmp.replace(fp)
    print("completed",r.lake_id,flush=True)
    return json.loads(fp.read_text())

def metrics(df):
    rows=[]
    for subset,g in [("all",df),("contested",df[df.gamma.isin([.25,.5,.85])])]:
        for law in ["ols","depth","constant"]:
            m=g["margin_"+law]
            roots=g.drop_duplicates("lake_id").dropna(subset=["gamma_star_h17"])
            roots=roots[roots.gamma_star_h17>0]
            rows.append(dict(subset=subset,law=law,n=len(g),correct=int(((m>0)==g.positive_h17).sum()),
                             accuracy=accuracy_score(g.positive_h17,m>0),auc_margin=roc_auc_score(g.positive_h17,m),
                             auc_ratio=roc_auc_score(g.positive_h17,g["ratio_"+law]),n_positive_roots=len(roots),
                             log_r2=r2_score(np.log(roots.gamma_star_h17),np.log(roots["pred_"+law])),
                             spearman=spearmanr(roots.gamma_star_h17,roots["pred_"+law]).statistic if law!="constant" else np.nan))
    out=pd.DataFrame(rows)
    for k in ["accuracy","auc_margin","auc_ratio","log_r2"]:
        for null in ["constant","depth"]:
            out[k+"_gain_vs_"+null]=out[k]-out.subset.map(out[out.law==null].set_index("subset")[k])
    return out

def main():
    frozen,obs=freeze()
    args=[(r,u) for u,df in [(True,obs),(False,lakes())] for _,r in df.sort_values("zmax",ascending=False).iterrows()]
    with ThreadPoolExecutor(max_workers=int(os.getenv("V11_GAMMA_WORKERS",10))) as pool:
        result=list(pool.map(cached_job,args))
    records=pd.DataFrame([row for rr,_ in result for row in rr])
    save(pd.DataFrame([row for _,tr in result for row in tr]),"unseen16_calibration_grid")
    train=records[records.lake_id.isin(frozen.lake_id)].copy()
    save(train,"gamma_star_22lakes_multidose")
    unseen=records[records.lake_id.isin(obs.lake_id)].merge(obs.drop(columns="met"),on=["lake_id","name","hemisphere"],validate="many_to_one")
    save(add_scores(unseen),"gamma_star_unseen16_blind")
    primary=unseen[unseen.primary]
    assert len(primary)==80 and train.primary.sum()==330
    save(metrics(primary),"gamma_star_unseen16_metrics")
    counts=[]
    historical=pd.read_csv(DATA/"v11_gamma_star_training_lolo.csv").assign(primary=True,kd_fraction=.5)
    for cohort,df in [("archive",historical),("multidose",train),("unseen",unseen)]:
        for (lid,amp),g in df[df.primary].groupby(["lake_id","kd_fraction"]):
            for k in ["h17","avd1","c17"]:
                v=g["d_"+k]
                counts.append(dict(cohort=cohort,lake_id=lid,kd_fraction=amp,endpoint=k,n=len(g),negative=(v<0).sum(),zero=(v==0).sum(),positive=(v>0).sum()))
    save(pd.DataFrame(counts),"gamma_endpoint_counts")

if __name__=="__main__":
    main()



