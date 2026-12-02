"""Matched seasonal pulse experiments with disjoint windows and exact paired lake contrasts."""
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import json,os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon,rankdata
from v11_simstrat import experiment_cache, CACHE, DAYS, daily, lakes, model, safe, save, water_density_kgm3, weather

DOY=DAYS.dayofyear.to_numpy()
CALENDAR=dict(February=45,March=75,April=105,May=135,June=166,July=182,August=213)
KEY=["Overturn","Onset","August"]
def windows(b):
    dr=water_density_kgm3(b["tb"])-water_density_kgm3(b["ts"])
    clim=pd.DataFrame(dict(day=DOY,dr=dr,dt=b["ts"]-b["tb"])).groupby("day").mean()
    minimum=int(clim.loc[1:90,"dr"].idxmin())
    spring=clim.loc[minimum+1:182]
    onset=spring[(spring.dr>=.10)&(spring.dt>=1.5)]
    if onset.empty:
        raise ValueError("No spring threshold crossing")
    onset=int(onset.index[0])
    start=max(1,min(minimum-6,onset-14))
    onstart=max(onset,start+14)
    assert start+13 < onstart
    return dict(Overturn=start,Onset=onstart,**CALENDAR),dict(winter_min_doy=minimum,minimum_drho=clim.loc[minimum,"dr"],
             threshold_doy=onset,onset_drho=clim.loc[onset,"dr"],onset_dt=clim.loc[onset,"dt"],onset_shift=onstart-onset,
             overturn_contains_min=start<=minimum<=start+13)
def experiment(r, previous=None):
    met=weather(r)
    def run(pulse):
        return daily(r,model(r,met,r.cal_fwind,r.cal_fsed,r.kd0,pulse))
    b=run(None)
    starts,diag=windows(b)
    rows,profiles,trials=[],[],[]
    for window,start in starts.items():
        if previous is not None:
            old=next((x for x in previous[0] if x["window"]==window and x["protocol"]=="B" and x["clock"]=="post"),None)
            if old is None or old["matched_025"]: continue
        end=start+13
        clocks={"post":(DOY>=end)&(DOY<=end+4),"summer":b["summer"]}
        for lag in [7,30,90]: clocks[f"lag{lag}"]=DOY==end+lag
        attempts={}
        def simulate(amp):
            amp=round(float(amp),6)
            if amp not in attempts:
                s=run((start,amp))
                diffs={k:s[k]-b[k] for k in ["qh","qe","qt","profile","h17","c17","avd1","ob","ts","tb"]}
                out={}
                for clock,mask in clocks.items():
                    n_years=len(np.unique(DAYS[mask].year))
                    rec={k:np.mean(v[mask],axis=0) for k,v in diffs.items()}
                    # Equal post-pulse times for state variables. Integrate exposure over the elapsed
                    # lag for C17 and AVD1, or over the explicitly named summer / five-day interval.
                    cum=((DOY>end)&(DOY<=end+int(clock[3:]))) if clock.startswith("lag") else mask
                    for k in ["c17","avd1"]:
                        rec[k+"_cumulative"]=diffs[k][cum].sum()/n_years
                    rec["n_days"]=int(mask.sum())
                    out[clock]=rec
                attempts[amp]=out
                trials.append(dict(lake_id=r.lake_id,window=window,amplitude=amp,achieved=out["post"]["qt"]))
            return attempts[amp]["post"]["qt"]
        if previous is not None:
            hist={x["amplitude"]:x["achieved"] for x in previous[2] if x["window"]==window}
            hist[0.]=0.
            # Diagnose ice-insulated and non-monotone responses inside the fixed bounds.
            for amp in [1.,6.,12.,16.]:
                if min(hist.values())<=25<=max(hist.values()): break
                if amp not in hist: hist[amp]=simulate(amp)
            for _ in range(12):
                if min(abs(v-25) for v in hist.values())<=.20: break
                xy=sorted(hist)
                bounds=[(a,b) for a,b in zip(xy,xy[1:]) if (hist[a]-25)*(hist[b]-25)<0 and b-a>.00001]
                if not bounds: break
                lo,hi=min(bounds,key=lambda pair:min(abs(hist[i]-25) for i in pair))
                mid=round(max(.25,(lo+hi)/2),6)
                if mid in hist: break
                hist[mid]=simulate(mid)
            best=min((a for a in hist if a>0),key=lambda a:abs(hist[a]-25))
            if abs(hist[best]-25)>=abs(old["qt"]-25): continue
            simulate(best)
            protocols={"B":best}
        else:
            q=simulate(4.)
            protocols={"A":4.}
            if window in KEY:
                # Linear estimate from control and +4 C, then secant using achieved heat.
                # Safeguard secants by the physical bounds and an observed sign bracket.
                tested={0.:0.,4.:q}
                amp=np.clip(4*25/max(q,.1),1.,9.)
                for step in range(8):
                    amp=round(float(amp),6)
                    heat=simulate(amp)
                    tested[amp]=heat
                    if abs(heat-25)<=.2: break
                    pts=sorted(tested,key=lambda a:abs(tested[a]-25))
                    a,c=pts[:2]
                    guess=a+(25-tested[a])*(a-c)/(tested[a]-tested[c]) if tested[a]!=tested[c] else np.nan
                    brackets=[(l,h) for l,h in zip(sorted(tested),sorted(tested)[1:]) if (tested[l]-25)*(tested[h]-25)<0]
                    lo,hi=min(brackets,key=lambda p:p[1]-p[0]) if brackets else (.25,16.)
                    if not np.isfinite(guess) or not lo<guess<hi: guess=(lo+hi)/2 if brackets else (hi if heat<25 else lo)
                    amp=np.clip(guess,.25,16.)
                    if round(float(amp),6) in tested: break
                protocols["B"]=min(attempts,key=lambda a:abs(attempts[a]["post"]["qt"]-25))
        for protocol,amp in protocols.items():
            post=attempts[amp]["post"]
            for clock,rec in attempts[amp].items():
                key=dict(lake_id=r.lake_id,name=r["name"],protocol=protocol,window=window,clock=clock)
                rows.append(dict(**key,**diag,start_doy=start,end_doy=end,amplitude=amp,dose_degd=amp*14,
                                 dq_tot_post=post["qt"],matched_025=abs(post["qt"]-25)<=.25,
                                 deep_fraction_post=post["qh"]/post["qt"] if post["qt"]>1. else np.nan,
                                 **{k:v for k,v in rec.items() if k!="profile"}))
                for z,t in zip(np.linspace(0,1,25),rec["profile"]):
                    profiles.append(dict(**key,z_norm=z,dT=t))
    if previous is not None:
        replace={(r["protocol"],r["window"]) for r in rows}
        rows=[r for r in previous[0] if (r["protocol"],r["window"]) not in replace]+rows
        profiles=[r for r in previous[1] if (r["protocol"],r["window"]) not in replace]+profiles
        trials=previous[2]+trials
    return rows,profiles,trials

def job(r):
    fp=experiment_cache("pulse")/("pulse_"+safe(r.lake_id)+".json")
    if not fp.exists():
        res=experiment(r)
        tmp=fp.with_suffix(".tmp")
        tmp.write_text(json.dumps(res,default=lambda x:x.item()))
        tmp.replace(fp)
    refined=fp.with_suffix(".refined.json")
    if not refined.exists():
        initial=json.loads(fp.read_text())
        needed=any(x["protocol"]=="B" and x["clock"]=="post" and not x["matched_025"] for x in initial[0])
        result=experiment(r,initial) if needed else initial
        tmp=refined.with_suffix(".tmp")
        tmp.write_text(json.dumps(result,default=lambda x:x.item()))
        tmp.replace(refined)
    fp=refined
    print("completed",r.lake_id,flush=True)
    return json.loads(fp.read_text())

def exact(diff):
    d=diff[diff!=0]
    if not len(d): return 1.
    p=wilcoxon(d,method="exact",alternative="two-sided").pvalue
    if len(np.unique(abs(d)))==len(d): return p
    # SciPy 1.13 uses the untied null. Enumerate the tied midrank sign distribution by DP.
    ranks=(2*rankdata(abs(d))).astype(int)
    counts=np.zeros(ranks.sum()+1,dtype=np.int64)
    counts[0]=1
    for rank in ranks: counts[rank:]+=counts[:-rank].copy()
    tail=min(ranks[d>0].sum(),ranks[d<0].sum())
    return min(1.,2*counts[:tail+1].sum()/2**len(d))

def summarize(df):
    measures=["qt","qh","qe","deep_fraction_post","h17","c17_cumulative","avd1_cumulative","ob","ts","tb"]
    out=[]; tests=[]
    for (protocol,clock),block in df.groupby(["protocol","clock"]):
        for window,g in block.groupby("window"):
            for k in measures:
                v=g[k]
                out.append(dict(protocol=protocol,clock=clock,window=window,metric=k,n=v.count(),mean=v.mean(),median=v.median(),q25=v.quantile(.25),q75=v.quantile(.75)))
        for k in measures:
            wide=block.pivot(index="lake_id",columns="window",values=k)
            for a,b in combinations(KEY,2):
                diff=(wide[a]-wide[b]).dropna()
                sets={"all":[],**{i:[i] for i in diff.index},"both_swiss":["CH_1339","CH_1328"]}
                for label,exc in sets.items():
                    v=diff.drop(exc,errors="ignore").to_numpy()
                    tests.append(dict(protocol=protocol,clock=clock,metric=k,first=a,second=b,excluded=label,n=len(v),n_nonzero=(v!=0).sum(),
                                      n_positive=(v>0).sum(),mean=v.mean(),median=np.median(v),q25=np.quantile(v,.25),q75=np.quantile(v,.75),p_exact=exact(v)))
    # Restrict each contrast to lakes matching the target in both windows.
    flux=df[df.protocol=="B"]
    for clock,part in flux.groupby("clock"):
        for a,b in combinations(KEY,2):
            flags=part.pivot(index="lake_id",columns="window",values="matched_025")
            ids=flags.index[flags[a] & flags[b]]
            for k in measures:
                wide=part.pivot(index="lake_id",columns="window",values=k).loc[ids]
                v=(wide[a]-wide[b]).dropna().to_numpy()
                if not len(v): continue
                tests.append(dict(protocol="B",clock=clock,metric=k,first=a,second=b,excluded="outside_pair_tolerance",n=len(v),
                    n_nonzero=(v!=0).sum(),n_positive=(v>0).sum(),mean=v.mean(),median=np.median(v),
                    q25=np.quantile(v,.25),q75=np.quantile(v,.75),p_exact=exact(v)))
                for excluded in [*ids,"both_swiss"]:
                    omit=["CH_1339","CH_1328"] if excluded=="both_swiss" else [excluded]
                    dv=(wide[a]-wide[b]).drop(omit,errors="ignore").dropna().to_numpy()
                    if not len(dv): continue
                    tests.append(dict(protocol="B",clock=clock,metric=k,first=a,second=b,excluded="matched_except_"+excluded,
                           n=len(dv),n_nonzero=(dv!=0).sum(),n_positive=(dv>0).sum(),mean=dv.mean(),median=np.median(dv),
                           q25=np.quantile(dv,.25),q75=np.quantile(dv,.75),p_exact=exact(dv)))
    for item in out: item["sample"]="all_attempted"
    eligible=flux[flux.clock=="post"].groupby("lake_id").matched_025.all()
    for (clock,window),g in flux[flux.lake_id.isin(eligible[eligible].index)].groupby(["clock","window"]):
        for k in measures:
            v=g[k].dropna()
            out.append(dict(protocol="B",clock=clock,window=window,metric=k,n=len(v),mean=v.mean(),median=v.median(),
                            q25=v.quantile(.25),q75=v.quantile(.75),sample="matched_all_three"))
    save(pd.DataFrame(out),"seasonal_summary")
    save(pd.DataFrame(tests),"seasonal_paired_sensitivity")
def main():
    with ThreadPoolExecutor(max_workers=int(os.getenv("V11_PULSE_WORKERS",9))) as pool:
        results=list(pool.map(job,[r for _,r in lakes().sort_values("zmax",ascending=False).iterrows()]))
    frames=[pd.DataFrame([row for result in results for row in result[i]]) for i in range(3)]
    df=frames[0]
    df.loc[df.dq_tot_post<=1.,"deep_fraction_post"]=np.nan
    w=df.query("protocol=='A' and clock=='post'").pivot(index="lake_id",columns="window",values="start_doy")
    assert len(w)==22 and (w.Overturn+13<w.Onset).all()
    assert len(df)==22*(len(CALENDAR)+2+3)*5
    for tab,name in zip(frames,["pde_22lakes_seasonal_diode","pde_22lakes_seasonal_profiles","seasonal_heat_matching_trials"]): save(tab,name)
    summarize(df)
if __name__=="__main__":
    main()



