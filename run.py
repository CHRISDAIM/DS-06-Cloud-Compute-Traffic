"""Chronological benchmarks and static deployment artifacts."""
import argparse
import hashlib
from html import escape
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             mean_absolute_error, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
import ingest

CFG=json.loads(Path(__file__).with_name("project.json").read_text())

def block_ci(d, key, step, report):
    values=(d.assign(diff=np.abs(d.y-d.model)-np.abs(d.y-d.baseline))
              .groupby(key).agg(s=("diff","sum"),n=("diff","size")))
    n=len(values)
    if n<5: return
    block=min(step,n)
    si=np.r_[values.s,values.s]; ni=np.r_[values.n,values.n]
    rng=np.random.default_rng(42)
    estimates=[]
    for _ in range(1000):
        idx=(rng.integers(0,n,int(np.ceil(n/block)))[:,None]+np.arange(block)).ravel()[:n]
        estimates.append(si[idx].sum()/ni[idx].sum())
    report["model_minus_baseline_mae_95pct_circular_block_bootstrap"]=np.quantile(estimates,[.025,.975]).tolist()

def regression(raw, cutoff, mode):
    if raw.duplicated(["series","t"]).any(): raise ValueError("Duplicate timestamps for a series")
    if raw.y.dropna().lt(0).any(): raise ValueError("Negative observations")
    retail=mode=="retail"
    lag1, seasonal, freq=(1,4,"W-MON") if retail else (24,168,"h")
    groups=[]
    for series,a in raw.groupby("series"):
        a=a.sort_values("t").set_index("t").asfreq(freq)
        a["series"]=str(series)
        for lag in (lag1,lag1*2,seasonal):
            a[f"lag{lag}"]=a.y.shift(lag)
        a["roll_mean"]=a.y.shift(lag1).rolling(4 if retail else 168,min_periods=2 if retail else 96).mean()
        a["month"]=a.index.month
        if not retail:
            a["hour"]=a.index.hour
            a["weekday"]=a.index.dayofweek
        groups.append(a.reset_index())
    d=pd.concat(groups,ignore_index=True).sort_values(["t","series"]).dropna(subset=["y",f"lag{seasonal}"])
    pre=d[d.t<cutoff].copy()
    test=d[d.t>=cutoff].copy()
    assert pre.t.max()<test.t.min()
    categorical=["series"]
    numerical=[c for c in d.columns if c not in ["series","t","y"]]
    x=ColumnTransformer([("s",OneHotEncoder(handle_unknown="ignore",sparse_output=False),categorical),("n","passthrough",numerical)])
    model=make_pipeline(x,HistGradientBoostingRegressor(max_iter=110,max_leaf_nodes=15,min_samples_leaf=12,l2_regularization=1,random_state=42))
    model.fit(pre,pre.y)
    test["model"]=np.maximum(0,model.predict(test))
    test["baseline"]=test[f"lag{seasonal}"]
    metrics={}
    for c in ["model","baseline"]:
        metrics[c]={"mae":float(mean_absolute_error(test.y,test[c])),
                    "wape":float(np.abs(test.y-test[c]).sum()/test.y.abs().sum())}
    method=f"lag {seasonal} time steps"
    m={"metric":"MAE (lower is better)","baseline":method,"scores":metrics}
    block_ci(test,"t",4 if retail else 168,m)
    m["weather_lag24_used"]="temp_lag24" in d
    by=test.groupby("series").apply(lambda z:pd.Series({"observations":len(z),"mean_actual":z.y.mean(),"model_mae":mean_absolute_error(z.y,z.model),"baseline_mae":mean_absolute_error(z.y,z.baseline)}),include_groups=False).reset_index()
    for c in ["baseline","model"]:
        q=pre.groupby("series").y.quantile(.9)
        peak=test.series.map(q)
        metrics[c]["peak_f1"]=float(f1_score(test.y>=peak,test[c]>=peak,zero_division=0))
    if retail:
        q=pre.assign(error=(pre.y-pre[f"lag{seasonal}"])).groupby("series").error.quantile(.8).clip(lower=0)
        for c in ["baseline","model"]:
            supply=np.ceil(test[c]+test.series.map(q))
            metrics[c]["scenario_cost"]=float((4*(test.y-supply).clip(lower=0)+(supply-test.y).clip(lower=0)).sum())
            metrics[c]["scenario_short_units"]=float((test.y-supply).clip(lower=0).sum())
        test["decision"]=np.ceil(test.model+test.series.map(q)).astype(int)
    elif mode=="cloud":
        capacity=1_000_000
        for c in ["baseline","model"]:
            slots=np.ceil(test[c]*1.15/capacity)
            metrics[c]["proxy_capacity_shortage_hours"]=int((test.y>slots*capacity).sum())
            metrics[c]["proxy_unused_slot_equivalent_hours"]=float((slots-test.y/capacity).clip(lower=0).sum())
        test["decision"]=np.ceil(test.model*1.15/capacity).astype(int)
    else:
        level=test.series.map(pre.groupby("series").y.quantile(.9))
        test["decision"]=np.where(test.model>=level,"staffing/peak review","normal")
        by["most_frequent_peak_hour"]=by.series.map(test[test.y>=level].groupby("series").t.apply(lambda x:x.dt.hour.mode().iat[0]))
        if mode=="transit":
            test["surprise_units"]=test.y-test.model
            by["largest_positive_forecast_residual"]=by.series.map(test.groupby("series").surprise_units.max())
    # Operational drift indicator is a diagnostic, not a retraining policy.
    z=test.copy()
    z["error"]=np.abs(z.y-z.model)
    grouped=z.groupby(z.t.dt.to_period("M")).error.mean()
    m["observed_mae_by_calendar_month"]={str(k):float(v) for k,v in grouped.items()}
    return pre,test,by,m

def classifier(d,cutoff,mode):
    if not set(d.y.unique())=={0,1}: raise ValueError("Expected both outcome classes")
    # Labels used for training must already be known at the deployment date.
    pre=d[(d.t<cutoff)&(d.outcome_time<cutoff)].copy()
    test=d[d.t>=cutoff].copy()
    assert pre.t.max()<test.t.min() and pre.outcome_time.max()<cutoff
    if mode=="hotels":
        cats=["hotel","meal","market_segment","distribution_channel","reserved_room_type","deposit_type","customer_type"]
        nums=["lead_time","arrival_weekday","arrival_month","night_bucket","adults"]
    else:
        cats=["seller_state","customer_state"]
        nums=["items","price","freight","promised_days","approval_hours","weekday","same_state"]
    x=ColumnTransformer([("s",OneHotEncoder(handle_unknown="ignore",sparse_output=False),cats),("n",SimpleImputer(strategy="median"),nums)])
    model=make_pipeline(x,HistGradientBoostingClassifier(max_iter=90,max_leaf_nodes=15,min_samples_leaf=40,l2_regularization=1,random_state=42))
    model.fit(pre,pre.y)
    grp="series"
    rate=pre.groupby(grp).y.agg(["sum","size"])
    prob=(rate["sum"]+100*pre.y.mean())/(rate["size"]+100)
    test["baseline"]=test[grp].map(prob).fillna(pre.y.mean())
    test["model"]=model.predict_proba(test)[:,1]
    test=test.sort_values("t")
    metrics={}
    for c in ["model","baseline"]:
        metrics[c]={"average_precision":float(average_precision_score(test.y,test[c])),
                    "brier":float(brier_score_loss(test.y,test[c])),
                    "roc_auc":float(roc_auc_score(test.y,test[c]))}
        selected=test.groupby(test.t.dt.to_period("W")).apply(lambda v:v.nlargest(max(1,int(.1*len(v))),c).y.agg(["size","sum"]),include_groups=False)
        metrics[c]["recall_at_10pct_weekly_review_budget"]=float(selected["sum"].sum()/test.y.sum())
        metrics[c]["precision_at_10pct_weekly_review_budget"]=float(selected["sum"].sum()/selected["size"].sum())
    m={"metric":"Average precision (higher is better)","baseline":"historical segment prevalence, shrunk to overall mean","scores":metrics,
       "holdout_event_rate":float(test.y.mean()),"pre_cutoff_unresolved_rows_excluded":int((d.t<cutoff).sum()-len(pre))}
    if mode=="hotels":
        by=test.groupby(grp).agg(observations=("y","size"),cancellations=("y","sum"),expected=("model","sum"),nights=("night_bucket","sum"))
        by["expected_retained_room_nights"]=test.assign(retained=test.night_bucket*(1-test.model)).groupby(grp).retained.sum()
        by["median_observed_adr"]=test[test.adr.between(1,700)].groupby(grp).adr.median()
        test["decision"]=test.night_bucket*(1-test.model)
    else:
        by=test.groupby(grp).agg(observations=("y","size"),late_shipments=("y","sum"),expected_late=("model","sum"))
        by=by[by.observations>=100]
        test["decision"]=np.where(test.model>=.20,"review","standard")
    by=by.reset_index()
    return pre,test,by,m

def write_outputs(pre,test,by,metrics):
    out=Path("site"); out.mkdir(exist_ok=True)
    metrics.update(train_rows=len(pre),test_rows=len(test),train_first=str(pre.t.min()),train_last=str(pre.t.max()),
                   test_first=str(test.t.min()),test_last=str(test.t.max()),unique_series=int(test.series.nunique()))
    sources=[s for s in CFG["files"] if (Path(__import__("os").environ.get("PORTFOLIO_DATA","data"))/s).exists()]
    metrics["source_sha256"]={s:hashlib.file_digest(ingest.get(s).open("rb"),"sha256").hexdigest() for s in sources}
    (out/"metrics.json").write_text(json.dumps(metrics,indent=2,allow_nan=False)+"\n")
    by.to_csv(out/"segments.csv",index=False,float_format="%.5g")
    m=CFG["mode"]
    if m in {"hotels","shipments"}:
        # Never publish per-booking or per-order records.
        hist=(test.assign(date=test.t.dt.to_period("W").astype(str)).groupby("date")
              .agg(actual=("y","mean"),baseline=("baseline","mean"),model=("model","mean"),n=("y","size")).reset_index())
    else:
        hist=test.groupby("t").agg(actual=("y","sum"),baseline=("baseline","sum"),model=("model","sum")).tail(336).reset_index().rename(columns={"t":"date"})
        if m=="retail": hist=hist.tail(15)
        test[["t","series","model","baseline","decision"]].tail(120).to_csv(out/"decision-replay.csv",index=False)
    hist.to_csv(out/"holdout-replay.csv",index=False,float_format="%.7g")
    html_table=by.head(25).round(3).to_html(index=False,border=0)
    names={"actual":"#397acb","baseline":"#be6327","model":"#268257"}
    arr=hist[list(names)]
    maxv=max(arr.max().max(),.01)*1.1
    lines=[]
    for k,color in names.items():
        p=" ".join(f"{14+i*732/max(1,len(hist)-1):.1f},{212-v*195/maxv:.1f}" for i,v in enumerate(arr[k]))
        lines.append(f'<polyline points="{p}" stroke="{color}" stroke-width="2.1" fill="none"/>')
    score=pd.DataFrame(metrics["scores"]).T.round(4).to_html(border=0)
    notes="".join("<li>"+escape(x)+"</li>" for x in CFG["limits"])
    scale=f"Vertical range: 0 to {maxv:,.3g}; {escape(str(hist.date.iloc[0]))} to {escape(str(hist.date.iloc[-1]))}."
    (out/"index.html").write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{escape(CFG['title'])}</title><style>
    body{{font:16px/1.6 system-ui,sans-serif;max-width:1040px;margin:auto;padding:1.5rem;background:#f2f6fa;color:#153047}} section{{background:#fff;border-radius:14px;margin:1rem 0;padding:1.2rem;overflow:auto}} h1{{line-height:1.08;font-size:clamp(2rem,5vw,3.6rem)}} table{{border-collapse:collapse}} td,th{{padding:.48rem .62rem;border-bottom:1px solid #ddd;text-align:right}} a{{color:#145390}} svg{{display:block;background:#f5faff;width:100%;max-height:340px;border-radius:8px}} footer{{font-size:14px}}</style>
    <main><p>DATA SCIENCE OPERATIONS LAB · HISTORICAL REPLAY</p><h1>{escape(CFG['title'])}</h1><p>{escape(CFG['decision'])}</p>
    <section><h2>Chronological holdout</h2><p>{escape(metrics['test_first'])} to {escape(metrics['test_last'])} · {len(test):,} scored observations · Reference: {escape(metrics['baseline'])}</p>{score}</section>
    <section><h2>Observed and predicted</h2><p><b style="color:#397acb">Observed</b> · <b style="color:#be6327">Baseline</b> · <b style="color:#268257">Model</b></p><svg viewBox="0 0 760 230" role="img" aria-label="Observed and predicted holdout values by time">{''.join(lines)}</svg><small>{scale}</small></section>
    <section><h2>Operating segments</h2>{html_table}</section><section><h2>Interpretation and limits</h2><ul>{notes}</ul></section>
    <footer><a href="metrics.json">Metrics and provenance</a> · <a href="holdout-replay.csv">Aggregate replay</a> · <a href="segments.csv">Segment results</a> · <a href="{escape(CFG['source'])}">Data source</a></footer></main></html>""")

def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    mode=CFG["mode"]
    raw,cutoff=getattr(ingest,mode)()
    result=classifier(raw,cutoff,mode) if mode in {"hotels","shipments"} else regression(raw,cutoff,mode)
    write_outputs(*result)

if __name__=="__main__":
    main()
