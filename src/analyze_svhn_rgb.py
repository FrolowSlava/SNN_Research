"""Пассивная обработка пилота и девяти валидационных опытов. Без импорта Brian2."""
import json
from statistics import mean, stdev
import numpy as np
from rgb_plan import SCIENCE, TECH, load_science, read_json
from rgb_storage import load_completed
from snn_parallel.contracts import require, verify_signed

def describe(run, bundle):
    raw,a,b=bundle
    cm=np.asarray(raw["metrics"]["cm"],int)
    diag=cm.diagonal()
    true=cm.sum(axis=1)
    pred=cm.sum(axis=0)
    precision=diag/np.maximum(pred,1)
    recall=diag/true
    f1=2*diag/(true+pred)
    rows=raw["test"]
    unique=[v for v in rows if not v["tie"]]
    require(np.array_equal(true,[run["test_per_class"]]*3),"Баланс")
    d=dict(id=run["run_id"],block=run["block"],level=run["level"],seed=run["seed"],
           alpha=run["alpha"],classes=run["classes"],cm=cm.tolist(),predicted=pred.tolist(),
           by_class=dict(precision=precision.tolist(),recall=recall.tolist(),f1=f1.tolist()),
           accuracy=float(diag.sum()/len(rows)),macro_p=float(precision.mean()),macro_r=float(recall.mean()),
           macro_f1=float(f1.mean()),ties=raw["metrics"]["ties"]/len(rows),
           silence=raw["metrics"]["silent"]/len(rows),dominance=float(pred.max()/len(rows)),
           unique_n=len(unique),unique_accuracy=mean(int(v["predicted"]==v["truth"]) for v in unique) if unique else None,
           w_before=float(a.mean()),w_after=float(b.mean()),zero=float((b==0).mean()),cap=float((b==.05).mean()),
           train_s=raw["train_seconds"],validation_s=raw["test_seconds"])
    for part in ("train","test"):
        obs=raw[part]
        key="fit" if part=="train" else "val"
        d[key+"_expected"]=mean(row["expected_input"] for row in obs)
        for k in ("input","excitatory","inhibitory"):
            d[key+"_"+k]=mean(row["stimulus"][k] for row in obs)
        for j in range(3):
            d[f"{key}_g{j+1}"]=sum(row["stimulus"]["groups"][j] for row in obs)
    return d

def summarize(plan,folder):
    verify_signed(plan)
    bundles=load_completed(folder,plan)
    initial={}
    rows=[]
    for run in plan["runs"]:
        rid=run["run_id"]
        if rid not in bundles:
            continue
        bundle=bundles[rid]
        init=bundle[0]["initial"]
        require(initial.setdefault(run["block"],init)==init,"Начальные состояния не совпали")
        rows.append(describe(run,bundle))
    groups=[]
    for level in (1,2,3):
        part=[r for r in rows if r["level"]==level]
        if not part:
            continue
        metrics={}
        for key in part[0]:
            if key in ("id","seed","block","level","alpha","classes","cm","predicted","by_class"):
                continue
            values=[r[key] for r in part if r[key] is not None]
            metrics[key]=dict(n=len(values),mean=mean(values) if values else None,
                              sd=stdev(values) if len(values)>1 else None)
        groups.append(dict(level=level,alpha=part[0]["alpha"],n=len(part),metrics=metrics))
    complete=len(rows)==len(plan["runs"])
    top=[]
    if complete and plan["kind"]=="validation":
        require(len(groups)==3 and all(g["n"]==3 for g in groups),"Сетка")
        best=max(g["metrics"]["macro_f1"]["mean"] for g in groups)
        top=[g["level"] for g in groups if g["metrics"]["macro_f1"]["mean"]==best]
    return dict(complete=complete,runs=rows,by_level=groups,leaders=top),bundles

if __name__=="__main__":
    report,_=summarize(load_science(),SCIENCE)
    print(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))
