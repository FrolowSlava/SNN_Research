"""Пассивная диагностика HOG-SNN. Не загружает pickle, не импортирует Brian2."""
import sys
import numpy as np
from sklearn.metrics import precision_recall_fscore_support
from hog_plan import (SCIENCE, TECH, MANIFEST, RESULTS, PARTS, load_science, prepare,
                      diag, read_json, require, sha, atomic_json, signed)
from hog_storage import load_completed
from run_svhn_hog import schedule


def stats(values):
    return dict(mean=float(np.mean(values)),sd=float(np.std(values,ddof=1)))


def initial(seed,d):
    # Проверено побитово на пилоте для обоих размеров. Порядок S1 — группа, вход, E.
    return (.05*np.random.RandomState(seed).rand(3,d,10)).transpose(0,2,1).reshape(30,d)


def drive(w,hz):
    return .35*hz@w.reshape(3,10,-1).mean(1).T


def preflight():
    plan=load_science()
    inputs=prepare(plan)
    state=schedule(SCIENCE,plan,inputs)
    require(not state["trained"] and len(state["pending"])==9,"Проверка до запуска")
    tech=read_json(TECH/"pilot.json")
    done=load_completed(TECH/"pilot",tech)
    checks=read_json(TECH/"checks.json")
    pilot=[]
    for run in tech["runs"]:
        r,w,t=done[run["run_id"]]
        require(np.array_equal(w,initial(run["seed"],run["dimension"])),"Порядок весов")
        audit=[z for h in r["history"] for z in h.get("normalization",[])]
        pilot.append(dict(mode=run["mode"],train_s=r["train_seconds"],validation_s=r["test_seconds"],
            events=[u["stimulus"]["input"] for u in r["train"]+r["test"]],
            before=float(w.mean()),after=float(t.mean()),
            increased=sum(sum(u["increased"]) for u in r["history"]),
            decreased=sum(sum(u["decreased"]) for u in r["history"]),
            sums=[float(w.sum(1).mean())]+[float(np.mean(u["sums"])) for u in r["history"]],
            normalized=len(audit),unreachable=sum(not z["feasible"] for z in audit),
            max_error=max([abs(z["error"]) for z in audit],default=None),
            changed=sum(z["changed"] for z in audit),
            saturation=float(np.mean([z["saturated"] for z in audit])) if audit else None))
    preview=[]
    prototypes=[]
    for run in plan["runs"]:
        k=run["run_id"]
        (x,y),(v,t)=[inputs[k][part] for part in PARTS]
        w=initial(run["seed"],run["dimension"])
        preview.append(dict(id=k,mean=float(w.mean()),sd=float(w.std(ddof=1)),
                      min=float(w.min()),max=float(w.max()),hash=sha(w.tobytes()),
                      drive=drive(w,x).mean(0).tolist(),peak_hz=float(max(x.max(),v.max())),
                      budget_error=float(np.max(abs(np.r_[x,v].sum(1)-3300)))))
        if run["mode"]=="B":
            classes=run["classes"]
            centers=np.stack([x[y==d].mean(0) for d in classes])/3300
            dist=np.linalg.norm(v[:,None,:]/3300-centers[None,:,:],axis=2)
            pred=np.array(classes)[dist.argmin(1)]
            prototypes.append(dict(block=run["block"],classes=classes,
                                   **diag.quality(t,pred,classes)))
    require(all(preview[j]["hash"]==preview[j+1]["hash"] for j in (1,4,7)),"Разные B/C")
    return dict(registration=sha(MANIFEST.read_bytes()),dry_run=state,initial=preview,
                prototypes=prototypes,summary={m:stats([r[m] for r in prototypes])
                for m in ("accuracy","macro_f1","macro_precision","macro_recall")},
                pilot=pilot,checks=checks)


def hog_map(w):
    # 3×3 перекрывающихся блока, по 2×2 ячейки, девять ориентаций.
    a=w.reshape(3,10,3,3,2,2,9).mean(1)
    out=np.zeros((3,4,4,9))
    n=np.zeros((4,4))
    for i,j in np.ndindex(3,3):
        out[:,i:i+2,j:j+2]+=a[:,i,j]
        n[i:i+2,j:j+2]+=1
    return (out/n[None,:,:,None]).tolist()


def summarize(run,bundle,inputs):
    r,w,t=bundle
    classes=run["classes"]
    require(np.array_equal(w,initial(run["seed"],run["dimension"])),"Инициализация S1")
    rows=r["test"]
    x,y=inputs["test"]
    pred=[a["predicted"] for a in rows]
    metrics=diag.quality(y,pred,classes)
    require(metrics["cm"]==r["metrics"]["cm"] and metrics["accuracy"]==r["metrics"]["accuracy"],
            "Матрица ошибок")
    p,rec,f,_=precision_recall_fscore_support(y,pred,labels=classes,zero_division=0)
    g=np.array([a["stimulus"]["groups"] for a in rows])
    u=np.array([classes.index(int(a)) for a in y])
    target=g[np.arange(len(y)),u]
    other=np.where(np.eye(3,dtype=bool)[u],-1,g).max(1)
    sums=g.sum(1)
    active=sums>0
    d=drive(t,x)
    require(np.allclose(d,[a["drive"] for a in rows],atol=1e-10,rtol=0),"Прямой вход")
    def selectivity(values):
        own=np.array([values[u==j,j].mean() for j in range(3)])
        off=np.array([values[u!=j,j].mean() for j in range(3)])
        return dict(own=own.tolist(),other=off.tolist(),index=[
            float((a-b)/(a+b)) if a+b else None for a,b in zip(own,off)])
    def weight_stats(a):
        means=a.reshape(3,10,-1).mean((1,2))
        return dict(mean=float(a.mean()),zero=float((a==0).mean()),cap=float((a==.05).mean()),
                    groups=means.tolist(),gap=float(np.ptp(means)),
                    orientation_maps=hog_map(a) if run["mode"]!="A" else None)
    audit=[z for h in r["history"] for z in h.get("normalization",[])]
    m=dict(**metrics,precision=p.tolist(),f1=f.tolist(),
           strict=float(np.mean(target>other)),dominance=float(max(pred.count(k) for k in classes)/len(y)),
           ties=float(r["metrics"]["ties"]/len(y)),silent=float(r["metrics"]["silent"]/len(y)),
           target_share=float(target.sum()/sums.sum()) if active.any() else None,
           active_mean_share=float(np.mean(target[active]/sums[active])) if active.any() else None,
           spikes=selectivity(g),target_mean=float(target.mean()),off_mean=float((sums-target).mean()/2),
           direct_initial=selectivity(drive(w,x)),direct_final=selectivity(d),
           weights_before=weight_stats(w),weights_after=weight_stats(t),
           unreachable=sum(not a["feasible"] for a in audit),
           events={part:{name:float(np.mean([a["stimulus"][name] for a in r[part]]))
                         for name in ("input","excitatory","inhibitory")} for part in PARTS})
    return dict(block=run["block"],mode=run["mode"],classes=classes,**m)


def analyze(plan,inputs,folder):
    state=schedule(folder,plan,inputs)
    require(not state["pending"] and not state["unlogged"],"Ожидается полная серия")
    done=load_completed(folder,plan)
    rows=[summarize(r,done[r["run_id"]],inputs[r["run_id"]]) for r in plan["runs"]]
    groups={}
    block_ids=sorted(set(r["block"] for r in rows))
    lookup={(r["block"],r["mode"]):r for r in rows}
    for key in ("macro_f1","accuracy","macro_precision","macro_recall","min_recall","strict",
                "dominance","ties","silent","target_share","target_mean","off_mean"):
        def values(label):
            a=[lookup[i,label[0]][key] for i in block_ids]
            if "-" in label:
                b=[lookup[i,label[-1]][key] for i in block_ids]
                a=[x-y if x is not None and y is not None else None for x,y in zip(a,b)]
            return dict(values=a,**(stats(a) if len(a)>1 and None not in a else {}))
        groups[key]={label:values(label) for label in ("A","B","C","B-A","C-B","C-A")}
    return dict(plan=plan["record_sha256"],rows=rows,groups=groups)


if __name__=="__main__":
    opt=sys.argv[1:]
    if opt==["--preflight"]:
        result=preflight()
        out=RESULTS/"preflight.json"
        print(result["summary"])
    elif opt==["--check-pilot"]:
        pilot=read_json(TECH/"pilot.json")
        print(len(analyze(pilot,prepare(pilot),TECH/"pilot")["rows"]),"технических записей")
        out=None
    elif opt==["--analyze"]:
        plan=load_science()
        result=analyze(plan,prepare(plan),SCIENCE)
        out=RESULTS/"analysis.json"
    else:
        raise SystemExit("--preflight, --check-pilot или --analyze")
    require("brian2" not in sys.modules,"Граница анализа")
    if out:
        atomic_json(out,signed(result))
