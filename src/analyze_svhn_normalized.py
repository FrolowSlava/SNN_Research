"""Пассивная обработка неизменяемых записей парного опыта. Без Brian2 и pickle."""
import json
from statistics import mean, stdev
import numpy as np
from analyze_svhn_rgb import describe
from rgb_storage import load_completed
from normalized_plan import SCIENCE, RESULTS, load_science, prepare, encode, require, atomic_json


def correlation(x,y):
    if np.ptp(x)==0 or np.ptp(y)==0:
        return None
    return float(np.corrcoef(x.ravel(),y.ravel())[0,1])


def summarize_row(r,bundle,inputs):
    rec,w0,w=bundle
    d=describe(r,bundle)
    d.update(mode=r["mode"],target_hz=r["target_hz"])
    g=w.reshape(3,10,3072).mean(axis=1)
    group_means=g.mean(axis=1)
    d.update(group_weights=group_means.tolist(),group_gap=float(np.ptp(group_means)),
             weight_leader=int(group_means.argmax()+1))
    for part,tag in (("train","fit"),("test","val")):
        x,y=inputs[part]
        z=np.array([r["classes"].index(t) for t in y])
        hz=encode(x,r["mode"],r["target_hz"])
        obs=rec[part]
        require(np.allclose(.35*hz.sum(1),[v["expected_input"] for v in obs],rtol=1e-14,atol=0),
                "Не совпали ожидаемые входные события")
        counts=np.array([v["stimulus"]["groups"] for v in obs])
        total=counts.sum(1)
        d[tag+"_brightness_E"]=correlation(x.mean((1,2,3)),total)
        drive=.35*hz@g.T
        def by_true(v):
            return np.stack([v[z==i].mean(0) for i in range(3)])
        d[tag+"_drive"]=by_true(drive).tolist()
        d[tag+"_activity"]=by_true(counts).tolist()
        d[tag+"_drive_target"]=float((drive.argmax(1)==z).mean())
        mu=by_true(x.reshape(len(x),3072))
        def similarity(a,b):
            return [[correlation(q,m) for m in b] for q in a]
        d[tag+"_similarity"]=similarity(g,mu)
        d[tag+"_residual"]=similarity(g-g.mean(0),mu-mu.mean(0))
        v=[d[tag+"_residual"][i][i] for i in range(3)]
        d[tag+"_alignment"]=mean(v) if None not in v else None
        if part=="train":
            def first(a):
                return bool(a[0]>max(a[1:]))
            cum=counts.cumsum(0)
            d["first_cumulative"]=[first(a) for a in cum]
            d["first_cumulative_fraction"]=mean(d["first_cumulative"])
            d["first_single_fraction"]=mean(first(a) for a in counts)
            d["thirds"]=[a.sum(0).tolist() for a in np.array_split(counts,3)]
            d["first_thirds"]=sum(map(first,d["thirds"]))
            d["first_total"]=int(first(cum[-1]))
        else:
            t=counts[np.arange(len(z)),z]
            live=total>0
            strict=t>np.max(counts[np.arange(3)!=z[:,None]].reshape(-1,2),1)
            d["strict"]=float(strict.mean())
            d["target_share_nonzero"]=float((t[live]/total[live]).mean()) if live.any() else None
            d["dominant_class"]=r["classes"][int(np.argmax(d["predicted"]))]
            d["first_prediction"]=d["predicted"][0]/len(z)
            require(int(strict.sum())==sum(s["truth"]==s["predicted"] and not s["tie"] for s in obs),
                    "Строгие победы")
    return d


def aggregate(rows):
    pairs=[]
    for block in sorted({r["block"] for r in rows}):
        pair={r["mode"]:r for r in rows if r["block"]==block}
        if len(pair)==2:
            pairs.append((pair["control"],pair["normalized"]))
    skip={"block","level","seed","alpha","target_hz","dominant_class","weight_leader"}
    def stats(x):
        a=[v for v in x if v is not None]
        return dict(n=len(a),mean=mean(a) if a else None,sd=stdev(a) if len(a)>1 else None)
    out={}
    if pairs:
        for k,value in pairs[0][0].items():
            if k in skip or not (value is None or isinstance(value,(int,float))):
                continue
            c,n=zip(*[(a[k],b[k]) for a,b in pairs])
            delta=[b-a if a is not None and b is not None else None for a,b in zip(c,n)]
            out[k]=dict(control=stats(c),normalized=stats(n),delta=stats(delta),by_block=delta)
    return dict(blocks=[a["block"] for a,b in pairs],metrics=out)


def analyze(plan,folder,inputs):
    bundles=load_completed(folder,plan)
    initial={}
    rows=[]
    for r in plan["runs"]:
        k=r["run_id"]
        if k not in bundles:
            continue
        bundle=bundles[k]
        identity=bundle[0]["initial"]
        require(initial.setdefault(r["block"],identity)==identity,"Различие инициализаций в паре")
        rows.append(summarize_row(r,bundle,inputs[k]))
    return dict(registration=plan["record_sha256"],complete=len(rows)==len(plan["runs"]),
                runs=rows,paired=aggregate(rows))


def science():
    plan=load_science()
    return analyze(plan,SCIENCE,prepare(plan))


if __name__=="__main__":
    result=science()
    if result["complete"]:
        path=RESULTS/"analysis.json"
        if path.exists():
            require(json.loads(path.read_bytes())==result,"Другой анализ уже сохранён")
        else:
            atomic_json(path,result)
        print(path)
    else:
        print("Завершено",len(result["runs"]),"из 6. Итоговая сводка не публикуется.")
