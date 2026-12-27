"""Пассивная диагностика весов и спайков. Только записанные ответы."""
import numpy as np
from analyze_svhn_plasticity import summarize, cosine
from analyze_svhn_hog import stats


def summarize_size(run, bundle, inputs, boundaries):
    out=summarize(run,bundle,inputs,pilot=True)
    record,initial,final=bundle
    test=record["test"]
    counts=np.asarray([r["stimulus"]["e_counts"] for r in test])
    labels=np.asarray([r["truth"] for r in test])
    out["neuron_selectivity"]=[]
    for j,digit in enumerate(run["classes"]):
        own=counts[labels==digit,10*j:10*j+10].mean(0)
        other=counts[labels!=digit,10*j:10*j+10].mean(0)
        out["neuron_selectivity"].extend(float((a-b)/(a+b)) if a+b else None for a,b in zip(own,other))
    # Общие прототипы B40 позволяют сравнивать геометрию весов на одном эталоне.
    train,y=inputs["train"]
    centers=np.stack([train[:120][y[:120]==k].mean(0) for k in run["classes"]])
    out["prototype_cosine_common"]=[cosine(w,centers).tolist() for w in (initial,final)]
    out["prototype_margin"]=float(np.mean(np.diag(out["prototype_cosine_common"][1])-
                         (np.sum(out["prototype_cosine_common"][1],axis=1)-np.diag(out["prototype_cosine_common"][1]))/2))
    out["trajectory"]=[]
    for row,h,dynamics in zip(record["train"],record["history"],out["history"],strict=True):
        group=row["stimulus"]["groups"]
        target=run["classes"].index(row["truth"])
        out["trajectory"].append(dict(index=row["index"],digit=row["truth"],
           mean=float(np.mean(h["sums"])/324),zero=sum(h["zero"])/9720,
           cap=sum(h["saturated"])/9720,target_share=group[target]/sum(group) if sum(group) else None,
           strict=all(group[target]>v for j,v in enumerate(group) if j!=target),
           direct=h["drive"],groups=group,neuron=row["stimulus"]["e_counts"],
           input=row["stimulus"]["input"],inhibitory=row["stimulus"]["inhibitory"],
           target=dynamics["target"],other=dynamics["other"]))
    out["milestones"]=[]
    for n in boundaries:
        end=3*n
        if end>len(out["trajectory"]):
            break
        window=out["trajectory"][max(0,end-120):end]
        shares=[r["target_share"] for r in window if r["target_share"] is not None]
        out["milestones"].append(dict(per_digit=n,mean=window[-1]["mean"],zero=window[-1]["zero"],
             cap=window[-1]["cap"],strict=float(np.mean([r["strict"] for r in window])),
             target_share=float(np.mean(shares)) if shares else None,
             drive_target=float(np.mean([r["direct"][run["classes"].index(r["digit"])] for r in window])),
             delta_target=float(np.mean([r["target"]["delta_mean"] for r in window])),
             delta_other=float(np.mean([r["other"]["delta_mean"] for r in window]))))
    return out


def paired(rows):
    results={}
    for key in ("macro_f1","accuracy","min_recall","macro_precision","macro_recall","strict","strict_accuracy",
                "ties","silent","dominance","target_share","direct_f1","prototype_margin","weight_mean","weight_zero","weight_cap"):
        a=[r[key] for r in rows if r["size"]==40]
        b=[r[key] for r in rows if r["size"]==200]
        effects=[y-x if x is not None and y is not None else None for x,y in zip(a,b,strict=True)]
        results[key]={tag:dict(values=v,**(stats(v) if None not in v and len(v)>1 else {}))
                       for tag,v in (("B40",a),("B200",b),("B200-B40",effects))}
    return results

