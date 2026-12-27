"""Пассивная статистика. Повторы усредняются внутри сети."""
import argparse
import sys
import numpy as np
from sklearn.metrics import precision_recall_fscore_support
import hog_noise_plan as p
from analyze_svhn_hog import stats
from run_svhn_hog_noise import audit


def describe(values):
    return dict(values=values,**(stats(values) if len(values)>1 and None not in values else {}))


def metrics(record,classes):
    rows=record["test"]
    y=np.array([r["truth"] for r in rows])
    pred=np.array([r["predicted"] for r in rows])
    result=p.hog.diag.quality(y,pred,classes)
    p.require(result["cm"]==record["metrics"]["cm"],"Матрица ошибок")
    prec,rec,f1,_=precision_recall_fscore_support(y,pred,labels=classes,zero_division=0)
    groups=np.array([r["stimulus"]["groups"] for r in rows])
    target=np.array([classes.index(int(a)) for a in y])
    goal=groups[np.arange(len(y)),target]
    other=np.where(np.eye(3,dtype=bool)[target],-1,groups).max(1)
    d=np.array(record["distortion"])
    direct=np.asarray(classes)[np.array([r["drive"] for r in rows]).argmax(1)]
    result.update(precision=prec.tolist(),recall=rec.tolist(),f1=f1.tolist(),strict=float(np.mean(goal>other)),
        ties=float(np.mean([r["tie"] for r in rows])),silent=float(np.mean([r["silent"] for r in rows])),
        dominance=float(max(np.sum(pred==k) for k in classes)/len(y)),
        predicted_counts=[int(np.sum(pred==k)) for k in classes],
        target_share=float(goal.sum()/groups.sum()) if groups.sum() else None,
        direct_f1=p.hog.diag.quality(y,direct,classes)["macro_f1"],
        **{k:float(np.mean([r["stimulus"][k] for r in rows])) for k in ("input","excitatory","inhibitory")},
        **dict(zip(("rgb_rmse","rgb_mae","clip_fraction","hog_l1"),d.mean(0).tolist())))
    return result,y==pred


def analyze(pilot=False):
    plan,_=p.prepare(pilot)
    folder=p.TECH/"pilot" if pilot else p.SCIENCE
    records,confirmed=audit(folder,plan,keep=True)
    p.require(len(records)==len(confirmed)==len(plan["tasks"]) and
              p.read_json(folder/"status.json")["phase"]=="complete","Серия не завершена")
    controls={}
    rows=[]
    for task in plan["tasks"]:
        key=task["network"]
        run=plan["sources"][key]["run"]
        rec=records[task["id"]]
        values,correct=metrics(rec,run["classes"])
        if task["kind"]=="clean":
            controls[key]=(values,correct)
        clean,prior=controls[key]
        transitions=dict(right_right=int((prior&correct).sum()),right_wrong=int((prior&~correct).sum()),
            wrong_right=int((~prior&correct).sum()),wrong_wrong=int((~prior&~correct).sum()))
        row=dict(**task,classes=run["classes"],metrics=values,transitions=transitions,
            delta_accuracy=clean["accuracy"]-values["accuracy"],delta_f1=clean["macro_f1"]-values["macro_f1"],
            elapsed_s=rec["test_seconds"],worker_seconds=rec["worker_seconds"])
        p.require(abs((transitions["right_wrong"]-transitions["wrong_right"])/len(correct)-
                      row["delta_accuracy"])<1e-12,"Баланс переходов")
        rows.append(row)
    keys=("accuracy","macro_f1","macro_precision","macro_recall","min_recall","strict","ties","silent","dominance",
          "target_share","direct_f1","input","excitatory","inhibitory","rgb_rmse","rgb_mae","clip_fraction","hog_l1",
          "delta_accuracy","delta_f1")
    summary=[]
    for kind,sigma in sorted({(x["kind"],x["sigma"]) for x in rows}):
        condition=[r for r in rows if (r["kind"],r["sigma"])==(kind,sigma)]
        per_network={}
        for network in controls:
            reps=[r for r in condition if r["network"]==network]
            p.require(len(reps)==(1 if pilot or kind=="clean" else 3),"Повторы")
            result={}
            for k in keys:
                v=[r[k] if k in ("delta_accuracy","delta_f1") else r["metrics"][k] for r in reps]
                result[k]=dict(repeats=v,mean=float(np.mean(v)) if None not in v else None)
            per_network[network]=result
        summary.append(dict(kind=kind,sigma=sigma,networks=per_network,
                            between={k:describe([v[k]["mean"] for v in per_network.values()]) for k in keys}))
    p.require("brian2" not in sys.modules,"Требуется пассивный анализ")
    return p.signed(dict(registration=plan["record_sha256"],primary=plan["primary"],pilot=pilot,
                         results=rows,summary=summary))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--analyze",action="store_true")
    modes.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    result=analyze(args.pilot)
    out=(p.TECH if args.pilot else p.RESULTS)/"analysis.json"
    p.atomic_json(out,result)
    print("Проходов обработано",len(result["results"]))

