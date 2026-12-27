"""Пассивно воспроизводит итог чистой серии в отдельный каталог."""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"src"))
from analyze_svhn_hog_clean import collect, stats
import hog_clean_plan as p


def describe(values):
    return dict(**stats(values),minimum=min(values),maximum=max(values),median=float(np.median(values)))


def compute():
    plan,inputs=p.prepare()
    rows,summary=collect(plan,p.SCIENCE,inputs)
    status=p.read_json(p.SCIENCE/"status.json")
    assert status["phase"]=="complete" and status["trained"]==status["completed"]==25
    assert not status["error"] and not status["active"]
    events=[json.loads(i) for i in (p.SCIENCE/"events.jsonl").read_text("utf8").splitlines()]
    counts=Counter(e["event"] for e in events)
    assert counts==dict(start=1,submitted=25,verified_on_disk=25,complete=1)
    assert {e["session"] for e in events}=={status["session"]}
    plan_sha=p.sha(p.MANIFEST.read_bytes())
    assert events[0]["authorization"]==plan_sha and events[0]["registration"]==plan["record_sha256"]
    assert events[-1]["elapsed_s"]==status["resources"]["elapsed_s"] and events[-1]["completed"]==25
    ids=Counter(r["id"] for r in rows)
    event_maps={t:{e["run_id"]:e for e in events if e["event"]==t}
                for t in ("submitted","verified_on_disk")}
    for t,index in event_maps.items():
        assert Counter(e["run_id"] for e in events if e["event"]==t)==ids
    df={k:dict(series=set(),images=0,n=0,tp=0,pred=0,recalls=[]) for k in range(10)}
    ties=Counter()
    for r,run in zip(rows,plan["runs"],strict=True):
        assert r["id"]==run["run_id"]
        key=r["id"]
        assert event_maps["verified_on_disk"][key]["hash"]==r["run_hash"]
        r["seed"]=run["seed"]
        cm=np.array(r["cm"])
        r["correct"]=int(cm.trace())
        pred=cm.sum(0)
        r["predicted_counts"]=pred.tolist()
        r["dominant_digit"]=r["classes"][int(pred.argmax())]
        r["train_s_per_frame"]=r["train_seconds"]/len(run["train_indices"])
        r["test_s_per_frame"]=r["test_seconds"]/len(run["test_indices"])
        r["worker_seconds"]=r["train_seconds"]+r["test_seconds"]
        r["dispatch_seconds"]=(datetime.fromisoformat(event_maps["verified_on_disk"][key]["utc"])-
                                datetime.fromisoformat(event_maps["submitted"][key]["utc"])).total_seconds()
        assert r["dispatch_seconds"]>=0
        individual=np.asarray(r["individual"]).reshape(300,3,10)
        rates=individual.sum(2)
        top=rates==rates.max(1,keepdims=True)
        tied=top.sum(1)>1
        assert tied.sum()==round(300*r["ties"]) and (rates.sum(1)==0).sum()==round(300*r["silent"])
        target=np.array([r["classes"].index(d) for d in run["test_labels"]])
        runner=np.argmax(top,axis=1)
        strict=(~tied)&(runner==target)
        assert strict.sum()==round(r["strict"]*300)
        credit=top[np.arange(300),target]/top.sum(1)
        ties["cases"]+=int(tied.sum())
        ties["correct"]+=int(((runner==target)&tied).sum())
        ties["uniform_credit"]+=float(credit[tied].sum())
        r["tie_winners"]=np.bincount(runner[tied],minlength=3).tolist()
        for i,v in enumerate(r["tie_winners"]):ties[f"position_{i+1}"]+=v
        r["neuron_selectivity"]=[]
        for i,d in enumerate(r["classes"]):
            t=df[d]; t["series"].add(r["block"]); t["n"]+=100
            t["tp"]+=int(cm[i,i]); t["pred"]+=int(pred[i])
            t["recalls"].append(r["recall"][i])
            if r["train_per_class"]==10:t["images"]+=100
            own=individual[target==i,i,:].mean(0)
            off=individual[target!=i,i,:].mean(0)
            r["neuron_selectivity"].extend(float((a-b)/(a+b)) if a+b else None for a,b in zip(own,off))
    digits=[]
    for digit,t in df.items():
        digits.append(dict(digit=digit,series=sorted(t["series"]),images=t["images"],exposures=t["n"],
            correct=t["tp"],predicted=t["pred"],precision=t["tp"]/t["pred"],
            recall=t["tp"]/t["n"],f1=2*t["tp"]/(t["n"]+t["pred"]),
            min_recall=min(t["recalls"]),max_recall=max(t["recalls"])))
    assert sum(t["images"] for t in digits)==1500
    assert sum(t["exposures"] for t in digits)==7500
    assert sum(r["correct"] for r in rows)==sum(t["correct"] for t in digits)
    assert len({i for r in plan["runs"] for i in r["train_indices"]})==750
    assert len({i for r in plan["runs"] for i in r["test_indices"]})==1500
    assert len({i for r in plan["runs"] for k in ("train","test") for i in r[k+"_indices"]})==2250
    assert sum(len(inputs[r["id"]]["train"][1]) for r in rows)==2250
    assert sum(len(r["individual"]) for r in rows)==7500
    for metrics in summary.values():
        for level,d in metrics["by_size"].items():
            if "mean" in d:d.update(describe(d["values"]))
    overall={k:describe([r[k] for r in rows]) for k in ("accuracy","macro_f1","macro_precision","macro_recall",
               "min_recall","ties","silent","strict","strict_accuracy","target_share","dominance","direct_f1",
               "input","excitatory","inhibitory","mean_weight","zeros","saturated",
               "train_s_per_frame","test_s_per_frame","worker_seconds","dispatch_seconds")}
    telemetry=p.read_json(p.SCIENCE/f"resources-{status['session']}.json")
    assert len(telemetry["samples"])==telemetry["summary"]["samples_count"]
    assert telemetry["summary"]["elapsed_s"]==status["resources"]["elapsed_s"]
    assert "brian2" not in sys.modules
    return p.signed(dict(registration=plan["record_sha256"],manifest_sha256=plan_sha,status=status,
        primary="Macro F1",results=rows,summary=summary,overall=overall,digits=digits,tie_audit=ties,
        integrity=dict(events=counts,train_exposures=2250,test_exposures=7500,unique_train=750,
          unique_test=1500,unique_total=2250,initial_and_prefix=True,weights_frozen=True,
          checkpoint_hashes=True,isolation=plan["isolation"]),
        telemetry=telemetry["summary"],sizes=plan["size_levels"]))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--load",type=Path)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    data=p.read_json(args.load) if args.load else compute()
    p.verify_signed(data)
    if not args.load:p.atomic_json(args.out/"analysis.json",data)
    from render import render
    nb=render(data,args.out)
    with (args.out/"presentation.ipynb").open("x",encoding="utf8") as file:
        json.dump(nb,file,ensure_ascii=False,indent=1)


if __name__=="__main__":
    main()

