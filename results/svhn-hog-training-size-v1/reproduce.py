"""Пассивно воспроизводит анализ и приложение к блокноту в отдельный каталог."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"src"))
from analyze_svhn_training_size import analyze
from analyze_svhn_hog import stats
from plasticity_plan import controls
import training_size_plan as p
from run_svhn_training_size import audit


def compute():
    data=analyze()
    data.pop("record_sha256")
    plan=p.read_json(p.MANIFEST)
    ctx=data["status"]
    assert ctx["phase"]=="complete" and not ctx["error"] and not ctx["active"]
    events=[json.loads(line) for line in (p.SCIENCE/"events.jsonl").read_text("utf8").splitlines()]
    counts=Counter(e["event"] for e in events)
    assert counts==dict(start=1,submitted=3,verified_on_disk=3,complete=1)
    assert {e["session"] for e in events}=={ctx["session"]}
    assert events[0]["registration"]==data["registration"]
    new,confirmed=audit(p.SCIENCE,plan)
    for name in ("submitted","verified_on_disk"):
        assert Counter(e["run_id"] for e in events if e["event"]==name)==Counter(new.keys())
    assert len(confirmed)==3
    old={r["run_id"]:b for r,b in controls()}
    assert len(old)==3
    assert sum(len(b[0]["train"]) for b in new.values())==1800
    assert sum(len(b[0]["test"]) for b in new.values())==900
    assert plan["counts"]==dict(unique=2700,additional=1440,reserve=4500)
    data["integrity"]=dict(counts,**plan["counts"],new=len(new),historical=len(old),
         train=1800,validation=900,matched_prefix=120,checkpoint_hash_verified=True,
         initial_rng_verified=True,frozen_weights_verified=True)
    data["telemetry"]=p.read_json(p.SCIENCE/f"resources-{ctx['session']}.json")["summary"]
    rows=data["rows"]
    for row in rows:
        rec,_,_= (old if row["size"]==40 else new)[row["id"]]
        for rec_key,new_key in (("train","train_s_per_frame"),("test","test_s_per_frame")):
            row[new_key]=rec[rec_key+"_seconds"]/len(rec[rec_key])
        cm=np.array(row["cm"])
        row["dominant_digit"]=row["classes"][int(cm.sum(0).argmax())]
        for field in ("input","excitatory","inhibitory"):
            row["validation_"+field]=row["events"]["test"][field]
        for milestone in row["milestones"]:
            end=3*milestone["per_digit"]
            window=row["trajectory"][end-120:end]
            own=[row["classes"].index(t["digit"]) for t in window]
            grouped=np.array([t["groups"] for t in window])
            drive=np.array([t["direct"] for t in window])
            targets=grouped[np.arange(len(window)),own]
            ev=grouped.sum(1)
            milestone["exc"]=float(ev.mean())
            milestone["inh"]=float(np.mean([t["inhibitory"] for t in window]))
            milestone["silence"]=float(np.mean(ev==0))
            milestone["ties"]=float(np.mean((grouped==grouped.max(1)[:,None]).sum(1)>1))
            milestone["target_spikes"]=float(targets.mean())
            milestone["other_spikes"]=float((ev-targets).mean()/2)
            milestone["drive_other"]=float(((drive.sum(1)-drive[np.arange(len(window)),own])/2).mean())
            a,b=milestone["target_spikes"],milestone["other_spikes"]
            milestone["selectivity"]=(a-b)/(a+b) if a+b else None
            for role in ("target","other"):
                for key in ("increased","decreased"):
                    milestone[f"{role}_{key}"]=sum(t[role][key] for t in window)
    for field in ("train_s_per_frame","test_s_per_frame","validation_input","validation_excitatory","validation_inhibitory"):
        a=[r[field] for r in rows[::2]]
        b=[r[field] for r in rows[1::2]]
        data["groups"][field]={k:dict(values=v,**stats(v)) for k,v in
            (("B40",a),("B200",b),("B200-B40",[y-x for x,y in zip(a,b,strict=True)]))}
    assert "brian2" not in sys.modules
    return p.signed(data)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--load",type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    data=p.read_json(args.load) if args.load else compute()
    p.verify_signed(data)
    if not args.load:
        p.atomic_json(args.out/"analysis.json",data)
    from render import render
    nb=render(data,args.out)
    with (args.out/"presentation.ipynb").open("x",encoding="utf8") as file:
        json.dump(nb,file,ensure_ascii=False,indent=1)


if __name__=="__main__":
    main()

