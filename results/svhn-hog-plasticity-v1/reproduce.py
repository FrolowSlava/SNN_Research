"""Из корня проекта. Пассивный анализ в отдельный указанный каталог."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"src"))
from analyze_svhn_plasticity import analyze, base
import plasticity_plan as p
from svhn_data import load_split

OUT = p.RESULTS
MODES = "BDEF"


def compute():
    d=analyze()
    d.pop("record_sha256")
    plan=p.load_science()
    done=p.load_completed(p.SCIENCE,plan)
    control=p.controls()
    events=[json.loads(line) for line in (p.SCIENCE/"events.jsonl").read_text("utf8").splitlines()]
    counts=Counter(e["event"] for e in events)
    assert counts==dict(start=1,submitted=9,verified_on_disk=9,complete=1)
    assert {e["session"] for e in events}=={d["status"]["session"]}
    assert events[0]["registration"]==plan["record_sha256"]
    assert events[0]["authorization"]==p.sha(p.MANIFEST.read_bytes())
    for name in ("submitted","verified_on_disk"):
        assert Counter(e["run_id"] for e in events if e["event"]==name)==Counter(done.keys())
    for e in events:
        if e["event"]=="verified_on_disk":
            assert e["hash"]==done[e["run_id"]][0]["record_sha256"]
    telemetry=p.read_json(p.SCIENCE/("resources-"+d["status"]["session"]+".json"))
    assert telemetry["summary"]==d["status"]["summary"] and len(telemetry["samples"])==1596
    feat=p.read_json(ROOT/"results/svhn-feature-diagnostics-v1/manifest.json")
    p.verify_signed(feat)
    hold={i for b in feat["blocks"] for i in b["confirmation"]["indices"]}
    used={i for r in plan["runs"] for part in ("train","test") for i in r[part+"_indices"]}
    assert len(hold)==4500 and len(used)==1260 and not hold & used
    d["integrity"]=dict(journal=counts, controls=len(control), new=len(done),unique=len(used),
          reserve=len(hold),train=sum(len(v[0]["train"]) for v in done.values()),
          test=sum(len(v[0]["test"]) for v in done.values()))
    assert (d["integrity"]["train"],d["integrity"]["test"])==(1080,2700)
    bundles=dict(done)
    for r,b in control: bundles[r["run_id"]]=b
    for run in plan["runs"]:
        new,a,_=done[run["run_id"]]
        old,b,_=bundles[run["control"]]
        assert np.array_equal(a,b) and new["initial"]==old["initial"]
        assert run["coefficients"]==p.FACTORS[run["mode"]]
        for part in ("train","test"):
            assert [(r["index"],r["truth"]) for r in new[part]]==[(r["index"],r["truth"]) for r in old[part]]
    for r in d["rows"]:
        rec,_,_=bundles[r["id"]]
        neural=np.asarray(r["individual"])
        truth=np.asarray([s["truth"] for s in rec["test"]])
        own=np.stack([neural[truth==k,10*i:10*i+10].mean(0) for i,k in enumerate(r["classes"])]).ravel()
        off=np.stack([neural[truth!=k,10*i:10*i+10].mean(0) for i,k in enumerate(r["classes"])]).ravel()
        r["neuron_selectivity"]=[float((a-b)/(a+b)) if a+b else None for a,b in zip(own,off)]
        r["cosine_margin"]=[float(np.mean(np.diag(m)-(np.sum(m,axis=1)-np.diag(m))/2)) for m in r["prototype_cosine"]]
        r["timing"]={part:rec[part+"_seconds"]/len(rec[part]) for part in ("train","test")}
        r["dominant_digit"]=r["classes"][int(np.asarray(r["cm"]).sum(0).argmax())]
        r["plasticity"]={role:{k:float(np.mean([h[role][k] for h in r["history"]])) if k=="delta_mean"
                     else sum(h[role][k] for h in r["history"]) for k in ("delta_mean","increased","decreased")}
                     for role in ("target","other")}
    d["extra"]={}
    for key,fn in {"cv":lambda r:r["cv_neuron"]["macro_f1"],"cos_before":lambda r:r["cosine_margin"][0],
                   "cos_after":lambda r:r["cosine_margin"][1],"train_s":lambda r:r["timing"]["train"],
                   "test_s":lambda r:r["timing"]["test"]}.items():
        d["extra"][key]={m:base.stats([fn(r) for r in d["rows"] if r["mode"]==m]) for m in MODES}
    # Проверка ёмкости по индексам. Резерв используется только как список исключения.
    all_old=set()
    for name,h in feat["previous_registration_hashes"].items():
        m=p.read_json(ROOT/name,h)
        for run in m["runs"]:
            for part in (("train","test") if "rgb" in name else ("train",)):
                all_old.update(run[part+"_indices"])
    all_old.update(i for b in feat["blocks"] for key in ("train","validation","confirmation") for i in b[key]["indices"])
    prev_pilot=p.read_json(ROOT/"technical/svhn-hog-adapted-v1/pilot.json",p.PILOT)
    all_old.update(i for r in prev_pilot["runs"] for k in ("train","test") for i in r[k+"_indices"])
    rgb,labels=load_split("train")
    assert all(0<=i<len(labels) for i in all_old)
    # Не хешируем кадры резерва. Ищем уникальные допустимые кадры и удаляем копии известных нерезервных кадров.
    blocked={p.sha(rgb[i].tobytes()) for i in all_old-hold}
    available=Counter()
    for i,frame in enumerate(rgb):
        if i not in all_old:
            h=p.sha(frame.tobytes())
            if h not in blocked:
                blocked.add(h)
                available[int(labels[i])]+=1
    d["future_pool"]=dict(candidate_counts=[available[k] for k in range(10)],
                          reserved_counts=[sum(b["confirmation"]["labels"].count(k) for b in feat["blocks"]) for k in range(10)])
    assert "brian2" not in sys.modules
    return p.signed(d)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--load",type=Path,help="Уже подписанный JSON для рендера")
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    data=p.read_json(args.load) if args.load else compute()
    p.verify_signed(data)
    if not args.load:
        p.atomic_json(args.out/"analysis.json",data)
    from render import render
    notebook = render(data,args.out)
    with (args.out/"presentation.ipynb").open("x", encoding="utf8") as file:
        json.dump(notebook, file, ensure_ascii=False, indent=1)


if __name__=="__main__":
    main()

