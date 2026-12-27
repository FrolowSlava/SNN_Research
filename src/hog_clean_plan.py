"""Воспроизводимый план 5×5 для зафиксированной HOG-модели B."""
import random
import sys
from collections import Counter

import numpy as np
import hog_plan as hog
from plasticity_plan import controls
from hog_storage import inspect_run
from snn_parallel.contracts import read_json, require, sha, signed, verify_signed
from snn_parallel.storage import atomic_json
from svhn_data import ROOT, REFERENCE, load_split

ID = "svhn-hog-clean-5x5-v1"
RESULTS, SCIENCE, TECH = [ROOT / d / ID for d in ("results","checkpoints","technical")]
MANIFEST = RESULTS / "manifest.json"
SIZES = (10,20,30,40,50)
DRAW_SEEDS = dict(classes=2026121701,frames=2026121702,model=2026121703)
TEMPLATE = [[0,1,2],[3,4,5],[6,7,8],[9,0,3],[2,5,8]]
DEVELOPMENT = (
    "results/svhn-hog-adapted-v1/manifest.json",
    "results/svhn-hog-plasticity-v1/manifest.json",
    "results/svhn-hog-training-size-v1/manifest.json",
    "technical/svhn-hog-adapted-v1/pilot.json",
    "technical/svhn-hog-plasticity-v1/pilot.json",
    "technical/svhn-hog-training-size-v1/pilot.json",
)


def design():
    rng=random.Random(DRAW_SEEDS["classes"])
    labels=list(range(10))
    rng.shuffle(labels)
    triples=[[labels[k] for k in row] for row in TEMPLATE]
    rng.shuffle(triples)
    for row in triples:
        rng.shuffle(row)
    model=random.Random(DRAW_SEEDS["model"])
    seeds=model.sample(range(1,2**31),5)
    counts=Counter(x for row in triples for x in row)
    require(sorted(counts.values())==[1]*5+[2]*5 and len({tuple(sorted(t)) for t in triples})==5,
            "Покрытие или повтор тройки")
    return list(zip(triples,seeds))


def code():
    result=hog.code()
    for module in ("hog_clean_plan","run_svhn_hog_clean"):
        result["files"][module]=sha((ROOT/"src"/(module+".py")).read_bytes())
    return result


def context(plan):
    verify_signed(plan)
    require(plan["series"]==ID and plan["code"]==code(),"Изменился код или среда")
    return signed(dict(plan_sha256=plan["record_sha256"],protocol=plan["protocol"],code=plan["code"]))


def history(source):
    """Индексы прежних предъявлений сохраняются отдельно для официальных train и test."""
    indices={"train":set(),"test":set()}
    sources=dict(source["previous_registration_hashes"])
    for name in DEVELOPMENT:
        sources[name]=sha((ROOT/name).read_bytes())
    for name,h in sources.items():
        doc=read_json(ROOT/name,h)
        verify_signed(doc)
        for run in doc["runs"]:
            indices["train"].update(run["train_indices"])
            test_split="test" if name.startswith(("technical/svhn/","results/svhn-antonov-clean-")) else "train"
            indices[test_split].update(run["test_indices"])
    for b in source["blocks"]:
        for part in ("train","validation"):
            indices["train"].update(b[part]["indices"])
    return indices,sources


def unique_frames():
    source=hog.source()
    rgb,y=load_split("train")
    prior,sources=history(source)
    old_test,_=load_split("test")
    require(all(0<=i<len(old_test) for i in prior["test"]) and
            all(0<=i<len(rgb) for i in prior["train"]),"Границы прежних индексов")
    digest=lambda image:sha(image.tobytes())
    blocked={digest(rgb[i]) for i in prior["train"]}|{digest(old_test[i]) for i in prior["test"]}
    del old_test
    reserve=[i for b in source["blocks"] for i in b["confirmation"]["indices"]]
    require(len(reserve)==len(set(reserve))==4500,"Резерв")
    reserve_set=set(reserve)
    hold={digest(rgb[i]) for i in reserve}
    require(len(hold)==4500,"Дубликаты резерва")
    pool={"reserve":{k:[] for k in range(10)},"fresh":{k:[] for k in range(10)}}
    seen=set(blocked)
    for i in reserve:
        h=digest(rgb[i])
        if i not in prior["train"] and h not in seen:
            pool["reserve"][int(y[i])].append(i)
            seen.add(h)
    seen.update(hold)
    for i,image in enumerate(rgb):
        if i in reserve_set or i in prior["train"]:
            continue
        h=digest(image)
        if h not in seen:
            pool["fresh"][int(y[i])].append(i)
            seen.add(h)
    return rgb,y,pool,dict(blocked={k:len(v) for k,v in prior.items()},
         pool={k:[len(l) for l in by_digit.values()] for k,by_digit in pool.items()},
         manifests=sources,train_sha256=REFERENCE["train"][-1],history_test_sha256=REFERENCE["test"][-1],
         diagnostic_manifest_sha256=hog.SOURCE)


def encode(rgb,y,ids):
    frames=rgb[ids]
    rates=hog.encode(frames,"B",check=True)
    return (rates,y[ids]),dict(rgb=sha(frames.tobytes()),rates=sha(rates.tobytes()),
                              individual_rgb=[sha(im.tobytes()) for im in frames])


def build(pilot=False):
    if pilot:
        rgb,y=load_split("train")
        old,bundle=controls(True)[0]
        run={k:v for k,v in old.items() if k!="record_sha256"}
        run.update(expected_initial=bundle[0]["initial"],block=0)
        inputs={}
        for part in hog.PARTS:
            inputs[part],hashes=encode(rgb,y,run[part+"_indices"])
            require(all(hashes[k]==run[part+"_sha256"][k] for k in ("rgb","rates")),"Технический вход B")
        return signed(dict(series=ID,protocol="benchmark",code=code(),runs=[signed(run)])),{run["run_id"]:inputs}
    checks=read_json(TECH/"checks.json")
    verify_signed(checks)
    require(checks["resume_equal"] and checks["code"]==code(),"Проверка эквивалентности B")
    rgb,y,pool,isolation=unique_frames()
    rng=random.Random(DRAW_SEEDS["frames"])
    for by_digit in pool.values():
        for frames in by_digit.values():
            rng.shuffle(frames)
    inputs,runs=[],[]
    seen_indices,seen_hashes=set(),set()
    reserve_used=0
    for series,(digits,seed) in enumerate(design(),1):
        a,b=[],[]
        for digit in digits:
            train=pool["fresh"][digit]
            hold=pool["reserve"][digit]
            take=min(100,len(hold))
            require(len(train)>=50+100-take,"Недостаточно изолированных кадров")
            a.append([train.pop() for _ in range(50)])
            b.append([hold.pop() for _ in range(take)]+[train.pop() for _ in range(100-take)])
            rng.shuffle(b[-1])
            reserve_used+=take
        train_ids=[i for group in zip(*a) for i in group]
        test_ids=[i for group in zip(*b) for i in group]
        train,train_hashes=encode(rgb,y,train_ids)
        test,test_hashes=encode(rgb,y,test_ids)
        indices=set(train_ids+test_ids)
        hashes=set(train_hashes["individual_rgb"]+test_hashes["individual_rgb"])
        require(len(indices)==len(hashes)==450 and not (indices&seen_indices or hashes&seen_hashes),"Пересечение")
        seen_indices.update(indices)
        seen_hashes.update(hashes)
        require(train[1].tolist()==digits*50 and test[1].tolist()==digits*100,"Баланс или порядок")
        expected=checks["initial"][str(series)]
        require((digits,seed)==(expected["classes"],expected["seed"]),"Проверка инициализации устарела")
        for size in SIZES:
            k=3*size
            ident=f"s{series}-{size:02d}"
            x,l=train[0][:k],train[1][:k]
            run=signed(dict(run_id=ident,mode="B",block=series,classes=digits,seed=seed,
                 dimension=324,target_hz=3300.,expected_initial=expected["state"],
                 train_indices=train_ids[:k],train_labels=l.tolist(),train_per_class=size,
                 train_sha256=dict(rgb=sha(rgb[train_ids[:k]].tobytes()),rates=sha(x.tobytes()),
                                individual_rgb=train_hashes["individual_rgb"][:k]),
                 train_max_hz=float(x.max()),test_indices=test_ids,test_labels=test[1].tolist(),test_per_class=100,
                 test_sha256=test_hashes,test_max_hz=float(test[0].max()),splits=dict(train="train",test="train")))
            runs.append(run)
            inputs.append((ident,{"train":(x,l),"test":test}))
    require(len(runs)==25 and len(seen_indices)==len(seen_hashes)==2250 and
            sum(len(r["train_indices"]) for r in runs)==2250 and
            sum(len(r["test_indices"]) for r in runs)==7500,"Объём")
    isolation.update(reserve_used=reserve_used,fresh_test=1500-reserve_used,
                     unique_train=750,unique_test=1500,unique_total=2250)
    return signed(dict(series=ID,protocol="validation",code=code(),execution_authorized=False,
        primary="Macro F1",size_levels=list(SIZES),draw_seeds=DRAW_SEEDS,template=TEMPLATE,
        architecture=dict(mode="B",hog="8x8 L1",inputs=324,budget=3300,E=30,I=30,S1=9720,
            dt_ms=.1,stimulus_ms=350,rest_ms=150,lr_target=[1,1],lr_other=[1,-1],
            decoder="first argmax",normalization=False,noise=False,epochs=1),
        isolation=isolation,proof=checks["record_sha256"],runs=runs)),dict(inputs)


def prepare():
    plan,inputs=build()
    require(plan==read_json(MANIFEST),"План отличается от регистрации")
    return plan,inputs


def checked(folder,run,ctx):
    bundle=inspect_run(folder/run["run_id"],run,ctx)
    if bundle:
        require(bundle[0]["initial"]==run["expected_initial"],"Изменились веса, состояние или RNG в начале")
    return bundle


if __name__=="__main__":
    require(sys.argv[1:]==["--register"] and not MANIFEST.exists(),"Регистрация однократная")
    plan,_=build()
    SCIENCE.mkdir(parents=True,exist_ok=True)
    require(not any(SCIENCE.iterdir()),"Каталог занят")
    atomic_json(MANIFEST,plan)
    print(sha(MANIFEST.read_bytes()))

