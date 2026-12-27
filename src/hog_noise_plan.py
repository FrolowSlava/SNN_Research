"""Регистрация оценки шума SVHN HOG-B. Без симуляций и без переобучения."""
import sys
import numpy as np
import hog_clean_plan as clean
import hog_plan as hog
from plasticity_plan import PILOT
from hog_storage import STATE, inspect_run
from snn_parallel.contracts import read_json, require, sha, signed, verify_signed
from snn_parallel.storage import atomic_json
from svhn_data import ROOT, load_split

ID="svhn-hog-noise-5net-v1"
RESULTS,SCIENCE,TECH=[ROOT/folder/ID for folder in ("results","checkpoints","technical")]
MANIFEST=RESULTS/"manifest.json"
SOURCE="81c26ce26638f43bf52c4df62611156eda6751c2bbcdaf06baff1dc32922827f"
FIELDS_ROOT=2026121801
SIGMAS=(.05,.10,.20,.30)
TYPES=("gaussian","multiplicative")


def code():
    versions=clean.code()
    for module in ("hog_noise_plan","run_svhn_hog_noise","analyze_svhn_hog_noise"):
        versions["files"][module]=sha((ROOT/"src"/(module+".py")).read_bytes())
    return versions


def source(pilot=False):
    if pilot:
        doc=read_json(hog.TECH/"pilot.json",PILOT)
        ctx=hog.context(doc)
        base=hog.TECH/"pilot"
    else:
        doc=read_json(clean.MANIFEST,SOURCE)
        ctx=clean.context(doc)
        base=clean.SCIENCE
        require(read_json(base/"status.json")["phase"]=="complete","Чистая серия не завершена")
    require(read_json(base/"context.json")==ctx,"Контекст источника")
    result={}
    for run in doc["runs"]:
        ident=run["run_id"]
        selected = ident == "tech-b0-B" if pilot else ident.endswith("-40")
        if not selected:
            continue
        bundle=inspect_run(base/ident,run,ctx)
        require(bundle and "test" in bundle[0],"Не хватает чистого результата")
        record=bundle[0]
        path=base/ident/"train"/STATE
        result[ident]=dict(run=run,source=path.relative_to(ROOT).as_posix(),checkpoint=record["checkpoint_sha256"],
            receipt=sha(path.with_name("receipt.json").read_bytes()),historical=record["record_sha256"],
            initial=record["initial"],trained=record["trained"],final=record["final"])
    require(set(result)==({"tech-b0-B"} if pilot else {f"s{k}-40" for k in range(1,6)}),"Выбор сетей B40")
    return result


def make_field(seed,shape):
    return np.random.Generator(np.random.PCG64(seed)).standard_normal(shape,dtype=np.float64)


def pixels(rgb,kind,sigma,z):
    if sigma==0:
        return rgb.copy(),np.zeros_like(rgb,dtype=bool)
    require(kind in TYPES and z.shape==rgb.shape and np.isfinite(z).all(),"Шумовое поле")
    x=rgb.astype(np.float64)/127.5-1.
    raw=x+sigma*z if kind=="gaussian" else x*(1.+sigma*z)
    return (np.clip(raw,-1.,1.)+1.)*127.5,(raw<-1.)|(raw>1.)


def hog_features(images):
    return np.stack([hog.diag.hog_one(im,8) for im in images])


def encode_condition(rgb,z,kind,sigma,baseline):
    p,clipped=pixels(rgb,kind,sigma,z)
    require(np.isfinite(p).all() and p.min()>=0 and p.max()<=255,"Диапазон RGB")
    features=hog_features(p)
    require(features.shape==(len(rgb),324) and np.isfinite(features).all() and features.min()>=0
            and np.all(features.sum(1)>0),"Некорректный HOG")
    norm=hog.diag.l1(features)
    rates=np.ascontiguousarray(3300.*norm)
    require(np.max(abs(rates.sum(1)-3300))<1e-9 and rates.max()*1e-4<1,"Бюджет")
    h=hog.diag.l1(baseline)
    delta=p.astype(np.float64)-rgb
    axes=(1,2,3)
    change=np.column_stack([np.sqrt(np.mean(delta**2,axis=axes)),np.mean(np.abs(delta),axis=axes),
                          clipped.mean(axis=axes),np.abs(norm-h).sum(1)])
    hashes={k:sha(a.tobytes()) for k,a in (("rgb",p),("hog",features),("rates",rates),("distortion",change))}
    return rates,hashes,change


def sources_and_frames(pilot=False):
    sources=source(pilot)
    rgb,labels=load_split("train")
    images={}
    used=set()
    used_hash=set()
    for k,item in sources.items():
        run=item["run"]
        ids=run["test_indices"]
        frames=rgb[ids]
        original=run["test_sha256"]
        require(labels[ids].tolist()==run["test_labels"] and sha(frames.tobytes())==original["rgb"],"RGB и метки")
        hashes={sha(im.tobytes()) for im in frames}
        require(len(set(ids))==len(hashes)==len(frames) and not (used.intersection(ids) or used_hash.intersection(hashes)),
                "Повтор кадров между сетями")
        used.update(ids)
        used_hash.update(hashes)
        images[k]=frames
    require(len(used)==(3 if pilot else 1500),"Уникальные кадры")
    return sources,images


def structure(sources,pilot):
    fields={}
    tasks=[]
    for i,k in enumerate(sources):
        fields[k]=[]
        tasks.append(dict(id=k+"-clean",network=k,kind="clean",sigma=0.,repeat=0))
        for r in range(1,2 if pilot else 4):
            seed=int(np.random.SeedSequence([FIELDS_ROOT,int(pilot),i,r]).generate_state(1,dtype=np.uint64)[0])
            fields[k].append(dict(repeat=r,seed=seed))
            for kind in TYPES:
                for sigma in ((.30,) if pilot else SIGMAS):
                    tasks.append(dict(id=f"{k}-{kind}-{round(sigma*100):02d}-r{r}",network=k,
                                      kind=kind,sigma=sigma,repeat=r))
    tasks.sort(key=lambda t:(t["kind"]!="clean",t["repeat"],t["sigma"],t["kind"],t["network"]))
    require(len({t["id"] for t in tasks})==len(tasks)==(3 if pilot else 125),"Число проходов")
    require(len({f["seed"] for fs in fields.values() for f in fs})==(1 if pilot else 15),"Seed шума")
    return fields,tasks


def build(pilot=False):
    sources,images=sources_and_frames(pilot)
    fields,tasks=structure(sources,pilot)
    baseline={k:hog_features(rgb) for k,rgb in images.items()}
    z={}
    for k,records in fields.items():
        for f in records:
            field=make_field(f["seed"],images[k].shape)
            z[k,f["repeat"]]=field
            f["sha256"]=sha(field.tobytes())
    for task in tasks:
        k=task["network"]
        rates,h,change=encode_condition(images[k],z.get((k,task["repeat"])),task["kind"],task["sigma"],baseline[k])
        if task["sigma"]==0:
            run=sources[k]["run"]
            require(h["rates"]==run["test_sha256"]["rates"] and
                    np.array_equal(rates,hog.encode(images[k],"B",check=True)) and not change.any(),
                    "Чистый HOG не совпадает с зарегистрированным")
        task["input"]=h
    return signed(dict(series=ID,pilot=pilot,source_manifest=PILOT if pilot else SOURCE,code=code(),
        primary="Macro F1",execution_authorized=False,randomness=dict(generator="NumPy PCG64",
        distribution="standard_normal float64",entropy=[FIELDS_ROOT,int(pilot),"network_ordinal_0","repeat_1"]),
        noise_space="svhn_centered",sigmas=[0.,*SIGMAS],distortion_columns=["rgb_rmse","rgb_mae","clip_fraction","hog_l1"],
        sources=sources,fields=fields,tasks=tasks))


def prepare(pilot=False):
    path=TECH/"pilot.json" if pilot else MANIFEST
    plan=read_json(path)
    verify_signed(plan)
    require(plan["series"]==ID and plan["pilot"]==pilot and plan["code"]==code(),"Контекст")
    sources,images=sources_and_frames(pilot)
    require(sources==plan["sources"],"Чистый источник изменился")
    fields,tasks=structure(sources,pilot)
    require(fields=={k:[{a:b for a,b in f.items() if a!="sha256"} for f in v]
                     for k,v in plan["fields"].items()} and
            tasks==[{k:v for k,v in t.items() if k!="input"} for t in plan["tasks"]],"Регистрация проходов")
    if not pilot:
        proof=read_json(TECH/"checks.json")
        verify_signed(proof)
        require(proof["code"]==plan["code"] and proof["equivalent"] and proof["pilot_sha256"]==
                sha((TECH/"pilot.json").read_bytes()),"Нет технической эквивалентности")
    return plan,images


if __name__=="__main__":
    require(sys.argv[1:]==["--register"] and not MANIFEST.exists(),"Регистрация однократная")
    proof=read_json(TECH/"checks.json")
    verify_signed(proof)
    require(proof["code"]==code() and proof["equivalent"] and proof["pilot_sha256"]==
            sha((TECH/"pilot.json").read_bytes()),"Нет допуска пилота")
    plan=build()
    SCIENCE.mkdir(parents=True,exist_ok=True)
    require(not any(SCIENCE.iterdir()),"Каталог занят")
    atomic_json(MANIFEST,plan)
    print(sha(MANIFEST.read_bytes()))

