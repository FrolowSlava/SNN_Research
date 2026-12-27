"""Парный протокол локального контраста RGB. Без симуляций и официального test."""
import random
from scipy.ndimage import gaussian_filter
from normalized_plan import reserve as previous_reserve, target
from rgb_plan import context_code, validate_runs
from snn_parallel.contracts import signed
from snn_parallel.storage import atomic_json
from rgb_plan import ROOT
from snn_parallel.contracts import sha, read_json, verify_signed, require
import numpy as np

SERIES = "svhn-rgb-contrast-v1"
RESULTS = ROOT/"results"/SERIES
SCIENCE = ROOT/"checkpoints"/SERIES
TECH = ROOT/"technical"/SERIES
MANIFEST = RESULTS/"manifest.json"
ALPHA = 0.03692872390127953
SEEDS = (12548,22548,32548)
CLASS_SEED = 20261218
CODES = ("control","normalized")


FILTER = dict(sigma=2., mode="reflect", truncate=4., axes=(1,2))

def features(x, mode):
    require(mode in CODES and x.dtype==np.uint8 and x.ndim==4 and x.shape[1:]==(32,32,3),"RGB или режим")
    p=x.astype("<f8")
    if mode=="normalized":
        blurred=gaussian_filter(p,**FILTER)
        q=np.abs(p-blurred)
        # Для строго постоянного канала математический остаток нулевой.
        q=np.where(np.ptp(p,axis=(1,2),keepdims=True)==0,0.,q)
        p=q
    return p.reshape(len(x),3072)

def encode(x, mode, budget):
    require(np.isfinite(budget) and budget>0,"Бюджет")
    p=features(x,mode)
    total=p.sum(1,keepdims=True)
    return np.divide(budget*p,total,out=np.zeros_like(p),where=total>0)


def audit(x,hz,mode,budget):
    p=features(x,mode)
    s=p.sum(1)
    totals=hz.sum(1)
    good=s>0
    expected=np.where(good,budget,0.)
    require(np.isfinite(hz).all() and hz.min()>=0 and hz.max()*1e-4<=1,"Недопустимая вероятность")
    require(np.allclose(totals,expected,rtol=2e-15,atol=0) and np.all(hz[~good]==0),"Сумма частот")
    require(np.array_equal(hz==0,p==0),"Нарушена маска нулей")
    err=float(np.abs(hz[good]/totals[good,None]-p[good]/s[good,None]).max(initial=0))
    require(err<1e-15,"Нарушены относительные интенсивности")
    return dict(zero_positions=np.flatnonzero(~good).tolist(),lo=float(totals.min()),
        hi=float(totals.max()),mean=float(totals.mean()),sd=float(totals.std(ddof=1)),
        max_hz=float(hz.max()),max_probability=float(hz.max()*1e-4),max_fraction_error=err,
        max_total_error=float(abs(totals-expected).max()),events=float(.35*totals.sum()))


def reserve():
    x,y,reserved,history=previous_reserve()
    blocked=set()
    sources={**history["files"]}
    for path in (*history["files"],
                 "results/svhn-rgb-normalized-v1/manifest.json",
                 "technical/svhn-rgb-normalized-v1/pilot.json"):
        src=ROOT/path
        plan=read_json(src)
        verify_signed(plan)
        sources[path]=sha(src.read_bytes())
        parts=("train","test") if "rgb" in path else ("train",)
        blocked.update(i for r in plan["runs"] for p in parts for i in r[p+"_indices"])
    used={sha(x[i].tobytes()) for i in blocked}
    residual=[int(i) for i in reserved if int(i) not in blocked and sha(x[i].tobytes()) not in used]
    # Единственный представитель каждого нового RGB-хеша, с приоритетом резерва.
    seen=used.copy()
    extra=[]
    seen.update(sha(x[i].tobytes()) for i in residual)
    for i,img in enumerate(x):
        h=sha(img.tobytes())
        if h not in seen:
            extra.append(i)
            seen.add(h)
    return x,y,np.array(residual),np.array(extra),dict(train=history["train"],files=sources,
        excluded=len(blocked),reserve=len(residual),extra=len(extra),
        reserve_counts=np.bincount(y[residual],minlength=10).tolist())


def build(pilot=False):
    x,y,ids,extra,history=reserve()
    classes=random.Random(CLASS_SEED).sample(range(10),9)
    # Сначала научные выборки. Технический блок забирает только остаток.
    specs=[(i+1,classes[3*i:3*i+3],seed,40,100) for i,seed in enumerate(SEEDS)]
    specs.append((0,random.Random(42548).sample(range(10),3),42547,1,1))
    seen=set()
    runs=[]
    expanded=[]
    for block,cl,seed,n,m in specs:
        rng=np.random.default_rng(seed)
        draw=[]
        for digit in cl:
            base=rng.permutation([int(i) for i in ids[y[ids]==digit] if i not in seen]).astype("<i8")
            need=max(0,n+m-len(base))
            if need:
                spare=rng.permutation([int(i) for i in extra[y[extra]==digit] if i not in seen])[:need]
                expanded.extend(map(int,spare))
                base=np.r_[base,spare]
            draw.append(base[:n+m])
        require(all(len(z)==n+m for z in draw),"Недостаточно новых кадров")
        ix={"train":np.sort(np.concatenate([z[:n] for z in draw])).astype("<i8"),
            "test":np.sort(np.concatenate([z[n:] for z in draw])).astype("<i8")}
        for arr in ix.values():
            require(not seen.intersection(arr) and len(arr)==len(set(arr)),"Повтор индекса")
            seen.update(arr)
        if pilot!=(block==0):
            continue
        budget=target(x[ix["train"]])
        prefix="tech-contrast" if pilot else f"contrast-b{block}"
        for level,mode in enumerate(CODES,1):
            r=dict(run_id=prefix+"-"+mode,block=block,level=level,mode=mode,seed=seed,
                   classes=cl,alpha=ALPHA,target_hz=budget,train_per_class=n,test_per_class=m)
            for part,idx in ix.items():
                rgb=x[idx]
                hz=encode(rgb,mode,budget)
                r[part+"_indices"]=idx.tolist()
                r[part+"_labels"]=y[idx].tolist()
                r[part+"_audit"]=audit(rgb,hz,mode,budget)
                require(max(hz.sum(1))<=3072*63.75*ALPHA,"Вход превышает предел формата RGB")
                r[part+"_sha256"]={k:sha(a.tobytes()) for k,a in
                    dict(indices=idx,labels=y[idx],rgb=rgb,rates=hz).items()}
            runs.append(signed(r))
        require(np.isclose(runs[-2]["train_audit"]["events"],runs[-1]["train_audit"]["events"],
                           rtol=2e-15,atol=0),"Неравные бюджеты обучения, проверьте нулевые кадры")
    history["expanded_count"]=len(expanded)
    validate_runs(runs)
    require(len(seen)==1266 and len(runs)==(2 if pilot else 6),"Объём")
    return signed(dict(series_id=SERIES+("-pilot" if pilot else ""),kind="pilot" if pilot else "paired",
        protocol="benchmark" if pilot else "validation",include_in_scientific_analysis=not pilot,
        registered="2026-12-16",source="SVHN train only; test field = internal validation",noise=None,
        sampling=dict(policy="Приоритет остатка резерва, добор из train отдельно по цифрам. Исключения по индексу и SHA-256 RGB.",
            order="Индексы по возрастанию. Одинаковые классы, seed и кадры внутри пары."),
        encoding=dict(control="target*p/sum(p)",normalized="target*abs(p-G(p))/sum(abs(p-G(p)))",
                      target="mean sum of alpha1*p/4 on paired training RGB only",filter=dict(sigma=2,mode="reflect",truncate=4,axes=["height","width"]),order="HWC C"),
        metrics=["accuracy","macro_p","macro_r","macro_f1","by_class","cm","ties","silence",
                 "unique_accuracy","strict","target_share_nonzero","dominance","brightness_E",
                 "spikes","weights","group_gap","expected_drive","weight_similarity","training_lead"],
        history=history,class_seed=CLASS_SEED,architecture=read_json(ROOT/"results/svhn-rgb-v1/validation-manifest.json")["architecture"],
        primary="macro_f1, zero_division=0, paired contrast minus normalized RGB, mean and sample SD over blocks",
        interpretation="Require joint evaluation of accuracy, strict wins, target share, dominance and silence. "
        "No success by correlation or weight retention alone. Chance reference 1/3. No confirmatory inference.",
        training_lead="first group strict E count leader in successive thirds and cumulative counts",
        code=context_code(),extra={f:sha((ROOT/"src"/f).read_bytes()) for f in
                                  ("contrast_plan.py","run_svhn_contrast.py","normalized_plan.py","run_svhn_normalized.py")},runs=runs))


def load_science():
    plan=read_json(MANIFEST)
    verify_signed(plan)
    require(plan["kind"]=="paired" and len(plan["runs"])==6,"Ожидалось шесть сетей")
    return plan


def prepare(plan):
    verify_signed(plan)
    require(plan==build(plan["kind"]=="pilot"),"Изменились регистрация, среда, код или данные")
    from svhn_data import load_split
    x,y=load_split("train")
    return {r["run_id"]:{p:(x[r[p+"_indices"]],y[r[p+"_indices"]]) for p in ("train","test")}
            for r in plan["runs"]}


if __name__=="__main__":
    require(not MANIFEST.exists(),"Регистрация уже существует")
    plan=build()
    SCIENCE.mkdir(parents=True,exist_ok=True)
    atomic_json(MANIFEST,plan)
    print(sha(MANIFEST.read_bytes()))
