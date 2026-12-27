"""Парный протокол индивидуальной нормализации RGB. Без симуляций и официального test."""
import random
from rgb_plan import context_code, rates, validate_runs
from snn_parallel.contracts import signed
from snn_parallel.storage import atomic_json
from rgb_plan import partition, ROOT
from snn_parallel.contracts import sha, read_json, verify_signed, require
import numpy as np

SERIES = "svhn-rgb-normalized-v1"
RESULTS = ROOT/"results"/SERIES
SCIENCE = ROOT/"checkpoints"/SERIES
TECH = ROOT/"technical"/SERIES
MANIFEST = RESULTS/"manifest.json"
ALPHA = 0.03692872390127953
SEEDS = (12547,22547,32547)
CLASS_SEED = 20261217
CODES = ("control","normalized")


def target(train):
    return float(rates(train,ALPHA).sum(axis=1).mean())


def encode(x, mode, budget):
    """Hz, float64. Сумма 0 даёт нулевой вектор без поправок к знаменателю."""
    require(mode in CODES and np.isfinite(budget) and budget>=0, "Режим или бюджет")
    if mode=="control":
        return rates(x,ALPHA)
    require(x.dtype==np.uint8 and x.shape[1:]==(32,32,3), "RGB")
    p=x.reshape(len(x),3072).astype("<f8")
    s=p.sum(axis=1,keepdims=True)
    return np.divide(budget*p,s,out=np.zeros_like(p),where=s!=0)


def audit(x,hz,mode,budget):
    p=x.reshape(len(x),-1).astype(float)
    s=p.sum(1)
    totals=hz.sum(1)
    good=s>0
    expected=np.where(good,budget,0.) if mode=="normalized" else ALPHA*s/4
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
    # Только train. У старой серой серии test относится к другому файлу.
    x,y,pools,meta=partition()
    keys=("results/svhn-antonov-clean-manifest.json","technical/svhn/pilot01/plan.json",
          "technical/svhn/benchmark01/plan.json","results/svhn-rgb-v1/validation-manifest.json",
          "technical/svhn-rgb-v1/pilot.json","technical/svhn-rgb-v1/bench.json")
    old=set()
    sources={}
    for path in keys:
        src=ROOT/path
        plan=read_json(src)
        verify_signed(plan)
        sources[path]=sha(src.read_bytes())
        parts=["train","test"] if "rgb" in path else ["train"]
        old.update(i for r in plan["runs"] for p in parts for i in r[p+"_indices"])
    # Исключаем и весь пул расчёта старого масштаба, включая точные копии.
    blocked=old.union(map(int,np.concatenate(pools["fit"])))
    hashes={sha(x[i].tobytes()) for i in blocked}
    candidates=np.concatenate(pools["technical"]+pools["val"])
    ids=[int(i) for i in candidates if i not in blocked and sha(x[i].tobytes()) not in hashes]
    require(len(ids)==len(set(ids))==len({sha(x[i].tobytes()) for i in ids}),"Дубликаты RGB")
    return x,y,np.array(ids),dict(train=meta["train_file"],files=sources,
        old_unique=len(old),fit=meta["n_fit"],eligible=len(ids),available=np.bincount(y[ids],minlength=10).tolist())


def build(pilot=False):
    x,y,ids,history=reserve()
    pool=read_json(RESULTS/"pool.json")
    require(pool["pool_sha256"]==sha(ids.astype("<i8").tobytes()) and
            pool["pool_counts"]==history["available"],"Изменён резерв")
    classes=random.Random(CLASS_SEED).sample(range(10),9)
    # Сначала научные выборки. Технический блок забирает только остаток.
    specs=[(i+1,classes[3*i:3*i+3],seed,40,100) for i,seed in enumerate(SEEDS)]
    specs.append((0,random.Random(42547).sample(range(10),3),42547,1,1))
    seen=set()
    runs=[]
    for block,cl,seed,n,m in specs:
        rng=np.random.default_rng(seed)
        draw=[rng.permutation([int(i) for i in ids if y[i]==d and i not in seen])[:n+m] for d in cl]
        require(all(len(z)==n+m for z in draw),"Недостаточно новых кадров")
        ix={"train":np.sort(np.concatenate([z[:n] for z in draw])).astype("<i8"),
            "test":np.sort(np.concatenate([z[n:] for z in draw])).astype("<i8")}
        for arr in ix.values():
            require(not seen.intersection(arr) and len(arr)==len(set(arr)),"Повтор индекса")
            seen.update(arr)
        if pilot!=(block==0):
            continue
        budget=target(x[ix["train"]])
        prefix="tech-normal" if pilot else f"norm-b{block}"
        for level,mode in enumerate(CODES,1):
            r=dict(run_id=prefix+"-"+mode,block=block,level=level,mode=mode,seed=seed,
                   classes=cl,alpha=ALPHA,target_hz=budget,train_per_class=n,test_per_class=m)
            for part,idx in ix.items():
                rgb=x[idx]
                hz=encode(rgb,mode,budget)
                r[part+"_indices"]=idx.tolist()
                r[part+"_labels"]=y[idx].tolist()
                r[part+"_audit"]=audit(rgb,hz,mode,budget)
                r[part+"_sha256"]={k:sha(a.tobytes()) for k,a in
                    dict(indices=idx,labels=y[idx],rgb=rgb,rates=hz).items()}
            runs.append(signed(r))
        require(np.isclose(runs[-2]["train_audit"]["events"],runs[-1]["train_audit"]["events"],
                           rtol=2e-15,atol=0),"Неравные бюджеты обучения, проверьте нулевые кадры")
    validate_runs(runs)
    require(len(seen)==1266 and len(runs)==(2 if pilot else 6),"Объём")
    return signed(dict(series_id=SERIES+("-pilot" if pilot else ""),kind="pilot" if pilot else "paired",
        protocol="benchmark" if pilot else "validation",include_in_scientific_analysis=not pilot,
        registered="2026-12-16",source="SVHN train only; test field = internal validation",noise=None,
        sampling=dict(pool_audit_sha256=sha((RESULTS/"pool.json").read_bytes()),
            pool_sha256=pool["pool_sha256"],policy="Оставлены неиспользованные кадры случайного стратифицированного резерва RGB v1 вне fit для α₀. Новизна по индексу train и SHA-256 RGB для всех предъявлений Антонова, включая технические и диагностику. Пересечение с архивом surrogate gradients разрешено без переноса весов, решений и настроек.",
            limitation="Доли цифр отличны от train. Подходит для равных квот, без существенного сдвига яркости и контраста по проведённой описательной проверке.",
            classes="Random(CLASS_SEED).sample(range(10),9), затем тройки без повторов",
            indices="default_rng(seed), перестановка по цифре, 40 + 100, сортировка внутри этапа",
            pair="Одинаковые начальные состояния, seed, метки, порядок и изображения, независимые сети"),
        encoding=dict(control="alpha*p/4",normalized="target_hz*p/sum(p), zero if sum(p)==0",
                      target="mean of control rate sums on this block's training images only",order="HWC C"),
        metrics=["accuracy","macro_p","macro_r","macro_f1","by_class","cm","ties","silence",
                 "unique_accuracy","strict","target_share_nonzero","dominance","brightness_E",
                 "spikes","weights","group_gap","expected_drive","weight_similarity","training_lead"],
        history=history,class_seed=CLASS_SEED,architecture=read_json(ROOT/"results/svhn-rgb-v1/validation-manifest.json")["architecture"],
        primary="macro_f1, zero_division=0, paired normalized minus control, mean and sample SD over blocks",
        interpretation="Require joint evaluation of accuracy, strict wins, target share, dominance and silence. "
        "No success by correlation or weight retention alone. Chance reference 1/3. No confirmatory inference.",
        training_lead="first group strict E count leader in successive thirds and cumulative counts",
        code=context_code(),extra={f:sha((ROOT/"src"/f).read_bytes()) for f in
                                  ("normalized_plan.py","run_svhn_normalized.py","audit_normalized_pool.py")},runs=runs))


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
