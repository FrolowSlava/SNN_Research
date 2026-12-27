"""RGB SVHN v1. Только train. Ключ test в общем формате означает внутреннюю валидацию."""
import platform
import random
from fractions import Fraction
from importlib.metadata import version
import numpy as np
from snn_parallel.contracts import sha, require, signed, verify_signed, read_json
from snn_parallel.storage import atomic_json
from svhn_data import load_split, REFERENCE
from svhn_series import ROOT

TECH = ROOT / "technical/svhn-rgb-v1"
SCIENCE = ROOT / "checkpoints/svhn-rgb-validation-v1"
RESULTS = ROOT / "results/svhn-rgb-v1"
MANIFEST = RESULTS / "validation-manifest.json"
MN_SUM = 1567298545  # Сумма 60 000 train MNIST без заголовка IDX.
MN_SHA = "741c988805d008ac6e4c904b69001ba184c24b2c540a4ef403f4c71b676cf757"
SEEDS = (12546, 22546, 32546)
FACTORS = (.5, 1., 2.)

def rates(x, alpha):
    require(x.dtype == np.uint8 and x.shape[1:] == (32,32,3) and x.ndim==4, "RGB NHWC")
    return x.reshape(len(x),3072,order="C").astype("<f8") * (alpha / 4)

def partition():
    x,y = load_split("train")
    # Оставляем один представитель каждого точного RGB-дубликата.
    unique = {}
    for i, image in enumerate(x):
        unique.setdefault(sha(image.tobytes()),i)
    ids = np.array(list(unique.values()),dtype="<i8")
    rng = np.random.default_rng(20261216)
    pools = {p:[] for p in ("fit","val","technical")}
    for d in range(10):
        ix = rng.permutation(ids[y[ids]==d])
        for key,z in zip(("technical","val","fit"),(ix[:100],ix[100:400],ix[400:])):
            pools[key].append(z)
    fit = np.concatenate(pools["fit"])
    sums = x.sum(axis=(1,2,3),dtype=np.int64)
    total = int(sums[fit].sum())
    alpha = float(Fraction(MN_SUM*len(fit),60000*total))
    meta = dict(train_file=REFERENCE["train"][3], mnist_train_pixels=MN_SHA,
                mnist_sum=MN_SUM, fit_sum=total, n_fit=len(fit), duplicates=len(x)-len(ids),
                full_train_reference=float(Fraction(MN_SUM*len(x),60000*int(sums.sum()))),
                split_seed=20261216, pools={k:sha(np.concatenate(v).tobytes()) for k,v in pools.items()},
                alpha0=alpha, alpha_hex=alpha.hex())
    return x,y,pools,meta

def build(kind,data):
    x,y,pools,meta=data
    require(kind in ("pilot","bench","validation"),"План")
    science = kind=="validation"
    runs=[]
    if science:
        specs=[(i,j,seed,40,100) for i,seed in enumerate(SEEDS) for j in range(3)]
    elif kind=="pilot":
        specs=[(0,1,12065,3,3)]
    else:
        specs=[(i,i%3,90001+i,1,1) for i in range(9)]
    # В каждом пуле уже есть детерминированная случайная перестановка по цифре.
    for i,j,seed,n,k in specs:
        classes=random.Random(seed).sample(range(10),3)
        alpha=meta["alpha0"]*FACTORS[j]
        name=f"rgb-b{i+1}-a{j+1}" if science else f"tech-{kind}-{i+1:02d}"
        r=dict(run_id=name,block=i+1,level=j+1,seed=seed,classes=classes,alpha=alpha,
               train_per_class=n,test_per_class=k,validation_source="SVHN train")
        for part,count in (("train",n),("test",k)):
            train=part=="train"
            pool=pools[("fit" if train else "val") if science else "technical"]
            start=i*count if science else ((6+2*i if kind=="bench" else 0)+(0 if train else n))
            ix=np.array(sorted(int(z) for d in classes for z in pool[d][start:start+count]),dtype="<i8")
            images=x[ix]
            r[part+"_indices"]=ix.tolist()
            r[part+"_labels"]=y[ix].tolist()
            r[part+"_sha256"]={key:sha(arr.tobytes()) for key,arr in
                         dict(indices=ix,labels=y[ix],rgb=images,rates=rates(images,alpha)).items()}
        runs.append(signed(r))
    plan=signed(dict(series_id="svhn-rgb-"+kind+"-v1",protocol="validation" if science else "benchmark",
        kind=kind,include_in_scientific_analysis=False,source="train only",noise=None,
        input="uint8 NHWC -> C-order HWC -> float64 alpha*p/4 Hz",scale=meta,
        architecture=dict(inputs=3072,E=30,I=30,S1=92160,S2=30,S3=870,dt_ms=.1,stimulus_ms=350,rest_ms=150,
                          backend="numpy",rule="STDP+All-LTD"),
        selection="max mean macro-F1, zero_division=0, exact ties shared, diagnostics do not change rank",
        code=context_code(),runs=runs))
    validate_runs(runs)
    return plan

def validate_runs(runs):
    require(len({r['run_id'] for r in runs})==len(runs),"Дублирование ID")
    for r in runs:
        verify_signed(r)
        require(len(set(r['classes']))==3 and 0<r['alpha']<=1,"Классы или частоты")
        for p in ("train","test"):
            idx=r[p+"_indices"]
            y=r[p+"_labels"]
            n=r[p+"_per_class"]
            require(idx==sorted(set(idx)) and len(idx)==len(y)==3*n and
                    all(y.count(c)==n for c in r["classes"]),"Индексы или баланс")

def prepare(plan, data=None):
    verify_signed(plan)
    if data is None:
        data=partition()
    require(build(plan["kind"],data)==plan,"Не совпали план, данные или среда")
    x,y,_,_=data
    inputs={}
    seen=set()
    for r in plan["runs"]:
        task={}
        for part in ("train","test"):
            idx=r[part+"_indices"]
            task[part]=(x[idx],y[idx])
            if plan["kind"]!="validation" or r["level"]==1:
                for image in x[idx]:
                    h=sha(image.tobytes())
                    require(h not in seen,"Повтор RGB между частями или блоками")
                    seen.add(h)
        inputs[r["run_id"]]=task
    return inputs

def context_code():
    paths=["rgb_plan","rgb_model","rgb_storage","run_svhn_rgb","svhn_data","svhn_engine",
           "svhn_series","svhn_telemetry",*("snn_parallel/"+s for s in
           ("simulation","contracts","antonov","resources","local_monitor","storage"))]
    return dict(python=platform.python_version(),packages={p:version(p) for p in
          ("numpy","brian2","scipy","scikit-learn","Pillow")},
          files={p:sha((ROOT/"src"/(p+".py")).read_bytes()) for p in paths})

def context(plan):
    require(context_code()==plan["code"],"Изменились компоненты")
    return signed(dict(plan_sha256=plan["record_sha256"],protocol=plan["protocol"],code=plan["code"]))

def load_science():
    plan=read_json(MANIFEST)
    verify_signed(plan)
    require(plan["kind"]=="validation" and len(plan["runs"])==9,"Только девять валидационных сетей")
    return plan
