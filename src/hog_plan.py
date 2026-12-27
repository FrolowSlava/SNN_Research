"""Регистрация HOG-SNN v1. Только внутренние разбиения официального train."""
from pathlib import Path
import numpy as np
from snn_parallel.contracts import sha, read_json, require, signed, verify_signed
from snn_parallel.storage import atomic_json
from svhn_data import load_split, ROOT
from rgb_plan import context_code
import svhn_feature_diagnostics as diag
import skimage

ID = "svhn-hog-adapted-v1"
RESULTS, SCIENCE, TECH = [ROOT / d / ID for d in ("results","checkpoints","technical")]
MANIFEST = RESULTS / "manifest.json"
SOURCE = "10f184847bd045556032d1346793fe4c94d4a7823479239b2a9139bd0a26fac4"
BUDGET = 3300.
DIM = dict(A=3072, B=324, C=324)
PARTS = ("train","test")  # test в схеме хранения означает внутреннюю валидацию.


def code():
    c = context_code()
    require(skimage.__version__ == "0.26.0" and
            Path(skimage.__file__).resolve().is_relative_to(Path(diag.HOG_TARGET).resolve()),
            "Требуется исходный отдельный каталог scikit-image 0.26.0")
    c["packages"]["scikit-image"] = skimage.__version__
    for name in ("hog_plan","hog_model","hog_storage","run_svhn_hog","svhn_feature_diagnostics",
                 "contrast_plan","normalized_plan"):
        c["files"][name] = sha((ROOT/"src"/(name+".py")).read_bytes())
    return c


def context(plan):
    verify_signed(plan)
    require(code()==plan["code"],"Изменились компоненты")
    return signed(dict(plan_sha256=plan["record_sha256"],protocol=plan["protocol"],code=plan["code"]))


def encode(images, mode, check=False):
    if mode=="A":
        x = images.astype(float).reshape(len(images),3072)
    else:
        require(mode in ("B","C"), "Вариант")
        x = np.stack([diag.hog_one(im,8) for im in images])
        if check:
            require(np.array_equal(x,diag.feature(images,"HOG 8×8")),"Расхождение HOG")
    require(x.shape==(len(images),DIM[mode]) and np.isfinite(x).all() and
            x.min()>=0 and np.all(x.sum(1)>0),"Нулевой или некорректный вектор")
    rates = np.ascontiguousarray(BUDGET * diag.l1(x))
    require(np.max(abs(rates.sum(1)-BUDGET))<1e-9 and rates.max()*1e-4<1,"Бюджет или вероятность")
    return rates


def source():
    m = read_json(diag.MANIFEST,SOURCE)
    verify_signed(m)
    require(m["code_sha256"]==sha(Path(diag.__file__).read_bytes()),"Код HOG")
    return m


def samples(m, x, y, pilot):
    if pilot:
        # Используем отсутствующую в девяти классах цифру 2 и два других класса.
        excluded={i for b in m["blocks"] for k in ("train","validation","confirmation")
                  for i in b[k]["indices"]}
        require(len(excluded)==10800,"Дубли в исходном плане")
        past=set()
        for name,h in m["previous_registration_hashes"].items():
            for r in read_json(ROOT/name,h)["runs"]:
                for k in (PARTS if "rgb" in name else ("train",)):
                    past.update(r[k+"_indices"])
        excluded.update(past)
        digits=[2,9,5]
        ids=[]
        # Внешние кадры с уникальным содержимым. Резерв не кодируется.
        used={sha(x[i].tobytes()) for i in past}
        for d in digits*2:
            for i in np.flatnonzero(y==d):
                i=int(i)
                if i not in excluded and sha(x[i].tobytes()) not in used:
                    ids.append(i)
                    excluded.add(i)
                    used.add(sha(x[i].tobytes()))
                    break
        require(len(ids)==6,"Пилот")
        yield 0, 42549, digits, (ids[:3],ids[3:])
    else:
        for b in m["blocks"]:
            yield b["block"],b["seed"],b["classes"],(b["train"]["indices"][:120],
                                                      b["validation"]["indices"][:300])


def build(pilot=False):
    m=source()
    x,y=load_split("train")
    runs=[]
    inputs={}
    seen=set()
    for block,seed,digits,partitions in samples(m,x,y,pilot):
        common=dict(block=block,seed=seed,classes=digits,target_hz=BUDGET)
        prepared={"A":{},"B":{}}
        extra={"A":{},"B":{}}
        for part,ids in zip(PARTS,partitions):
            n=len(ids)//3
            rgb,labels=x[ids],y[ids]
            require(labels.tolist()==digits*n,"Порядок цифр")
            for im in rgb:
                h=sha(im.tobytes())
                require(h not in seen,"Повтор RGB")
                seen.add(h)
            common.update({part+"_indices":ids,part+"_labels":labels.tolist(),part+"_per_class":n})
            for rep in prepared:
                rates=encode(rgb,rep,check=True)
                prepared[rep][part]=(rates,labels)
                extra[rep][part+"_sha256"]=dict(rgb=sha(rgb.tobytes()),rates=sha(rates.tobytes()))
                extra[rep][part+"_max_hz"]=float(rates.max())
        for mode,d in DIM.items():
            ident=("tech-" if pilot else "")+f"b{block}-{mode}"
            rep="A" if mode=="A" else "B"
            runs.append(signed(dict(**common,**extra[rep],run_id=ident,mode=mode,dimension=d)))
            inputs[ident]=prepared[rep]
    require(len(seen)==(6 if pilot else 1260),"Число уникальных кадров")
    plan=signed(dict(series=ID,date="2026-12-17",source=SOURCE,train_sha256=m["train_source"],
        protocol="benchmark" if pilot else "validation",include_in_scientific_analysis=not pilot,
        execution_authorized=False,code=code(),runs=runs,epochs=1,primary="paired macro F1, B-A and C-B",
        decoder="first argmax over 3 x 10 E during 350 ms",rest_ms=150,dt_ms=0.1,
        validation="train only, prefixes in registered order",confirmation_used=False,
        hog=dict(m["hog"],pixels_per_cell=[8,8]),budget_hz=BUDGET,normalization=dict(
        mode="C",after="each training rest",target=8.1,gmax=.05,unreachable="saturate positives and flag"),
        centroid="Euclidean nearest train mean on HOG L1, first minimum"))
    return plan,inputs


def load_science():
    plan=read_json(MANIFEST)
    context(plan)
    require(plan["source"]==SOURCE and plan["protocol"]=="validation","Регистрация")
    return plan


def prepare(plan):
    rebuilt,inputs=build(plan["protocol"]=="benchmark")
    require(rebuilt==plan,"Расхождение с регистрацией")
    return inputs


if __name__=="__main__":
    import sys
    require(sys.argv[1:]==["--register"] and not MANIFEST.exists(),"Только однократная регистрация")
    plan,_=build()
    SCIENCE.mkdir(parents=True,exist_ok=True)
    require(not any(SCIENCE.iterdir()),"Каталог занят")
    atomic_json(MANIFEST,plan)
    print(sha(MANIFEST.read_bytes()))
