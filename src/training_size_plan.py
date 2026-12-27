"""Регистрация вложенных обучающих выборок B40 и B200."""
import sys
import numpy as np
import hog_plan as hog
import plasticity_plan as history
from hog_storage import inspect_run
from snn_parallel.contracts import read_json, require, sha, signed, verify_signed
from snn_parallel.storage import atomic_json
from svhn_data import ROOT, load_split

ID = "svhn-hog-training-size-v1"
RESULTS, SCIENCE, TECH = [ROOT / folder / ID for folder in ("results","checkpoints","technical")]
MANIFEST = RESULTS / "manifest.json"
BOUNDARIES = (40,80,120,160,200)


def code():
    result = hog.code()
    for module in ("training_size_plan","run_svhn_training_size","training_size_diagnostics"):
        result["files"][module] = sha((ROOT/"src"/(module+".py")).read_bytes())
    return result


def context(plan):
    verify_signed(plan)
    require(plan["series"] == ID and plan["code"] == code(),"Изменился код или среда")
    return signed(dict(plan_sha256=plan["record_sha256"],protocol=plan["protocol"],code=plan["code"]))


def build(pilot=False):
    feature = hog.source()
    rgb, y = load_split("train")
    index = {b["block"]: b for b in feature["blocks"]}
    # Резерв используется только для проверки изоляции исходных RGB.
    reserve = [i for b in feature["blocks"] for i in b["confirmation"]["indices"]]
    hold = {sha(rgb[i].tobytes()) for i in reserve}
    require(len(reserve)==len(set(reserve))==len(hold)==4500,"Резерв")
    used_ids, used_hashes, extra = set(),set(),0
    runs, inputs = [],{}
    for old,bundle in history.controls(pilot):
        b = index.get(old["block"])
        ident = old["run_id"] if pilot else old["run_id"]+"200"
        run = {k:v for k,v in old.items() if k != "record_sha256"}
        run.update(run_id=ident,control=old["run_id"],historical=bundle[0]["record_sha256"],
                   expected_initial=bundle[0]["initial"])
        if not pilot:
            require((b["seed"],b["classes"])==(old["seed"],old["classes"]),"Блок")
            require(b["validation"]["indices"][:300]==old["test_indices"],"Порядок валидации")
            run.update(train_indices=b["train"]["indices"][:600],train_per_class=200)
            require(run["train_indices"][:120]==old["train_indices"],"Порядок B40")
            extra += len(set(run["train_indices"])-set(old["train_indices"]))
        values={}
        for part in hog.PARTS:
            ids = run[part+"_indices"]
            images, labels = rgb[ids], y[ids]
            hashes = {sha(im.tobytes()) for im in images}
            require(len(ids)==len(set(ids))==len(hashes)==3*run[part+"_per_class"],"Разбиение")
            require(not (set(ids)&used_ids or set(ids)&set(reserve) or hashes&used_hashes or hashes&hold),
                    "Пересечение по индексу или RGB")
            used_ids.update(ids); used_hashes.update(hashes)
            require(labels.tolist()==run["classes"]*run[part+"_per_class"],"Метки")
            rates = hog.encode(images,"B")
            n = len(old[part+"_indices"])
            require(old[part+"_sha256"]==dict(rgb=sha(images[:n].tobytes()),rates=sha(rates[:n].tobytes())),
                    "Префикс RGB или HOG отличается от B40")
            run.update({part+"_labels":labels.tolist(),part+"_max_hz":float(rates.max()),
                        part+"_sha256":dict(rgb=sha(images.tobytes()),rates=sha(rates.tobytes()))})
            values[part]=rates,labels
        runs.append(signed(run));inputs[ident]=values
    require((len(used_ids),extra)==((6,0) if pilot else (2700,1440)),"Мощность плана")
    plan=signed(dict(series=ID,protocol="benchmark" if pilot else "validation",code=code(),
              execution_authorized=False, include_in_scientific_analysis=not pilot,
              feature_source=hog.SOURCE,source=history.PILOT if pilot else history.SOURCE,
              counts=dict(unique=len(used_ids),additional=extra,reserve=len(hold)),
              boundaries=list(BOUNDARIES),epochs=1,primary="Macro F1",
              gates=dict(mean_accuracy=.70,mean_macro_f1=.70,worst_accuracy=.60,min_recall=.50,
                         dominance="Описательная проверка без заранее заданного численного порога"),
              validation_rng="Продолжение после обучения, без переустановки seed",
              architecture=dict(mode="B",inputs=324,E=30,I=30,S1=9720,dt_ms=.1,stimulus_ms=350,rest_ms=150,
                target=[1,1],other=[1,-1],normalization=False,decoder="first argmax",
                budget=3300,hog="8x8 L1"),runs=runs))
    return plan,inputs


def prepare():
    plan,inputs=build()
    require(read_json(MANIFEST)==plan,"Расхождение с регистрацией")
    proof=read_json(TECH/"checks.json")
    verify_signed(proof)
    require(proof["code"]==plan["code"] and proof["resume_equal"] and
            proof["initial_matches"]==[r["control"] for r in plan["runs"]],"Нужна техническая проверка")
    return plan,inputs


def checked(folder, run, ctx, old):
    bundle = inspect_run(folder/run["run_id"],run,ctx)
    if bundle:
        row,initial,_ = bundle
        historic,start,_ = old
        require(row["initial"]==historic["initial"]==run["expected_initial"] and
                np.array_equal(initial,start),"Начальные условия")
        n=len(historic["history"])
        require(row["history"][:n]==historic["history"],"Динамика весов префикса B40")
        for a,b in zip(row["train"][:n],historic["train"],strict=True):
            require(dict(a,seconds=0)==dict(b,seconds=0),"Обучающие ответы префикса B40")
    return bundle


if __name__=="__main__":
    require(sys.argv[1:]==["--register"] and not MANIFEST.exists(),"Регистрация однократная")
    plan,_=build()
    proof=read_json(TECH/"checks.json")
    verify_signed(proof)
    require(proof["code"]==plan["code"] and proof["resume_equal"] and
            proof["initial_matches"]==[r["control"] for r in plan["runs"]],"Нужна техническая проверка")
    SCIENCE.mkdir(parents=True,exist_ok=True)
    require(not any(SCIENCE.iterdir()),"Каталог занят")
    atomic_json(MANIFEST,plan)
    print(sha(MANIFEST.read_bytes()))

