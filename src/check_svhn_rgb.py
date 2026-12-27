"""Короткие проверки. Этот модуль никогда не запускает валидационную серию."""
from snn_parallel.resources import limit_threads
limit_threads()
from pathlib import Path
import ast
import shutil
import numpy as np
from rgb_plan import partition, build, prepare, context, TECH, ROOT
from rgb_storage import load_completed
from run_svhn_rgb import _compute, execute
from svhn_telemetry import Telemetry
from snn_parallel.contracts import require, signed, read_json
from snn_parallel.storage import atomic_json, series_lock

def equivalent(a,b):
    require(a.keys()==b.keys(),"Состав задач")
    for key in a:
        x,y=a[key],b[key]
        for field in ("initial","trained","final","trained_ms","final_ms","metrics"):
            require(x[0][field]==y[0][field],field)
        for part in ("train","test"):
            def strip(res):
                return [{k:v for k,v in row.items() if k!="seconds"} for row in res[0][part]]
            require(strip(x)==strip(y),part)
        require(all(np.array_equal(m,n) for m,n in zip(x[1:],y[1:])),"S1")

def audit_model():
    def tree(file,name):
        node=next(n for n in ast.parse((ROOT/file).read_text(encoding="utf-8")).body
                  if isinstance(n,ast.ClassDef) and n.name==name)
        node.name="Model"
        return ast.dump(node)
    a=tree("src/snn_parallel/antonov.py","OriginalAntonovModel")
    b=tree("src/rgb_model.py","RGBModel")
    require(a.count("value=784)")==3 and a.replace("value=784)","value=3072)")==b,"Отличия модели")

def pilot(data):
    audit_model()
    plan=build("pilot",data)
    inputs=prepare(plan,data)
    r,=plan["runs"]
    key=r["run_id"]
    folder=TECH/"pilot"
    replay=TECH/"restore"
    if not (TECH/"pilot.json").exists():
        atomic_json(TECH/"pilot.json",plan)
        atomic_json(folder/"context.json",context(plan))
        with Telemetry() as meter:
            _compute(folder/key,r,inputs[key],context(plan))
        atomic_json(folder/"resources.json",dict(summary=meter.summary(),samples=meter.samples))
    else:
        require(read_json(TECH/"pilot.json")==plan,"План пилота изменён")
    original=load_completed(folder,plan)
    # Копия единственного обученного состояния в отдельном техническом каталоге.
    if not (replay/key/"train").exists():
        shutil.copytree(folder/key/"train",replay/key/"train")
    result=execute(replay,plan,inputs,1)
    restored=load_completed(replay,plan)
    equivalent(original,restored)
    require(result["resumed"]==[key] and restored[key][0]["restored"],"Нет восстановления")
    rec=original[key][0]
    rows=rec["train"]+rec["test"]
    obs=sum(v["stimulus"]["input"] for v in rows)
    exp=sum(v["expected_input"] for v in rows)
    require(abs(obs-exp) < 6*exp**.5,"Несогласованная входная активность")
    check=signed(dict(equivalent=True,model_ast=True,expected=exp,observed=obs,
                      direct_pid=rec["pid"],spawn_pid=restored[key][0]["pid"]))
    atomic_json(TECH/"pilot-check.json",check)
    print("Пилот и восстановление",check,flush=True)

def bench(data):
    plan=build("bench",data)
    inputs=prepare(plan,data)
    atomic_json(TECH/"bench.json",plan)
    summaries={}
    for workers in (1,9):
        folder=TECH/f"bench-{workers}"
        out=execute(folder,plan,inputs,workers,reverse=workers>1)
        require(out["phase"]=="complete" and not out["skipped"],"Неполный бенчмарк")
        records=load_completed(folder,plan)
        if workers==1:
            ref=records
        else:
            equivalent(ref,records)
        require(len(set(r[0]["pid"] for r in records.values()))==workers,"Реальное число workers")
        summary=out["summary"]
        phases=[sum(b[0][p+"_seconds"] for b in records.values())/27 for p in ("train","test")]
        wall=summary["elapsed_s"]
        overhead=max(0,wall-max(t["ended"] for t in out["timings"].values())+
                     min(t["started"] for t in out["timings"].values()))
        estimates=[120*b[0]["train_seconds"]/3+300*b[0]["test_seconds"]/3 for b in records.values()]
        summaries[str(workers)]=dict(summary=summary,wall=wall,images_s=54/wall,
              train_s=phases[0],eval_s=phases[1],overhead=overhead,
              projection_s=overhead+(sum(estimates) if workers==1 else max(estimates)))
        print(workers,"процессов",wall,"с",flush=True)
    atomic_json(TECH/"comparison.json",signed(dict(equivalent=9,results=summaries,
                speedup=summaries["1"]["wall"]/summaries["9"]["wall"])))

if __name__=="__main__":
    with series_lock(TECH):
        ds=partition()
        pilot(ds)
        bench(ds)
