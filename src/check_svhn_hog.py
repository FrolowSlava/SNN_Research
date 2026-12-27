"""Минимальный пилот и повтор C с остановкой в границе train. Только technical."""
from snn_parallel.resources import limit_threads
limit_threads()
from run_svhn_hog import execute, schedule, _compute
from hog_plan import TECH, build, context
from hog_storage import load_completed, inspect_run
from snn_parallel.contracts import require, read_json
from snn_parallel.storage import atomic_json
import numpy as np


def edge_cases():
    from hog_model import normalize
    w=np.zeros((30,324))
    w[1,:161]=.01
    w[2,:162]=.03
    w[3:,:100]=.05
    w[3:,100:]=.001
    out,data=normalize(w)
    require(np.allclose(out.sum(1),[0,8.05]+[8.1]*28) and not out[w==0].any()
            and np.all(out[3:,:100]==.05) and np.allclose(out[3:,100:],3.1/224)
            and [r["feasible"] for r in data[:4]]==[False,False,True,True],"Граничные случаи")
    return data[:4]


def main():
    plan,inputs=build(True)
    folder=TECH/"pilot"
    require(not TECH.exists(),"Пилот уже зарегистрирован")
    atomic_json(TECH/"pilot.json",plan)
    report=execute(folder,plan,inputs,3)
    done=load_completed(folder,plan)
    a,b,c=[done[r["run_id"]] for r in plan["runs"]]
    require(b[0]["initial"]==c[0]["initial"] and np.array_equal(b[1],c[1]),"Начала B и C")
    for record,w,_ in (a,b,c):
        require(all(sum(i["increased"])+sum(i["decreased"])>0 for i in record["history"]),"Пластичность")
        for t,h in enumerate(record["history"]):
            require(sum(h["increased"][10*t:10*t+10])==sum(h["increased"]),"Знак STDP")
    require(schedule(folder,plan,inputs)["pending"]==[],"Пропуск завершённых")
    run=plan["runs"][-1]
    ident=run["run_id"]
    ctx=context(plan)
    d=TECH/"resume"/ident
    require(_compute(d,run,inputs[ident],ctx,True)["trained_only"],"Остановка")
    require(schedule(d.parent,plan,inputs)["resume_test"]==[ident],"Очередь продолжения")
    require(_compute(d,run,inputs[ident],ctx)["restored"],"Восстановление")
    resumed=inspect_run(d,run,ctx)
    for k in ("initial","trained","final","metrics","history"):
        require(c[0][k]==resumed[0][k],k)
    for k in ("train","test"):
        for u,v in zip(c[0][k],resumed[0][k],strict=True):
            require(all(u[t]==v[t] for t in u if t!="seconds"),"Изменились ответы")
    for i in (1,2):
        require(np.array_equal(c[i],resumed[i]),"Веса")
    report.update(edges=edge_cases(),resume_equal=True,bc_equal=True)
    atomic_json(TECH/"checks.json",report)
    print(report["summary"])


if __name__=="__main__":
    main()
