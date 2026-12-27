"""Только техническая пара 3+3 и проверка воспроизводимости нормализованной сети."""
from run_svhn_normalized import execute, schedule, _compute
from normalized_plan import TECH, build, prepare, encode, atomic_json, require, read_json
from rgb_plan import context
from rgb_storage import load_completed
from check_svhn_rgb import equivalent, audit_model
import numpy as np


def main():
    audit_model()
    plan=build(True)
    require(all(r["train_per_class"]==r["test_per_class"]==1 for r in plan["runs"]),"Только пилот")
    inputs=prepare(plan)
    f=TECH/"pilot"
    replay=TECH/"continuous"
    if not (TECH/"pilot.json").exists():
        atomic_json(TECH/"pilot.json",plan)
    require(read_json(TECH/"pilot.json")==plan,"Изменены условия")
    _,r=plan["runs"]
    k=r["run_id"]
    ctx=context(plan)
    if not (replay/"context.json").exists():
        atomic_json(replay/"context.json",ctx)
    if k not in load_completed(replay,plan):
        _compute(replay/k,r,inputs[k],ctx)
    if not schedule(f,plan,inputs)["trained"]:
        a=execute(f,plan,inputs,2,interrupt_training=True)
        require(a["phase"]=="stopped","Ожидалась остановка")
    if schedule(f,plan,inputs)["pending"]:
        b=execute(f,plan,inputs,2)
        require(b["phase"]=="complete","Продолжение")
    runs=load_completed(f,plan)
    equivalent(load_completed(replay,plan),{k:runs[k]})
    require(len(runs)==2 and all(b[0]["restored"] for b in runs.values()),"Восстановление")
    require(len({b[0]["initial"]["full_state_sha256"] for b in runs.values()})==1 and
            np.array_equal(*[b[1] for b in runs.values()]),"Инициализация")
    rows=[]
    for run in plan["runs"]:
        rid=run["run_id"]
        res,w0,w1=runs[rid]
        row=dict(mode=run["mode"],changed=int((w0!=w1).sum()),frozen=res["trained"]["weights_sha256"]==res["final"]["weights_sha256"])
        for part in ("train","test"):
            obs=res[part]
            hz=encode(inputs[rid][part][0],run["mode"],run["target_hz"])
            expected=.35*hz.sum(1)
            require(np.allclose(expected,[v["expected_input"] for v in obs],rtol=1e-14),"Ожидание")
            actual=sum(v["stimulus"]["input"] for v in obs)
            sd=float(np.sqrt((.35*hz*(1-hz*.0001)).sum()))
            row[part]=dict(expected=float(expected.sum()),actual=actual,
                           z=(actual-float(expected.sum()))/sd,E=sum(v["stimulus"]["excitatory"] for v in obs),
                           I=sum(v["stimulus"]["inhibitory"] for v in obs),elapsed=res[part+"_seconds"])
        rows.append(row)
    result=dict(rows=rows,classes=r["classes"],target=r["target_hz"],restored=True,
                normalized_reproduced=True,initial_equal=True,architecture_checked=True)
    if not (TECH/"checks.json").exists():
        atomic_json(TECH/"checks.json",result)
    require(result==read_json(TECH/"checks.json"),"Результаты пилота различаются")
    print(result)


if __name__=="__main__":
    main()
