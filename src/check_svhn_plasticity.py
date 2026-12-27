"""Изолированная проверка четырёх вариантов на ранее выделенных шести кадрах."""
from snn_parallel.resources import limit_threads
limit_threads()
import ast
import gc
import inspect
import textwrap
import numpy as np
from plasticity_plan import TECH, FACTORS, controls, build, prepare, load_completed, code, context
from run_svhn_plasticity import execute, schedule, _compute
from hog_storage import inspect_run
from snn_parallel.contracts import require, signed, read_json
from snn_parallel.storage import atomic_json
from snn_parallel.simulation import _state_digests
from svhn_engine import _observe


def events():
    """Один pre или post с заданным противоположным следом в t=0, включая клиппинг."""
    from hog_model import AdaptedModel, b2
    tree = ast.parse(textwrap.dedent(inspect.getsource(AdaptedModel.__init__)))
    strings = {n.targets[0].id:n.value.value for n in ast.walk(tree)
               if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name)
               and isinstance(n.value,ast.Constant)}
    results=[]
    for event in ("pre","post"):
        b2.start_scope()
        b2.defaultclock.dt=.1*b2.ms
        pairs=[(m,j,*pair) for m in "BDEF" for j,pair in enumerate(FACTORS[m])]
        pairs.append(("eval",0,0,0))
        n=3*len(pairs)
        source=b2.SpikeGeneratorGroup(n,np.arange(n) if event=="pre" else np.array([],dtype=int),
                                      np.zeros(n if event=="pre" else 0)*b2.ms)
        dest=b2.NeuronGroup(n,"ge : 1",threshold="t == 0*ms" if event=="post" else "False",reset="")
        syn=b2.Synapses(source,dest,strings["eq_s"],on_pre=strings["on_pre"],on_post=strings["on_post"],method="euler")
        syn.connect(j="i")
        start=np.tile([0.,.025,.05],len(pairs))
        syn.w=start
        syn.lr1=np.repeat([p[2] for p in pairs],3)
        syn.lr2=np.repeat([p[3] for p in pairs],3)
        syn.Apre=.0005
        syn.Apost=-.000525
        network=b2.Network(source,dest,syn)
        network.run(.1*b2.ms,namespace={})
        for case,(mode,other,pre,post) in enumerate(pairs):
            ix=slice(case*3,case*3+3)
            change=-.000525*pre if event=="pre" else .0005*post
            expected=np.clip(start[ix]+change,0,.05)
            actual=np.array(syn.w[ix])
            require(np.allclose(actual,expected,rtol=0,atol=1e-15),"Масштаб или границы")
            results.append(dict(event=event,mode=mode,other=other,expected=change,
                                measured=float(actual[1]-.025),weights=actual.tolist()))
    return results


def match(first,second):
    a,b=first[0],second[0]
    for k in ("initial","trained","final","metrics","history","trained_ms","final_ms"):
        require(a[k]==b[k],k)
    for k in (1,2):
        require(np.array_equal(first[k],second[k]),"S1")
    for part in ("train","test"):
        for u,v in zip(a[part],b[part],strict=True):
            require(dict(u,seconds=0)==dict(v,seconds=0),"Расхождение ответов")


def starts():
    from plasticity_model import PlasticityModel
    from snn_parallel import antonov as core
    result=[]
    for run,bundle in controls():
        for variant in "DEF":
            gc.collect()
            model=PlasticityModel(run["classes"],run["seed"],variant)
            _observe(model,core)
            require(_state_digests(model)==bundle[0]["initial"], "Начало и RNG")
            del model
        result.append(run["run_id"])
    return result


def main():
    require(not (TECH/"checks.json").exists(), "Пилот завершён")
    plan=build(True)
    inputs=prepare(plan)
    if not (TECH/"pilot.json").exists():
        atomic_json(TECH/"pilot.json",plan)
    require(read_json(TECH/"pilot.json")==plan,"Изменение плана")
    folder=TECH/"pilot"
    if schedule(folder,plan,inputs)["pending"]:
        execute(folder,plan,inputs,4)
    require(not schedule(folder,plan,inputs)["pending"],"План пилота")
    done=load_completed(folder,plan)
    match(controls(True)[0][1],done["tech-b0-B"])
    print("B equivalent",flush=True)
    run=plan["runs"][-1]
    ctx=context(plan)
    key=run["run_id"]
    path=TECH/"resume"/key
    if not (path/"train").exists():
        require(_compute(path,run,inputs[key],ctx,True)["trained_only"],"Остановка")
    if not (path/"test").exists():
        require(schedule(path.parent,plan,inputs)["resume_test"]==[key],"Очередь")
        require(_compute(path,run,inputs[key],ctx)["restored"],"Восстановление")
    match(done[key],inspect_run(path,run,ctx))
    examples=events()
    matches=starts()
    stats={}
    for name,(record,w,t) in done.items():
        stats[name]=dict(train_s=record["train_seconds"],validation_s=record["test_seconds"],
                         low=float(t.min()),high=float(t.max()),changed=int(np.count_nonzero(t!=w)),
                         increase=sum(sum(h["increased"]) for h in record["history"]),
                         decrease=sum(sum(h["decreased"]) for h in record["history"]))
    result=signed(dict(equivalence=True, resume_equal=True, events=examples, initial_matches=matches,
                       code=code(),pilot=stats,plan=plan["record_sha256"],
                       resources=read_json(folder/"status.json")["summary"]))
    atomic_json(TECH/"checks.json",result)
    print(matches,stats,result["resources"])


if __name__=="__main__":
    main()
