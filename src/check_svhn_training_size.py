"""Один технический B с остановкой и возобновлением через Windows spawn."""
from snn_parallel.resources import limit_threads
limit_threads()
import gc
import sys
import training_size_plan as p
from plasticity_plan import controls
from run_svhn_training_size import audit, execute
from snn_parallel.simulation import _state_digests
from svhn_engine import _observe


def main():
    from hog_model import AdaptedModel
    from snn_parallel import antonov as core
    from training_size_diagnostics import summarize_size
    from check_svhn_plasticity import match
    p.require(not (p.TECH/"checks.json").exists(),"Пилот завершён")
    plan,inputs=p.build(True)
    folder=p.TECH/"pilot"
    if not (p.TECH/"pilot.json").exists():
        p.atomic_json(p.TECH/"pilot.json",plan)
    p.require(p.read_json(p.TECH/"pilot.json")==plan,"Технический план")
    start,_=audit(folder,plan)
    if not start:
        p.require(execute(folder,plan,inputs,1,technical_stop=True)=="stopped","Остановка")
    trained,_=audit(folder,plan)
    run=plan["runs"][0]
    key=run["run_id"]
    p.require(key in trained,"Есть обученный снимок")
    if "test" not in trained[key][0]:
        p.require(execute(folder,plan,inputs,1)=="complete","Продолжение")
    done,confirmed=audit(folder,plan)
    p.require(confirmed=={key} and done[key][0]["restored"],"Результат продолжения")
    match(done[key],controls(True)[0][1])
    summary=summarize_size(run,done[key],inputs[key],())
    initial=[]
    for record,bundle in controls():
        gc.collect()
        model=AdaptedModel(record["classes"],record["seed"],"B")
        _observe(model,core)
        p.require(_state_digests(model)==bundle[0]["initial"],"Веса, состояние или RNG")
        initial.append(record["run_id"])
        del model
    p.atomic_json(p.TECH/"checks.json",p.signed(dict(code=p.code(),resume_equal=True,
        initial_matches=initial,pilot=key,checkpoint=done[key][0]["checkpoint_sha256"],
        prefix=len(summary["trajectory"]),train_seconds=done[key][0]["train_seconds"],
        validation_seconds=done[key][0]["test_seconds"])))


if __name__=="__main__":
    main()

