"""Воспроизводимость HOG-B и возобновление на шести известных технических кадрах."""
from snn_parallel.resources import limit_threads
limit_threads()
import gc
import sys
import hog_clean_plan as p
from plasticity_plan import controls
from run_svhn_hog_clean import audit, execute
from snn_parallel.simulation import _state_digests
from svhn_engine import _observe


def main():
    from hog_model import AdaptedModel
    from snn_parallel import antonov as core
    from check_svhn_plasticity import match
    from analyze_svhn_hog import summarize
    p.require(not (p.TECH/"checks.json").exists(),"Пилот завершён")
    plan,inputs=p.build(True)
    folder=p.TECH/"pilot"
    path=p.TECH/"pilot.json"
    if not path.exists():
        p.atomic_json(path,plan)
    p.require(p.read_json(path)==plan,"Технический план отличается")
    run=plan["runs"][0]
    key=run["run_id"]
    start,_=audit(folder,plan)
    if not start:
        p.require(execute(folder,plan,inputs,1,technical_stop=True)=="stopped","Остановка")
    trained,_=audit(folder,plan)
    if "test" not in trained[key][0]:
        p.require(execute(folder,plan,inputs,1)=="complete","Продолжение")
    done,confirmed=audit(folder,plan)
    p.require(confirmed=={key} and done[key][0]["restored"],"Результат продолжения")
    match(done[key],controls(True)[0][1])
    summary=summarize(run,done[key],inputs[key])
    p.require(len(summary["cm"])==3,"Матрица ошибок")
    # Повторный запуск должен пропустить задачу и сохранить первичную квитанцию.
    before=done[key][0]["record_sha256"]
    p.require(execute(folder,plan,inputs,1)=="complete","Пропуск")
    after,_=audit(folder,plan)
    p.require(after[key][0]["record_sha256"]==before,"Завершённый опыт перезаписан")
    events=[p.read_json(folder/"status.json")["phase"]]
    import json
    journal=[json.loads(line) for line in (folder/"events.jsonl").read_text("utf8").splitlines()]
    p.require([j["queue"] for j in journal if j["event"]=="start"]==[[key],[key],[]],
              "Неверная очередь при возобновлении")
    initial={}
    for i,(digits,seed) in enumerate(p.design(),1):
        states=[]
        for _ in range(2):
            gc.collect()
            model=AdaptedModel(digits,seed,"B")
            _observe(model,core)
            states.append(_state_digests(model))
            del model
        p.require(states[0]==states[1],"Не совпали начальные состояния")
        initial[str(i)]=dict(classes=digits,seed=seed,state=states[0])
    p.atomic_json(p.TECH/"checks.json",p.signed(dict(code=p.code(),resume_equal=True,skip_equal=True,
        initial=initial,pilot=key,checkpoint=done[key][0]["checkpoint_sha256"],status=events[0],
        train_seconds=done[key][0]["train_seconds"],validation_seconds=done[key][0]["test_seconds"])))


if __name__=="__main__":
    main()

