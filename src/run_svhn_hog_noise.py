"""Координатор оценки SVHN HOG-B. Один независимый проход на задачу."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
import multiprocessing as mp
import os
import signal
from time import perf_counter
from uuid import uuid4

from snn_parallel.resources import limit_threads
if __name__ in ("__main__","__mp_main__"):
    limit_threads()

import numpy as np
import hog_noise_plan as p
from hog_storage import validate_phase
from run_svhn_hog import initialize, utc
from snn_parallel.contracts import canonical, require, read_json, sha, signed, verify_signed
from snn_parallel.simulation import _check_time, _state_digests
from snn_parallel.storage import atomic_json, series_lock
from svhn_engine import _observe, _collect, _metrics
from svhn_telemetry import Telemetry


def run_pass(plan_hash,task,item,field,rgb):
    """Вычисляет ответы из сохранённого состояния. Обучение отсутствует."""
    from snn_parallel import antonov as core
    from hog_model import AdaptedModel, direct, weights

    started=perf_counter()
    run=item["run"]
    checkpoint=p.ROOT/item["source"]
    require(sha(checkpoint.read_bytes())==item["checkpoint"],"Изменён снимок")
    require((core.PRESENT_MS,core.REST_MS,core.DT_MS,core.b2.prefs.codegen.target)==
            (350,150,.1,"numpy"),"Режим симуляции")
    model=AdaptedModel(run["classes"],run["seed"],"B")
    require((len(model.poisson),len(model.e),len(model.i),sum(map(len,model.s1)))==(324,30,30,9720),
            "Архитектура B")
    windows=_observe(model,core)
    require(_state_digests(model)==item["initial"],"Инициализация")
    model.network.restore(core.CHECKPOINT_PHASE,filename=str(checkpoint),restore_random_state=True)
    trained=_state_digests(model)
    require(trained==item["trained"],"Восстановление полного состояния или RNG")
    n=len(run["train_indices"])
    _check_time(model,n)
    before=weights(model)
    z=p.make_field(field["seed"],rgb.shape) if field else None
    if field:
        require(sha(z.tobytes())==field["sha256"],"Шумовое поле")
    rates,hashes,distortion=p.encode_condition(rgb,z,task["kind"],task["sigma"],p.hog_features(rgb))
    require(hashes==task["input"] and _state_digests(model)==trained,"Входы или RNG после кодирования")
    y=np.array(run["test_labels"])
    t=perf_counter()
    evaluated=model.evaluate(rates,y)
    seconds=perf_counter()-t
    _check_time(model,n+len(y))
    rows=_collect(windows,run,"test",rates)
    final=_state_digests(model)
    frozen=all(np.all(s.lr1[:]==0) and np.all(s.lr2[:]==0) for s in model.s1)
    require(frozen and final["weights_sha256"]==trained["weights_sha256"] and
            np.array_equal(before,weights(model)),"Пластичность при оценке")
    for row,hz in zip(rows,rates,strict=True):
        row["drive"]=direct(before,hz)
    metrics=_metrics(model,rows,evaluated)
    if task["kind"]=="clean":
        historic=read_json(checkpoint.parent.parent/"test/result.json")
        verify_signed(historic)
        require(historic["record_sha256"]==item["historical"] and final==item["final"] and
                metrics==historic["metrics"] and
                all(dict(a,seconds=0)==dict(b,seconds=0) for a,b in zip(rows,historic["test"],strict=True)),
                "Чистый проход расходится с историческим")
    result=signed(dict(manifest=plan_hash,task=task,checkpoint=item["checkpoint"],restored=trained,
          final=final,frozen=frozen,field=field,metrics=metrics,test=rows,test_seconds=seconds,
          distortion=distortion.tolist(),worker_seconds=perf_counter()-started))
    validate(result,plan_hash,task,item,field)
    return result


def validate(record,digest,task,item,field):
    verify_signed(record)
    require(record["manifest"]==digest and record["task"]==task and record["field"]==field and
            record["checkpoint"]==item["checkpoint"] and record["restored"]==item["trained"] and
            record["final"]["weights_sha256"]==item["trained"]["weights_sha256"] and record["frozen"],
            "Состояние, условие или квитанция")
    validate_phase(item["run"],record,"test")
    if task["kind"]=="clean":
        require(record["final"]==item["final"],"Историческое чистое состояние")
    d=np.asarray(record["distortion"],dtype="<f8")
    require(d.shape==(len(item["run"]["test_labels"]),4) and
            sha(d.tobytes())==task["input"]["distortion"],"Искажение")


def field_for(plan,task):
    return next((f for f in plan["fields"][task["network"]] if f["repeat"]==task["repeat"]),None)


def audit(folder,plan,*,keep=False):
    """Не запускает Brian2. Проверяет завершённые проходы и журнал."""
    tasks={t["id"]:t for t in plan["tasks"]}
    passes=folder/"passes"
    done={}
    if passes.exists():
        for path in sorted(passes.glob("*.json")):
            key=path.stem
            require(key in tasks,"Лишний ответ")
            task=tasks[key]
            record=read_json(path)
            validate(record,plan["record_sha256"],task,plan["sources"][task["network"]],field_for(plan,task))
            done[key]=record if keep else record["record_sha256"]
    confirmed=set()
    log=folder/"events.jsonl"
    if log.exists():
        for line in log.read_bytes().splitlines(keepends=True):
            if line.endswith(b"\n"):
                event=json.loads(line)
                if event["event"]=="verified_on_disk":
                    key=event["pass_id"]
                    require(key in done and event["result"]==
                            (done[key]["record_sha256"] if keep else done[key]),"Утрачен проверенный ответ")
                    confirmed.add(key)
    return done,confirmed


def _worker(folder,digest,task,item,field,rgb):
    record=run_pass(digest,task,item,field,rgb)
    atomic_json(folder/"passes"/(task["id"]+".json"),record)
    return record["record_sha256"]


def execute(folder,plan,images,workers,*,authorization=None,pilot_stop_after_clean=False):
    pilot=plan["pilot"]
    expected,registered_images=p.prepare(pilot)
    require(plan==expected and images.keys()==registered_images.keys(),"Допуск и состав")
    require(1<=workers<=6,"Число процессов")
    if pilot:
        require(folder==p.TECH/"pilot" and workers==1,"Изоляция пилота")
    else:
        require(folder==p.SCIENCE and authorization==sha(p.MANIFEST.read_bytes()) and not pilot_stop_after_clean,
                "Требуется SHA-256 регистрации")
    tasks={t["id"]:t for t in plan["tasks"]}
    session=uuid4().hex
    marker=folder/("stop-"+session)
    meter=Telemetry()
    active={}
    errors=[]
    done={}

    def log(event,**values):
        with (folder/"events.jsonl").open("ab") as f:
            f.write(canonical(dict(event=event,session=session,utc=utc(),**values))+b"\n")
            f.flush()
            os.fsync(f.fileno())

    def status(phase):
        atomic_json(folder/"status.json",dict(phase=phase,session=session,pid=os.getpid(),utc=utc(),
          workers=workers,total=len(tasks),completed=len(done),remaining=len(tasks)-len(done),
          active=list(active.values()),resources=meter.latest(),error=" | ".join(errors)),mutable=True)

    with series_lock(folder):
        journal=folder/"events.jsonl"
        if journal.exists():
            raw=journal.read_bytes()
            if raw and not raw.endswith(b"\n"):
                pos=raw.rfind(b"\n")+1
                atomic_json(folder/f"tail-{session}.json",dict(hex=raw[pos:].hex()))
                with journal.open("r+b") as f:
                    f.truncate(pos)
        done,confirmed=audit(folder,plan)
        clean={k for k,t in tasks.items() if t["kind"]=="clean"}
        require(clean<=done.keys() or not (done.keys()-clean),"Шум опубликован до сверки чистых проходов")
        queue=[k for k in tasks if k not in done]
        previous=signal.signal(signal.SIGINT,lambda *_:marker.touch(exist_ok=True))
        log("start",queue=queue,workers=workers,registration=plan["record_sha256"],authorization=authorization)
        try:
            for k in sorted(done.keys()-confirmed):
                log("verified_on_disk",pass_id=k,result=done[k],recovered=True)
            with meter,ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context("spawn"),
                                          initializer=initialize,initargs=(None,)) as pool:
                while queue or active:
                    ram=meter.latest().get("available_mib")
                    if ram is not None and ram<1024 and not marker.exists():
                        errors.append("Доступная RAM ниже 1 ГиБ")
                        marker.touch(exist_ok=True)
                    if pilot_stop_after_clean and clean<=done.keys():
                        marker.touch(exist_ok=True)
                    while queue and not marker.exists() and len(active)<workers:
                        k=queue[0]
                        if k not in clean and not clean<=done.keys():
                            break
                        queue.pop(0)
                        task=tasks[k]
                        key=task["network"]
                        job=pool.submit(_worker,folder,plan["record_sha256"],task,plan["sources"][key],
                                        field_for(plan,task),images[key])
                        active[job]=k
                        log("submitted",pass_id=k)
                    status("draining" if marker.exists() else "running")
                    if not active:
                        break
                    ready,_=wait(active,timeout=3,return_when=FIRST_COMPLETED)
                    for job in ready:
                        k=active.pop(job)
                        try:
                            result=job.result()
                            record=read_json(folder/"passes"/(k+".json"))
                            task=tasks[k]
                            validate(record,plan["record_sha256"],task,plan["sources"][task["network"]],field_for(plan,task))
                            require(record["record_sha256"]==result,"Диск отличается от ответа процесса")
                            done[k]=result
                            log("verified_on_disk",pass_id=k,result=result,recovered=False)
                        except Exception as exc:
                            errors.append(f"{k}: {exc}")
                            log("worker_error",pass_id=k,error=repr(exc))
                            marker.touch(exist_ok=True)
            require(not errors," | ".join(errors))
            verified,confirmed=audit(folder,plan)
            require(verified==done and confirmed==done.keys(),"Итоговая сверка")
            summary=meter.summary()
            atomic_json(folder/f"resources-{session}.json",dict(summary=summary,samples=meter.samples))
            phase="complete" if len(done)==len(tasks) else "stopped"
            status(phase)
            log(phase,completed=len(done),elapsed_s=summary["elapsed_s"])
            return phase
        except BaseException as exc:
            errors.append(str(exc))
            status("error")
            log("error",error=repr(exc))
            raise
        finally:
            signal.signal(signal.SIGINT,previous)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group(required=True)
    for option in ("--dry-run","--execute","--stop"):
        modes.add_argument(option,action="store_true")
    parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--authorize")
    args=parser.parse_args()
    if args.stop:
        state=read_json(p.SCIENCE/"status.json")
        require(state["phase"] in ("running","draining"),"Нет активного запуска")
        (p.SCIENCE/("stop-"+state["session"])).touch(exist_ok=True)
        return
    plan,images=p.prepare()
    if args.execute:
        print(execute(p.SCIENCE,plan,images,args.workers,authorization=args.authorize))
        return
    done,_=audit(p.SCIENCE,plan)
    pending=[t for t in plan["tasks"] if t["id"] not in done]
    print("SHA-256",sha(p.MANIFEST.read_bytes()))
    print(json.dumps(dict(total=len(plan["tasks"]),completed=len(done),pending=len(pending),
          clean=sum(t["kind"]=="clean" for t in pending),noise=sum(t["kind"]!="clean" for t in pending),
          images=sum(len(plan["sources"][t["network"]]["run"]["test_indices"]) for t in pending)),
          ensure_ascii=False))


if __name__=="__main__":
    main()

