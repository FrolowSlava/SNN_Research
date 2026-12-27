"""Координатор 5×5 на основе run_svhn_training_size. Ядро, хранение и телеметрия HOG-B."""
import argparse
import json
import multiprocessing as mp
import os
import signal
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from uuid import uuid4

from snn_parallel.resources import limit_threads
if __name__ in ("__main__","__mp_main__"):
    limit_threads()

import hog_clean_plan as plan_api
from run_svhn_hog import _compute, initialize, utc
from snn_parallel.contracts import canonical, read_json, require, sha
from snn_parallel.storage import atomic_json, series_lock
from svhn_telemetry import Telemetry


def audit(folder, plan):
    ctx=plan_api.context(plan)
    runs={r["run_id"]:r for r in plan["runs"]}
    if (folder/"context.json").exists():
        require(read_json(folder/"context.json")==ctx,"Контекст")
    if folder.exists():
        require(all(p.name in runs for p in folder.iterdir() if p.is_dir()),"Лишний комплект")
    bundles={}
    for key,run in runs.items():
        bundle=plan_api.checked(folder,run,ctx)
        if bundle:
            bundles[key]=bundle
    confirmed=set()
    journal=folder/"events.jsonl"
    if journal.exists():
        for line in journal.read_bytes().splitlines(keepends=True):
            if line.endswith(b"\n"):
                event=json.loads(line)
                if event["event"]=="verified_on_disk":
                    key=event["run_id"]
                    require(key in bundles and "test" in bundles[key][0] and
                            event["hash"]==bundles[key][0]["record_sha256"],"Подтверждённый результат повреждён")
                    confirmed.add(key)
    for block in {r["block"] for r in runs.values()}:
        records=sorted((b[0] for k,b in bundles.items() if runs[k]["block"]==block),
                       key=lambda r:len(r["train"]))
        for a,b in zip(records,records[1:]):
            n=len(a["train"])
            require(a["history"]==b["history"][:n] and
                    all(dict(x,seconds=0)==dict(y,seconds=0) for x,y in
                        zip(a["train"],b["train"][:n],strict=True)),
                    "Префикс обучения внутри серии различается")
    return bundles,confirmed


def execute(folder,plan,inputs,workers,*,authorization=None,technical_stop=False):
    pilot=plan["protocol"]=="benchmark"
    if pilot:
        registered,rates=plan_api.build(True)
        require(folder==plan_api.TECH/"pilot" and plan==registered and workers==1
                and all(r["run_id"].startswith("tech-") for r in plan["runs"]),"Ограничение пилота")
    else:
        registered,rates=plan_api.prepare()
        require(folder==plan_api.SCIENCE and plan==registered and not technical_stop
                and authorization==sha(plan_api.MANIFEST.read_bytes()),"Нет допуска к запуску")
    require(inputs.keys()==rates.keys() and 1<=workers<=min(6,len(plan["runs"])),"Состав задач")
    session=uuid4().hex
    marker=folder/("stop-"+session)
    ctx=plan_api.context(plan)
    runs={r["run_id"]:r for r in plan["runs"]}
    meter=Telemetry()
    active={}
    errors=[]
    done=set()
    started=set()

    def status(phase):
        atomic_json(folder/"status.json",dict(phase=phase,session=session,pid=os.getpid(),utc=utc(),
          workers=workers,total=len(runs),completed=len(done),trained=len(started),
          remaining=len(runs)-len(done),active=list(active.values()),resources=meter.latest(),
          error=" | ".join(errors)),mutable=True)

    def log(event,**details):
        with (folder/"events.jsonl").open("ab") as f:
            f.write(canonical(dict(event=event,session=session,utc=utc(),**details))+b"\n")
            f.flush()
            os.fsync(f.fileno())

    with series_lock(folder):
        # Незавершённый хвост журнала сохраняется отдельно для разбора.
        journal=folder/"events.jsonl"
        if journal.exists():
            raw=journal.read_bytes()
            if raw and not raw.endswith(b"\n"):
                pos=raw.rfind(b"\n")+1
                atomic_json(folder/f"tail-{session}.json",dict(hex=raw[pos:].hex()))
                with journal.open("r+b") as f:
                    f.truncate(pos)
        before,confirmed=audit(folder,plan)
        started.update(before)
        done.update(k for k,b in before.items() if "test" in b[0])
        if not (folder/"context.json").exists():
            atomic_json(folder/"context.json",ctx)
        queue=[k for k in runs if k not in done]
        previous=signal.signal(signal.SIGINT,lambda *_:marker.touch(exist_ok=True))
        log("start",queue=queue,workers=workers,registration=plan["record_sha256"],authorization=authorization)
        try:
            for k in sorted(done-confirmed):
                log("verified_on_disk",run_id=k,hash=before[k][0]["record_sha256"],recovered=True)
            with meter, ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context("spawn"),
                                            initializer=initialize,initargs=(None,)) as pool:
                while queue or active:
                    ram=meter.latest().get("available_mib")
                    if ram is not None and ram<1024 and not marker.exists():
                        errors.append("Доступная RAM ниже 1 ГиБ")
                        marker.touch(exist_ok=True)
                    while queue and not marker.exists() and len(active)<workers:
                        k=queue.pop(0)
                        active[pool.submit(_compute,folder/k,runs[k],inputs[k],ctx,technical_stop,marker)]=k
                        log("submitted",run_id=k)
                    status("draining" if marker.exists() else "running")
                    if not active:
                        break
                    ready,_=wait(active,timeout=3,return_when=FIRST_COMPLETED)
                    for job in ready:
                        k=active.pop(job)
                        try:
                            result=job.result()
                            bundle=plan_api.checked(folder,runs[k],ctx)
                            require(bundle,"Не сохранено обученное состояние")
                            started.add(k)
                            if result.get("trained_only"):
                                log("interrupted_after_training",run_id=k)
                                marker.touch(exist_ok=True)
                            else:
                                require("test" in bundle[0],"Не сохранена оценка")
                                done.add(k)
                                log("verified_on_disk",run_id=k,hash=bundle[0]["record_sha256"],recovered=False)
                        except Exception as exc:
                            errors.append(f"{k}: {exc}")
                            log("worker_error",run_id=k,error=repr(exc))
                            marker.touch(exist_ok=True)
            require(not errors," | ".join(errors))
            verified,confirmed=audit(folder,plan)
            require(confirmed==done,"Расхождение итоговой сверки")
            summary=meter.summary()
            atomic_json(folder/f"resources-{session}.json",dict(summary=summary,samples=meter.samples))
            phase="complete" if len(done)==len(runs) else "stopped"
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
    folder=plan_api.SCIENCE
    if args.stop:
        state=read_json(folder/"status.json")
        require(state["phase"] in ("running","draining"),"Нет активного запуска")
        (folder/("stop-"+state["session"])).touch(exist_ok=True)
        return
    plan,inputs=plan_api.prepare()
    if args.execute:
        print(execute(folder,plan,inputs,args.workers,authorization=args.authorize))
        return
    bundles,_=audit(folder,plan)
    print("SHA-256",sha(plan_api.MANIFEST.read_bytes()))
    print(json.dumps(dict(total=len(plan["runs"]),trained=list(bundles),
          pending=[r["run_id"] for r in plan["runs"] if r["run_id"] not in bundles or
                   "test" not in bundles[r["run_id"]][0]]),ensure_ascii=False))


if __name__=="__main__":
    main()

