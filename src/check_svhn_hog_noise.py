"""Минимальный пилот на единственной исторической технической сети."""
from snn_parallel.resources import limit_threads
limit_threads()
import json
import subprocess
import sys
import numpy as np
import hog_noise_plan as p
from run_svhn_hog_noise import execute, audit, run_pass, field_for


def equivalent(a,b):
    keys=("manifest","task","checkpoint","restored","final","frozen","field","metrics","distortion")
    p.require(all(a[k]==b[k] for k in keys),"Условия или ответы зависят от порядка")
    p.require(all(dict(x,seconds=0)==dict(y,seconds=0) for x,y in zip(a["test"],b["test"],strict=True)),
              "Спайки или прогнозы зависят от порядка")


def main():
    from snn_parallel.antonov import noisy_pixels
    p.require(not (p.TECH/"checks.json").exists(),"Пилот завершён")
    path=p.TECH/"pilot.json"
    if not path.exists():
        p.atomic_json(path,p.build(True))
    plan,frames=p.prepare(True)
    key=next(iter(frames))
    rgb=frames[key]
    folder=p.TECH/"pilot"
    if not audit(folder,plan)[0]:
        p.require(execute(folder,plan,frames,1,pilot_stop_after_clean=True)=="stopped","Безопасная остановка")
    before,_=audit(folder,plan)
    if len(before)<len(plan["tasks"]):
        p.require(len(before)==1 and execute(folder,plan,frames,1)=="complete","Продолжение")
    done,confirmed=audit(folder,plan,keep=True)
    p.require(len(done)==len(confirmed)==3,"Пилотные квитанции")
    previous=[json.loads(line) for line in (folder/"events.jsonl").read_text("utf8").splitlines()]
    if not any(e["event"]=="start" and not e["queue"] for e in previous):
        p.require(execute(folder,plan,frames,1)=="complete","Пропуск")
    unchanged,_=audit(folder,plan,keep=True)
    p.require(done==unchanged,"Повторная публикация")
    events=[json.loads(line) for line in (folder/"events.jsonl").read_text("utf8").splitlines()]
    p.require([len(e["queue"]) for e in events if e["event"]=="start"]==[3,2,0],"Очередь")
    for t in reversed(plan["tasks"]):
        f=field_for(plan,t)
        z=p.make_field(f["seed"],rgb.shape) if f else np.zeros(rgb.shape)
        kind="gaussian" if not t["sigma"] else t["kind"]
        new,_=p.pixels(rgb,kind,t["sigma"],z)
        old=noisy_pixels(rgb,kind,t["sigma"],z,noise_space="svhn_centered")
        p.require(np.array_equal(new,old) and new.dtype==(np.float64 if t["sigma"] else rgb.dtype),"Формулы")
        equivalent(done[t["id"]],run_pass(plan["record_sha256"],t,plan["sources"][key],f,rgb))
    hashes=p.sources_and_frames()[0]
    p.require(len(hashes)==5 and set(frames).isdisjoint(hashes),"Научные сети")
    # Исторические технические кадры должны быть отделены и по RGB, и по индексу.
    technical=plan["sources"][key]["run"]
    science={i for item in hashes.values() for i in item["run"]["test_indices"]}
    old_ids=set(technical["train_indices"]+technical["test_indices"])
    p.require(not old_ids&science,"Пересечение научной и технической выборок")
    all_rgb,_=p.load_split("train")
    p.require(not {p.sha(all_rgb[i].tobytes()) for i in old_ids}&
              {p.sha(all_rgb[i].tobytes()) for i in science},"Пересечение RGB")
    subprocess.run([sys.executable,"-B","-X","utf8",str(p.ROOT/"src/analyze_svhn_hog_noise.py"),"--pilot"],check=True)
    checks=p.signed(dict(code=p.code(),equivalent=True,reverse_equal=True,resumed=True,skipped=True,
        frozen=True,rng_restored=True,rng_noise_independent=True,formulas=True,no_overlap=True,
        pilot_sha256=p.sha(path.read_bytes()),test_images=len(rgb),
        verified_checkpoints={k:v["checkpoint"] for k,v in hashes.items()},
        test_seconds={k:v["test_seconds"] for k,v in done.items()},
        worker_seconds={k:v["worker_seconds"] for k,v in done.items()}))
    p.atomic_json(p.TECH/"checks.json",checks)
    print(checks["test_seconds"])


if __name__=="__main__":
    main()

