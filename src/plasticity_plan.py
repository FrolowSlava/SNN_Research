"""Парный план пластичности SVHN. Исторический B всегда используется только для чтения."""
import sys
import numpy as np
import hog_plan as old
import hog_storage
from snn_parallel.contracts import read_json, require, sha, signed, verify_signed
from snn_parallel.storage import atomic_json
from svhn_data import ROOT, load_split

SERIES = "svhn-hog-plasticity-v1"
RESULTS, SCIENCE, TECH = [ROOT / folder / SERIES for folder in ("results", "checkpoints", "technical")]
MANIFEST = RESULTS / "manifest.json"
SOURCE = "140a50814f335afbdbb62f63fe5a49696d82d580162577202a436855867cdd84"
PILOT = "f1943f33175d5a3347f195ac5931123a29b06d790d548651034fc11bd3c4e9d3"
# Пара для своей группы, затем пара для двух остальных.
FACTORS = {
    "B": [[1, 1], [1, -1]],
    "D": [[1, 1.5], [1, -1]],
    "E": [[1, 1], [0.5, -0.5]],
    "F": [[1, 1.5], [0.5, -0.5]],
}
CONTRASTS = {"D-B":[-1,1,0,0], "E-B":[-1,0,1,0], "F-B":[-1,0,0,1],
             "F-D":[0,-1,0,1], "F-E":[0,0,-1,1], "F-D-E+B":[1,-1,-1,1]}


def code():
    versions = old.code()
    for module in ("plasticity_plan", "plasticity_model", "run_svhn_plasticity"):
        versions["files"][module] = sha((ROOT / "src" / (module + ".py")).read_bytes())
    return versions


def context(plan):
    verify_signed(plan)
    require(plan["series"] == SERIES and plan["code"] == code(), "Изменились код или среда")
    return signed(dict(plan_sha256=plan["record_sha256"], protocol=plan["protocol"], code=plan["code"]))


def controls(pilot=False):
    path = old.TECH / "pilot.json" if pilot else old.MANIFEST
    source = read_json(path, PILOT if pilot else SOURCE)
    ctx = old.context(source)
    folder = old.TECH / "pilot" if pilot else old.SCIENCE
    require(read_json(folder / "context.json") == ctx, "Контекст B")
    result = []
    for run in source["runs"]:
        if run["mode"] != "B":
            continue
        verify_signed(run)
        bundle = hog_storage.inspect_run(folder / run["run_id"], run, ctx)
        require(bundle and "test" in bundle[0], "Неполный контроль B")
        result.append((run, bundle))
    require(len(result) == (1 if pilot else 3), "Число контролей")
    return result


def build(pilot=False):
    runs, refs = [], []
    for base, (record, before, _) in controls(pilot):
        refs.append(dict(id=base["run_id"], registration=base["record_sha256"],
                         result=record["record_sha256"], initial=record["initial"],
                         initial_matrix=sha(before.tobytes()), checkpoint=record["checkpoint_sha256"]))
        for mode in ("BDEF" if pilot else "DEF"):
            params = {k:v for k,v in base.items() if k != "record_sha256"}
            params.update(run_id=base["run_id"][:-1]+mode, mode=mode, coefficients=FACTORS[mode],
                          expected_initial=record["initial"], control=base["run_id"])
            runs.append(signed(params))
    proof = None
    if not pilot:
        checks = read_json(TECH / "checks.json")
        verify_signed(checks)
        require(checks["code"] == code() and checks["equivalence"] and checks["resume_equal"]
                and len(checks["initial_matches"]) == 3, "Требуется эквивалентность B")
        proof = checks["record_sha256"]
    return signed(dict(series=SERIES, protocol="benchmark" if pilot else "validation",
        execution_authorized=False, include_in_scientific_analysis=not pilot,
        source=PILOT if pilot else SOURCE, code=code(), proof=proof, runs=runs, controls=refs,
        factors=FACTORS, contrasts=CONTRASTS, primary="Macro F1", epochs=1,
        validation="SVHN train, ordered development prefixes of stage 1", normalization=False,
        features="hog_plan.encode B: HOG 8x8, L1, 3300 Hz", decoder="first argmax",
        architecture=dict(inputs=324,E=30,I=30,S1=9720,dt_ms=0.1,stimulus_ms=350,rest_ms=150,
                          bounds=[0,0.05],tau_ms=20,Apre=0.0005,Apost=-0.000525)))


def prepare(plan):
    context(plan)
    require(plan == build(plan["protocol"] == "benchmark"), "Изменение плана")
    rgb, labels = load_split("train")
    cached, inputs = {}, {}
    for run in plan["runs"]:
        key = run["control"]
        if key not in cached:
            cached[key] = {}
            for part in old.PARTS:
                idx = run[part+"_indices"]
                images = rgb[idx]
                rates = old.encode(images, "B")
                require(dict(rgb=sha(images.tobytes()), rates=sha(rates.tobytes())) == run[part+"_sha256"]
                        and labels[idx].tolist() == run[part+"_labels"], "HOG или RGB отличаются от B")
                cached[key][part] = rates, labels[idx]
        inputs[run["run_id"]] = cached[key]
    return inputs


def load_science():
    plan = read_json(MANIFEST)
    require(plan == build(False), "Регистрация не совпала")
    return plan


def load_completed(folder, plan):
    ctx = context(plan)
    if (folder / "context.json").exists():
        require(read_json(folder / "context.json") == ctx, "Изменился контекст")
    expected = {r["run_id"] for r in plan["runs"]}
    require(len(expected)==len(plan["runs"]), "Повтор задачи")
    if folder.exists():
        require(all(p.name in expected for p in folder.iterdir() if p.is_dir()), "Лишняя папка")
    done = {}
    for run in plan["runs"]:
        key = run["run_id"]
        bundle = hog_storage.inspect_run(folder/key, run, ctx)
        if bundle:
            require(bundle[0]["initial"] == run["expected_initial"], "Несовпадение с B")
            if "test" in bundle[0]:
                done[key] = bundle
    return done


if __name__ == "__main__":
    require(sys.argv[1:] == ["--register"] and not MANIFEST.exists(), "Регистрация однократная")
    plan = build()
    prepare(plan)
    SCIENCE.mkdir(parents=True, exist_ok=True)
    require(not any(SCIENCE.iterdir()), "Каталог занят")
    atomic_json(MANIFEST, plan)
    print(sha(MANIFEST.read_bytes()))
