"""Пассивная обработка 3 × 4 результатов. Режим --pilot проверяет только технические данные."""
import argparse
import sys
import numpy as np
from sklearn.model_selection import StratifiedKFold
import analyze_svhn_hog as base
from plasticity_plan import (TECH, SCIENCE, RESULTS, CONTRASTS, controls, load_completed,
                             load_science, prepare, require, read_json, signed, atomic_json)
from run_svhn_plasticity import schedule


def cv(counts, labels, classes):
    """Пять разбиений development по схеме первого этапа. Только вспомогательная метрика."""
    predicted = np.empty_like(labels)
    splitter = StratifiedKFold(5, shuffle=True, random_state=2026)
    for fit, held in splitter.split(counts, labels):
        centers = np.stack([counts[fit][labels[fit] == digit].mean(0) for digit in classes])
        distances = np.linalg.norm(counts[held,None,:] - centers, axis=2)
        predicted[held] = np.asarray(classes)[distances.argmin(1)]
    return base.diag.quality(labels, predicted, classes)


def cosine(weights, centers):
    vectors = weights.reshape(3,10,324).mean(1)
    norm = np.outer(np.linalg.norm(vectors,axis=1), np.linalg.norm(centers,axis=1))
    return np.divide(vectors @ centers.T, norm, out=np.zeros_like(norm), where=norm>0)


def summarize(run, bundle, inputs, pilot):
    row = base.summarize(run,bundle,inputs)
    record, before, after = bundle
    train, labels = inputs["train"]
    validation, truth = inputs["test"]
    classes = np.array(run["classes"])
    centers = np.stack([train[labels==digit].mean(0) for digit in classes])
    row["id"] = run["run_id"]
    row["direct_decoder"] = []
    row["prototype_cosine"] = []
    for weights in (before,after):
        pred = classes[base.drive(weights,validation).argmax(1)]
        row["direct_decoder"].append(base.diag.quality(truth,pred,run["classes"]))
        row["prototype_cosine"].append(cosine(weights,centers).tolist())
    row["direct_f1"] = row["direct_decoder"][1]["macro_f1"]
    neurons = np.array([s["stimulus"]["e_counts"] for s in record["test"]])
    row["individual"] = neurons.tolist()
    row["strict_accuracy"] = row["strict"]/(1-row["ties"]) if row["ties"]<1 else None
    if not pilot:
        row["cv_neuron"] = cv(neurons,truth,run["classes"])
        row["cv_group"] = cv(neurons.reshape(-1,3,10).sum(2),truth,run["classes"])
    for key in ("input","excitatory","inhibitory"):
        row[key] = row["events"]["test"][key]
    for key in ("mean","zero","cap"):
        row["weight_"+key] = row["weights_after"][key]
    previous = before.sum(1)
    history = []
    for label, h in zip(labels,record["history"],strict=True):
        target = np.repeat(classes == label,10)
        sums = np.array(h["sums"])
        changes = (sums-previous)/324
        item = {"digit":int(label), "sums":h["sums"], "zero":h["zero"], "cap":h["saturated"]}
        for name, mask in (("target",target),("other",~target)):
            item[name] = dict(delta_mean=float(changes[mask].mean()),
                              increased=int(np.sum(np.array(h["increased"])[mask])),
                              decreased=int(np.sum(np.array(h["decreased"])[mask])))
        history.append(item)
        previous = sums
    row["history"] = history
    return row


def compare(rows):
    keys = ("macro_f1","accuracy","min_recall","macro_precision","macro_recall","strict",
            "strict_accuracy","ties","silent","dominance","target_share","direct_f1",
            "input","excitatory","inhibitory","weight_mean","weight_zero","weight_cap")
    blocks = sorted({row["block"] for row in rows})
    table = {(row["block"],row["mode"]):row for row in rows}
    require(len(rows)==len(table)==4*len(blocks),"Дубли или пропуски")
    def describe(values):
        stats = base.stats(values) if len(values)>1 and None not in values else {}
        return dict(values=values, **stats)
    comparison = {}
    for key in keys:
        values = {m:[table[i,m][key] for i in blocks] for m in "BDEF"}
        summary = {k:describe(v) for k,v in values.items()}
        for name,coefficients in CONTRASTS.items():
            differences = []
            for group in zip(*values.values()):
                terms = [(v,c) for v,c in zip(group,coefficients) if c]
                differences.append(None if any(v is None for v,c in terms)
                                   else sum(v*c for v,c in terms))
            summary[name] = describe(differences)
        comparison[key] = summary
    return comparison


def analyze(pilot=False):
    plan = read_json(TECH/"pilot.json") if pilot else load_science()
    folder = TECH/"pilot" if pilot else SCIENCE
    inputs = prepare(plan)
    state = schedule(folder,plan,inputs)
    require(not state["pending"] and not state["unlogged"], "Ожидается полная серия")
    done = load_completed(folder,plan)
    rows = [summarize(r,done[r["run_id"]],inputs[r["run_id"]],pilot) for r in plan["runs"]]
    if not pilot:
        for control,bundle in controls():
            key = control["run_id"][:-1]+"D"
            rows.append(summarize(control,bundle,inputs[key],False))
    rows.sort(key=lambda r:r["id"])
    return signed(dict(registration=plan["record_sha256"], pilot=pilot, rows=rows,
                       groups=compare(rows), status=read_json(folder/"status.json")))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    options=parser.add_mutually_exclusive_group(required=True)
    options.add_argument("--pilot",action="store_true")
    options.add_argument("--analyze",action="store_true")
    args=parser.parse_args()
    data=analyze(args.pilot)
    require("brian2" not in sys.modules,"Требуется пассивный режим")
    if args.analyze:
        atomic_json(RESULTS/"analysis.json",data)
    print("Обработано записей",len(data["rows"]))
