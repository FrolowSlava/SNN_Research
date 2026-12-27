"""Сравнение трёх новых B200 с историческими B40 после завершения серии."""
import sys
import training_size_plan as p
from plasticity_plan import controls
from run_svhn_training_size import audit
from training_size_diagnostics import summarize_size, paired


def analyze():
    plan,inputs=p.prepare()
    done,confirmed=audit(p.SCIENCE,plan)
    status=p.read_json(p.SCIENCE/"status.json")
    p.require(status["phase"]=="complete" and len(done)==len(confirmed)==3 and
              all("test" in b[0] for b in done.values()),"Ожидается завершение серии")
    historical={r["run_id"]:(r,b) for r,b in controls()}
    rows=[]
    for r in plan["runs"]:
        new=inputs[r["run_id"]]
        old,bundle=historical[r["control"]]
        prior=dict(train=tuple(a[:120] for a in new["train"]),test=new["test"])
        rows.extend([dict(summarize_size(old,bundle,prior,p.BOUNDARIES),size=40),
                     dict(summarize_size(r,done[r["run_id"]],new,p.BOUNDARIES),size=200)])
    p.require("brian2" not in sys.modules,"Ожидался пассивный анализ")
    aggregates=paired(rows)
    new=[r for r in rows if r["size"]==200]
    gates=plan["gates"]
    passed=dict(mean_accuracy=aggregates["accuracy"]["B200"]["mean"]>=gates["mean_accuracy"],
                mean_macro_f1=aggregates["macro_f1"]["B200"]["mean"]>=gates["mean_macro_f1"],
                worst_accuracy=min(r["accuracy"] for r in new)>=gates["worst_accuracy"],
                min_recall=min(r["min_recall"] for r in new)>=gates["min_recall"])
    gate_results=dict(passed=passed, all_numeric=all(passed.values()),
                      max_dominance=max(r["dominance"] for r in new),
                      dominance="Требуется описательная оценка")
    return p.signed(dict(registration=plan["record_sha256"],status=status,rows=rows,
                         groups=aggregates,gates=gates,gate_results=gate_results))


if __name__=="__main__":
    p.require(sys.argv[1:]==["--analyze"] and not (p.RESULTS/"analysis.json").exists(),"Нужен новый выход анализа")
    p.atomic_json(p.RESULTS/"analysis.json",analyze())

