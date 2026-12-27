"""Пассивная кривая качества HOG-B по пяти сериям."""
import argparse
from itertools import combinations
import sys
from analyze_svhn_hog import stats
from analyze_svhn_plasticity import summarize
import hog_clean_plan as p
from run_svhn_hog_clean import audit


def aggregate(rows, sizes):
    by={(r["block"],r["train_per_class"]):r for r in rows}
    blocks=sorted({b for b,_ in by})
    p.require(len(by)==len(rows)==len(blocks)*len(sizes),"Неполная сетка")
    keys=("macro_f1","accuracy","macro_precision","macro_recall","min_recall","ties",
          "silent","strict","strict_accuracy","target_share","dominance","direct_f1",
          "mean_weight","zeros","saturated","excitatory","inhibitory")
    def describe(v):
        return dict(values=v,**(stats(v) if None not in v and len(v)>1 else {}))
    summary={}
    for key in keys:
        v={s:[by[b,s][key] for b in blocks] for s in sizes}
        summary[key]=dict(by_size={str(s):describe(v[s]) for s in sizes},
             paired={f"{b}-{a}":describe([y-x if x is not None and y is not None else None
                       for x,y in zip(v[a],v[b],strict=True)]) for a,b in combinations(sizes,2)})
    return summary


def collect(plan,folder,inputs):
    done,confirmed=audit(folder,plan)
    p.require(len(done)==len(confirmed)==len(plan["runs"]) and
              all("test" in b[0] for b in done.values()),"Ожидается полная серия")
    rows=[]
    for run in plan["runs"]:
        r=run["run_id"]
        bundle=done[r]
        # Оставляем зарегистрированный декодер и исключаем исследовательскую CV.
        metrics=summarize(run,bundle,inputs[r],pilot=True)
        record=bundle[0]
        metrics.update(train_per_class=run["train_per_class"],mean_weight=metrics["weight_mean"],
            zeros=metrics["weight_zero"],saturated=metrics["weight_cap"],
            train_seconds=record["train_seconds"],test_seconds=record["test_seconds"],
            checkpoint_sha256=record["checkpoint_sha256"],run_hash=record["record_sha256"])
        rows.append(metrics)
    return rows,aggregate(rows,sorted({r["train_per_class"] for r in rows}))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--analyze",action="store_true")
    modes.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    folder=p.TECH/"pilot" if args.pilot else p.SCIENCE
    plan,inputs=p.build(True) if args.pilot else p.prepare()
    status=p.read_json(folder/"status.json")
    p.require(status["phase"]=="complete","Координатор ещё не завершил исполнение")
    rows,summary=collect(plan,folder,inputs)
    p.require("brian2" not in sys.modules,"Требуется пассивный анализ")
    if args.analyze:
        p.atomic_json(p.RESULTS/"analysis.json",p.signed(dict(registration=plan["record_sha256"],
            results=rows,summary=summary,status=status,primary="Macro F1")))
    print("Сетей обработано",len(rows))


if __name__=="__main__":
    main()

