"""Пассивная сводка чистой серии SVHN. Вывод в терминал, без симуляций.

В JSON доли и Accuracy лежат в [0, 1], разности *_pp даны в процентных
пунктах. null означает отсутствие наблюдений или неопределённое SD.
"""
import argparse
import ast
import json
from statistics import mean, median, stdev

import numpy as np

from snn_parallel.contracts import require, sha


ARCHIVE = ("SVHN_SNN_Noise_Surrogate + "
           "Antonov_Model_STDP-ALL_LTD_MNIST_IMPORTED_FROM_GOOGLE_COLLAB.ipynb")
ARCHIVE_SHA = "57aae0c71045133263c6916d0a259046918eaf0d5b4bea38ae58e50e6fcfa544"


def describe(values):
    values = list(values)
    return dict(n=len(values), mean=mean(values) if values else None,
                sd=stdev(values) if len(values) > 1 else None,
                median=median(values) if values else None,
                minimum=min(values, default=None), maximum=max(values, default=None))


def _reference(root, runs):
    """Только литерал ячейки 18 архива. Код ячейки не исполняется."""
    raw = (root / "notebooks" / ARCHIVE).read_bytes()
    require(sha(raw) == ARCHIVE_SHA, "Изменён архив MNIST")
    node, = ast.parse("".join(json.loads(raw)["cells"][18]["source"])).body
    require(isinstance(node, ast.Assign) and node.targets[0].id == "FINAL_RESULTS",
            "Нет основной серии MNIST")
    rows = ast.literal_eval(node.value)
    keyed = {(r["series"], r["train_per_class"]): r for r in rows}
    keys = {(r["series"], r["train_per_class"]) for r in runs}
    require(keys == set(keyed) and len(rows) == len(keys) == len(runs) == 25,
            "Неполный план или дубликаты пар серия–объём")
    scores = {}
    for run in runs:
        old = keyed[run["series"], run["train_per_class"]]
        acc = sum(old["correct_by_class"])/300
        require(run["classes"] == old["classes"] and run["seed"] == old["seed"]
                and abs(old["accuracy"]-acc) < 1e-8, "Расхождение с FINAL_RESULTS")
        scores[run["run_id"]] = acc
    return scores


def _weights(a, b):
    def stats(x):
        return dict(mean=float(x.mean()), sd=float(x.std(ddof=1)),
                    minimum=float(x.min()), maximum=float(x.max()),
                    zero=int((x == 0).sum()), at_cap=int((x == .05).sum()))
    return dict(count=int(a.size), before=stats(a), after=stats(b),
                increased=int((b > a).sum()), decreased=int((b < a).sum()),
                mean_absolute_change=float(np.abs(b-a).mean()))


def _activity(rows):
    # В решении участвуют только 350 мс стимула. Паузы исключены.
    stim = [r["stimulus"] for r in rows]
    e = np.array([s["groups"] for s in stim], dtype=np.int64)
    totals = e.sum(axis=0)
    return dict(input=sum(s["input"] for s in stim),
                expected_input=sum(r["expected_input"] for r in rows),
                inhibitory=sum(s["inhibitory"] for s in stim),
                excitatory=int(totals.sum()), group_spikes=totals.tolist(),
                group_hz_per_neuron=(totals/(len(rows)*.35*10)).tolist(),
                group_share=(totals / totals.sum()).tolist() if totals.sum() else [None]*3)


def run_summary(run, result, before, after):
    """Пересчитать матрицу и связанные показатели по отдельным предъявлениям."""
    classes = run["classes"]
    k = run["test_per_class"]
    n = 3*k
    require(result["run_sha256"] == run["record_sha256"]
            and len(result["test"]) == n and len(result["train"]) == 3*run["train_per_class"],
            "Неверная связь результата с планом")
    cm = [[0]*3 for _ in classes]
    ties = silence = 0
    margins = []
    for r, idx, digit in zip(result["test"], run["test_indices"], run["test_labels"], strict=True):
        counts = r["stimulus"]["groups"]
        winner = counts.index(max(counts))
        tie, silent = counts.count(max(counts)) > 1, sum(counts) == 0
        require((r["index"], r["truth"], r["predicted"], r["tie"], r["silent"])
                == (idx, digit, classes[winner], tie, silent), "Неверный ответ или порядок")
        ties += tie
        silence += silent
        cm[classes.index(digit)][winner] += 1
        margins.append(max(counts)-sorted(counts)[-2])
    diag = [cm[j][j] for j in range(3)]
    acc = sum(diag)/n
    recall = [v/k for v in diag]
    measured = dict(cm=cm, accuracy=acc, correct=sum(diag), correct_by_class=diag,
                    recall=recall, ties=ties, silent=silence)
    require(all(sum(row) == k for row in cm) and 0 <= silence <= ties <= n
            and all(result["metrics"][key] == value for key, value in measured.items()),
            "Не совпали показатели теста")
    predicted = list(map(sum, zip(*cm)))
    # Постоянство ответа может возникнуть и из-за первого argmax при ничьих.
    constant = max(predicted) == n
    require(before.shape == after.shape == (30, 784)
            and all(np.all((w >= 0) & (w <= .05)) for w in (before, after)), "Некорректные веса")
    summary = {k: run[k] for k in ("run_id", "series", "train_per_class", "seed", "classes")}
    return dict(**summary, **measured, test_count=n, tie_rate=ties/n, silence_rate=silence/n,
                predicted=predicted, predicted_share=[v/n for v in predicted],
                max_share=max(predicted)/n, constant=constant,
                constant_digit=classes[predicted.index(n)] if constant else None,
                strict_dominance=constant and ties == 0, margin=describe(margins),
                activity={key: _activity(result[key]) for key in ("train", "test")},
                weights=_weights(before, after),
                group_weights=[_weights(a, b) for a, b in zip(np.split(before, 3), np.split(after, 3))])


def _aggregate(rows):
    """По цифрам учитываем только сети, в тройку которых входила цифра."""
    cm = [[0]*10 for _ in range(10)]
    for row in rows:
        for i, t in enumerate(row["classes"]):
            for j, p in enumerate(row["classes"]):
                cm[t][p] += row["cm"][i][j]
    digits = []
    for d in range(10):
        subset = [(r, r["classes"].index(d)) for r in rows if d in r["classes"]]
        seen = sum(cm[d])
        predicted = sum(line[d] for line in cm)
        opportunities = sum(r["test_count"] for r, _ in subset)
        digits.append(dict(digit=d, runs=len(subset), presentations=seen,
                           positions=[sum(i == j for _, i in subset) for j in range(3)],
                           correct=cm[d][d], recall=cm[d][d]/seen if seen else None,
                           predicted=predicted, opportunities=opportunities,
                           predicted_share=predicted/opportunities if opportunities else None,
                           group_spikes=sum(r["activity"]["test"]["group_spikes"][j]
                                            for r, j in subset) if subset else None,
                           constant_runs=sum(r["constant_digit"] == d for r, _ in subset),
                           strict_runs=sum(r["constant_digit"] == d and r["strict_dominance"]
                                           for r, _ in subset)))
    counts = {key: sum(r[key] for r in rows) for key in ("constant", "strict_dominance")}
    rates = {k: v/len(rows) if rows else None for k, v in counts.items()}
    keys = ("accuracy", "max_share", "tie_rate", "silence_rate", "delta_pp")
    summaries = {key: describe(r[key] for r in rows) for key in keys}
    return dict(**summaries, runs=len(rows), dominance_counts=counts, dominance_rates=rates,
                digits=digits, cm_by_digit=cm if rows else None,
                mean_weight_after=describe(r["weights"]["after"]["mean"] for r in rows),
                zero_weight_share=describe(r["weights"]["after"]["zero"]/r["weights"]["count"]
                                           for r in rows))


def summarize(plan, bundles, root):
    """Только результаты закреплённой серии. Пилот и бенчмарк сюда не попадают."""
    require(plan["series_id"] == "svhn-antonov-clean-5x5-v1" and plan["protocol"] == "paper"
            and plan["include_in_scientific_analysis"] and plan["noise"] is None,
            "Нужен научный план чистой серии")
    runs = plan["runs"]
    scores = _reference(root, runs)
    require(len(scores) == 25 and set(bundles) <= set(scores), "Посторонние ID или повторы")
    rows = []
    for run in runs:
        key = run["run_id"]
        if key in bundles:
            row = run_summary(run, *bundles[key])
            row.update(mnist_accuracy=scores[key], delta_pp=100*(row["accuracy"]-scores[key]))
            rows.append(row)
    by_size = {}
    for n in sorted({r["train_per_class"] for r in runs}):
        matched = [r for r in rows if r["train_per_class"] == n]
        group = _aggregate(matched)
        group["mnist_all"] = describe(scores[r["run_id"]] for r in runs if r["train_per_class"] == n)
        group["mnist_matched"] = describe(r["mnist_accuracy"] for r in matched)
        by_size[str(n)] = group
    return dict(series_id=plan["series_id"], complete=len(rows) == 25,
                missing=[k for k in scores if k not in bundles], runs=rows,
                overall=_aggregate(rows), by_size=by_size,
                mnist_all=describe(scores.values()), mnist_archive_sha256=ARCHIVE_SHA)


def render(report):
    def percent(v):
        return "—" if v is None else f"{100*v:.2f}".replace(".", ",")

    lines = [f"Чистый SVHN · проверено {len(report['runs'])}/25",
             "На цифру | Сетей | Accuracy, % | SD, п.п. | Постоянный ответ | Один лидер без ничьих | MNIST, % (5 сетей)"]
    for size, data in report["by_size"].items():
        acc = data["accuracy"]
        counts = data["dominance_counts"]
        constant = counts["constant"] if acc["n"] else "—"
        strict = counts["strict_dominance"] if acc["n"] else "—"
        lines.append(f"{size:>8} | {acc['n']:>5} | {percent(acc['mean']):>11} | "
                     f"{percent(acc['sd']):>8} | {constant!s:>16} | {strict!s:>20} | "
                     f"{percent(data['mnist_all']['mean']):>5}")
    if report["runs"]:
        lines += ["", "Опыт | Цифры | Accuracy, % | Ничьи | Молчание | Число ответов в порядке тройки"]
        for r in report["runs"]:
            lines.append(f"{r['run_id']} | {r['classes']} | {percent(r['accuracy'])} | "
                         f"{r['ties']} | {r['silent']} | {r['predicted']}")
    if not report["complete"]:
        lines.append("Серия не завершена. Отсутствующие оценки обозначены прочерком.")
    lines.append("SD выборочное между сетями. Сравнение с FINAL_RESULTS описательное.")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="весь отчёт в stdout")
    args = parser.parse_args()
    from svhn_series import ROOT, SCIENCE, load_science, load_completed

    plan = load_science()
    report = summarize(plan, load_completed(SCIENCE, plan), ROOT)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False) if args.json else render(report))


if __name__ == "__main__":
    main()
