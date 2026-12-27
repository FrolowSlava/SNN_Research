"""Двухуровневый анализ проверенных JSON по разделу 8 протокола MNIST.

Данные поступают от пассивного чтения. Зависимостей от симулятора,
координатора и среды исполнения блокнотов здесь нет.
"""

from collections import defaultdict
from math import fsum, nan
from statistics import mean, stdev


METRICS = ("accuracy_pct", "drop_pp", "ties_pct", "silence_pct")
NAMES = {"clean": "Контроль", "gaussian": "Гауссовский", "multiplicative": "Мультипликативный"}


def _stats(values):
    numbers = list(values)
    return {
        "n": len(numbers),
        "mean": mean(numbers) if numbers else None,
        "sd": stdev(numbers) if len(numbers) > 1 else None,
    }


def _point(kind, sigma, rows, *, between=False):
    """По полям берём значения, между сетями — средние каждой сети."""
    def value(x):
        return x["mean"] if between else x

    summary = {"noise_type": kind, "sigma": sigma}
    for metric in METRICS:
        values = [value(r[metric]) for r in rows]
        # При недостающем контроле вычислить парное снижение нельзя.
        summary[metric] = _stats([] if None in values else values)
    summary["recall_pct"] = {
        digit: _stats(value(r["recall_pct"][digit]) for r in rows if digit in r["recall_pct"])
        for digit in map(str, range(10))
        if between or any(digit in r["recall_pct"] for r in rows)
    }
    return summary


def _paired_noise(groups, expected):
    """Сравнение Accuracy на общем поле при совпадающих σ и номере повтора."""
    pairs = []
    for (kind, sigma), repeats in expected.items():
        if kind != "gaussian":
            continue
        by_kind = [{p["noise_repeat"]: p["accuracy_pct"] for p in groups[(noise, sigma)]}
                   for noise in ("gaussian", "multiplicative")]
        gaussian, multiplicative = by_kind
        if gaussian.keys() == multiplicative.keys() == set(repeats):
            deltas = [gaussian[r] - multiplicative[r] for r in repeats]
            pairs.append({"sigma": sigma, "noise_repeats": repeats, "differences_pp": deltas,
                          "gaussian_minus_multiplicative_pp": _stats(deltas)})
    return pairs


def _run_summary(run, conditions, records):
    missing, passes = [], []
    expected = defaultdict(list)
    groups = defaultdict(list)
    train_seconds = None
    classes = run["classes"]
    for key, cond in zip(run["condition_keys"], conditions, strict=True):
        group = cond["noise_type"], cond["sigma"]
        expected[group].append(cond["noise_repeat"])
        if key not in records:
            missing.append(key)
            continue
        record = records[key]
        if (record["run_id"] != run["run_id"] or list(record["classes"]) != classes
                or any(record[k] != v for k, v in cond.items())):
            raise ValueError(f"Условие расходится с манифестом {key}")
        if train_seconds is not None and record["train_seconds"] != train_seconds:
            raise ValueError(f"Разные времена одного обучения в проходах сети №{run['run_id']}")
        train_seconds = record["train_seconds"]
        metrics = record["metrics"]
        cm = metrics["cm"]
        row = {
            **cond, "cm": cm,
            "correct": metrics["correct"], "incorrect": metrics["incorrect"],
            "test_seconds": metrics["test_seconds"],
            "accuracy_pct": 100 * metrics["correct"] / sum(map(sum, cm)),
            "ties_pct": metrics["ties_pct"], "silence_pct": metrics["silence_pct"],
            "recall_pct": {str(d): 100 * cm[i][i] / sum(cm[i]) for i, d in enumerate(classes)},
        }
        passes.append(row)
        groups[group].append(row)

    clean = next((p["accuracy_pct"] for p in passes if p["noise_type"] == "clean"), None)
    for row in passes:
        row["drop_pp"] = clean - row["accuracy_pct"] if clean is not None else None
    # Не подставлять в среднее по полям 1–2 результата вместо 3.
    points = [_point(*group, groups[group]) for group, repeats in expected.items()
              if len(groups[group]) == len(repeats)]
    return {
        "run_id": run["run_id"], "classes": classes, "complete": not missing,
        "train_seconds": train_seconds,
        "test_seconds": fsum(p["test_seconds"] for p in passes) if passes else None,
        "passes": passes, "missing_keys": missing, "points": points,
        "paired_noise": _paired_noise(groups, expected),
    }


def _aggregate(runs, run_ids):
    selected = [runs[i] for i in run_ids]
    if not all(run["complete"] for run in selected):
        return None
    # Все группы упорядочены conditions_per_run, включая общий чистый контроль.
    return [
        _point(rows[0]["noise_type"], rows[0]["sigma"], rows, between=True)
        for rows in zip(*(run["points"] for run in selected), strict=True)
    ]


def summarize(manifest, records, *, states=None):
    """Сводка с явными пропусками и равными весами сетей по полным группам."""
    keys = [key for run in manifest["runs"] for key in run["condition_keys"]]
    if len(set(keys)) != len(keys) or records.keys() - set(keys):
        raise ValueError("Повторные или посторонние ключи условий.")
    runs = {run["run_id"]: _run_summary(run, manifest["conditions_per_run"], records)
            for run in manifest["runs"]}
    if states is not None:
        for i, metadata in states.items():
            runs[i]["train_seconds"] = metadata["train_seconds"]
    plan = manifest["analysis"]
    all_runs = _aggregate(runs, plan["aggregate_run_ids"])
    new_runs = _aggregate(runs, plan["sensitivity_run_ids"])
    differences = None
    if all_runs and new_runs:
        differences = [
            {"noise_type": a["noise_type"], "sigma": a["sigma"],
             "accuracy_pp": a["accuracy_pct"]["mean"] - b["accuracy_pct"]["mean"],
             "drop_pp": a["drop_pp"]["mean"] - b["drop_pp"]["mean"]}
            for a, b in zip(all_runs, new_runs, strict=True)
        ]
    return {
        "series_id": manifest["series_id"], "complete": len(records) == len(keys),
        "new_training_metadata_ids": sorted(states) if states is not None else None,
        "completed_passes": len(records), "expected_passes": len(keys),
        "completed_runs": sum(r["complete"] for r in runs.values()),
        "pending_test_presentations": (len(keys) - len(records)) * manifest["totals"]["test_examples_per_run"],
        "sigmas": manifest["testing"]["sigmas"], "runs": list(runs.values()),
        "between_runs": all_runs, "without_first": new_runs, "all_minus_without_first": differences,
    }


def _number(x):
    return "—" if x is None else f"{x:.2f}"


def _pair(stat):
    if not stat["n"]:
        return "—"
    return f"{_number(stat['mean'])} ± {_number(stat['sd'])}"


def _label(point):
    return f"{NAMES[point['noise_type']]:17} {point['sigma']:.2f}"


def _table(title, points, details):
    lines = [title, "Вид шума              σ       Accuracy       Снижение          Ничьи       Молчание"]
    for p in points:
        lines.append(_label(p) + "".join(f"{_pair(p[k]):>15}" for k in METRICS))
    if details:
        lines.append("Полнота по цифре, % ± SD в п.п. (n)")
        for p in points:
            cells = [f"{d} = {_pair(s)} ({s['n']})" for d, s in p["recall_pct"].items()]
            lines.append(_label(p) + "  " + "   ".join(cells))
    return lines


def render_text(report, *, details=False):
    """Русскоязычные таблицы для терминала или вывода в Jupyter."""
    status = "полная" if report["complete"] else "неполная"
    lines = [
        f"{report['series_id']} · серия {status}",
        f"Завершено сетей {report['completed_runs']}/{len(report['runs'])}, "
        f"проходов {report['completed_passes']}/{report['expected_passes']}. "
        f"Осталось тестовых предъявлений {report['pending_test_presentations']}.",
        "Средние ± выборочное SD. Accuracy, ничьи и молчание в %, снижение и SD в п.п.",
        "Прочерк означает отсутствие оценки. У единственного контроля нет SD по полям.",
        "Чистая Accuracy минус зашумлённая даёт парное снижение. Отрицательные значения означают рост.",
    ]
    if not report["complete"] and not details:
        lines.append("Список отсутствующих ключей доступен с --details или --json.")
    if report["new_training_metadata_ids"] is not None:
        ids = report["new_training_metadata_ids"]
        lines.append(f"Метаданные новых обучений {len(ids)}/4. Двоичные состояния не проверялись.")
    for run in report["runs"]:
        passes, missing = run["passes"], run["missing_keys"]
        lines.append(f"\nСеть №{run['run_id']} {run['classes']} · проходов {len(passes)}/{len(passes)+len(missing)}")
        if missing:
            lines.append(f"Отсутствует результатов {len(missing)}. Неполные группы полей не усреднялись.")
            if details:
                lines.extend(missing)
        if not passes:
            if run["train_seconds"] is not None:
                lines.append(f"Сохранены метаданные обучения, {_number(run['train_seconds'])} с.")
            continue
        lines.append(f"Обучение {_number(run['train_seconds'])} с, сумма времени сохранённых тестов "
                     f"{_number(run['test_seconds'])} с.")
        if run["points"]:
            lines.extend(_table("Внутри сети · разброс по полям", run["points"], details))
        if details:
            if run["paired_noise"]:
                lines.append("Парная разность Accuracy на общих полях, гауссовский минус мультипликативный, п.п.")
                for pair in run["paired_noise"]:
                    values = "  ".join(f"R{r}={delta:.2f}" for r, delta in
                                       zip(pair["noise_repeats"], pair["differences_pp"], strict=True))
                    lines.append(f"σ {pair['sigma']:.2f}  {values}  "
                                 f"Среднее ± SD  {_pair(pair['gaussian_minus_multiplicative_pp'])}")
            lines.append("Матрицы в порядке указанных классов. Строки — истина, столбцы — ответ.")
            for p in passes:
                recall = "  ".join(f"{d}={v:.2f}%" for d, v in p["recall_pct"].items())
                lines.append(
                    f"{_label(p)} R{p['noise_repeat']}  верно {p['correct']}, ошибок {p['incorrect']}, "
                    f"{p['accuracy_pct']:.2f}%, снижение {_number(p['drop_pp'])} п.п., "
                    f"ничьи {p['ties_pct']:.2f}%, молчание {p['silence_pct']:.2f}%, "
                    f"{p['test_seconds']:.2f} с\n  {recall}   {p['cm']}"
                )
    a, b = report["between_runs"], report["without_first"]
    if a:
        lines.extend(_table("\nМежду сетями №1–5 · равные веса", a, details))
    else:
        lines.append("\nМежсетевая сводка №1–5 недоступна. Нет полного набора проходов.")
    if b:
        lines.extend(_table("\nМежду сетями №2–5 · равные веса", b, details))
    if report["all_minus_without_first"]:
        lines.append("\nЧувствительность · разность в п.п. равна оценке пяти минус оценка четырёх.")
        lines.append("Условие                 Accuracy №1–5  Accuracy №2–5       Δ  Потеря №1–5    Потеря №2–5      Δ")
        for u, v, diff in zip(a, b, report["all_minus_without_first"], strict=True):
            lines.append(f"{_label(u)} {_pair(u['accuracy_pct']):>14} {_pair(v['accuracy_pct']):>14}"
                         f" {diff['accuracy_pp']:7.2f} {_pair(u['drop_pp']):>14} {_pair(v['drop_pp']):>14}"
                         f" {diff['drop_pp']:7.2f}")
        lines.append("Число сетей с каждой цифрой в основной и сокращённой группах")
        lines.append("  ".join(f"{d} → {s['n']}/{b[0]['recall_pct'][d]['n']}"
                               for d, s in a[0]["recall_pct"].items()))
        lines.append("У каждой тройки одно обучение. Разброс зависит от тройки, выборки и инициализации.")
        lines.append("Общие изображения и поля связывают наблюдения. Выводов по цифрам 4 и 6 нет.")
    else:
        lines.append("Анализ чувствительности без №1 ожидает полных данных обеих групп.")
    return "\n".join(lines)


def plot(report):
    """Показать кривые без сохранения файлов. В неполной сетке оставлять разрывы."""
    import matplotlib.pyplot as plt

    levels = report["sigmas"]
    fig, grid = plt.subplots(2, 2, figsize=(13, 8), sharex=True, layout="constrained")
    for column, kind in enumerate(("gaussian", "multiplicative")):
        for row, metric in enumerate(("accuracy_pct", "drop_pp")):
            ax = grid[row, column]

            def curve(points, label, color, width):
                by_sigma = {p["sigma"]: p[metric] for p in points
                            if p["noise_type"] in ("clean", kind) and p[metric]["mean"] is not None}
                if not by_sigma:
                    return
                ax.plot(levels, [by_sigma[s]["mean"] if s in by_sigma else nan for s in levels],
                        marker="o", color=color, linewidth=width, label=label)
                ticks = [s for s, stat in by_sigma.items() if stat["sd"] is not None]
                if ticks:
                    ax.errorbar(ticks, [by_sigma[s]["mean"] for s in ticks],
                                yerr=[by_sigma[s]["sd"] for s in ticks], fmt="none",
                                capsize=3, color=color, linewidth=width)

            for run in report["runs"]:
                color = f"C{run['run_id']-1}"
                curve(run["points"], f"№{run['run_id']} {run['classes']}", color, 1)
                observed = [p for p in run["passes"] if p["noise_type"] == kind and p[metric] is not None]
                ax.scatter([p["sigma"] for p in observed], [p[metric] for p in observed],
                           color=color, marker="x", alpha=0.6)
            if report["between_runs"]:
                curve(report["between_runs"], "Средняя №1–5", "black", 2.5)
            ax.grid(alpha=0.25)
            ax.set_xticks(levels)
            if row:
                ax.axhline(0, color="grey", linestyle="--", linewidth=0.8)
                ax.set(xlabel="Уровень шума σ", ylabel="Снижение, п.п.")
            else:
                ax.set(title=NAMES[kind], ylabel="Accuracy, %")
                if ax.get_legend_handles_labels()[0]:
                    ax.legend(fontsize=8, ncol=2)
    scope = "полная серия" if report["complete"] else "НЕПОЛНЫЕ ДАННЫЕ"
    fig.suptitle(f"MNIST · {scope} · {report['completed_passes']}/{report['expected_passes']} проходов\n"
                 "× отдельные поля, цветные полосы ± SD по полям, чёрные ± SD между сетями")
    plt.show()
