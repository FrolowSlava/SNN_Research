"""Воспроизводимые таблицы, графики и раздел блокнота из подписанного analysis.json."""
import base64
import io
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODES="BDEF"
COLORS=["#40577b","#117f77","#be6136","#80548a"]
CONTRASTS=("D-B","E-B","F-B","F-D","F-E","F-D-E+B")


def num(x, n=2):
    return "—" if x is None else f"{x:.{n}f}".replace(".",",")


def pc(x):
    return num(None if x is None else 100*x)


def pm(item,scale=100):
    return f"{num(scale*item['mean'])} ± {num(scale*item['sd'])}" if "sd" in item else "—"


def table(headers, rows):
    return "| "+" | ".join(headers)+" |\n| "+" | ".join(["---"]*len(headers))+" |\n"+"\n".join(
        "| "+" | ".join(map(str,row))+" |" for row in rows)+"\n"


def plots(d):
    rows=d["rows"]
    groups=d["groups"]
    extra=d["extra"]
    fig,axes=plt.subplots(1,2,figsize=(10,3.8),layout="constrained")
    for ax,key,label in zip(axes,("accuracy","macro_f1"),("Accuracy","Macro F1")):
        for i,m in enumerate(MODES):
            s=groups[key][m]
            ax.scatter(i+np.array([-.13,0,.13]),100*np.array(s["values"]),color=COLORS[i],s=22)
            ax.errorbar(i,s["mean"]*100,yerr=s["sd"]*100,fmt="D",capsize=4,color=COLORS[i])
        ax.set(xticks=range(4),xticklabels=list(MODES),ylim=(0,100),ylabel="%",title=label)
        ax.axhline(70,ls=":",color=".45")
    yield "quality",fig
    fig,ax=plt.subplots(figsize=(10,4),layout="constrained")
    for i,k in enumerate(CONTRASTS):
        s=groups["macro_f1"][k]
        ax.scatter(i+np.array([-.11,0,.11]),100*np.array(s["values"]),color="#16766a")
        ax.errorbar(i,s["mean"]*100,yerr=s["sd"]*100,fmt="D",capsize=4,color="#334c70")
    ax.axhline(0,color=".35",lw=.8)
    ax.set(xticks=range(6),xticklabels=CONTRASTS,ylabel="Разность Macro F1, п.п.")
    yield "factor",fig
    fig,axes=plt.subplots(3,4,figsize=(12,8),layout="constrained")
    for ax,r in zip(axes.flat,rows):
        im=ax.imshow(r["cm"],vmin=0,vmax=100,cmap="Blues")
        for (i,j),v in np.ndenumerate(r["cm"]):
            ax.text(j,i,str(v),ha="center",va="center",color="white" if v>55 else "#143650")
        ax.set(xticks=range(3),yticks=range(3),xticklabels=r["classes"],yticklabels=r["classes"],
               title=r["id"],xlabel="Ответ",ylabel="Истина")
    fig.colorbar(im,ax=axes,label="Кадров из 100")
    yield "digits",fig
    fig,axes=plt.subplots(2,2,figsize=(10,6),layout="constrained")
    for ax,m in zip(axes.flat,MODES):
        subset=[r["history"] for r in rows if r["mode"]==m]
        for role,col in [("target","#167f72"),("other","#b25537")]:
            curves=np.array([[h[role]["delta_mean"]*1e6 for h in run] for run in subset]).cumsum(1)
            for curve in curves:ax.plot(range(1,121),curve,color=col,alpha=.25)
            ax.plot(range(1,121),curves.mean(0),color=col,label="Целевые" if role=="target" else "Нецелевые")
        ax.set(title=m,xlabel="Предъявление",ylabel="Сумма средних Δw, ×10⁻⁶");ax.legend()
    yield "weights",fig
    fig,axes=plt.subplots(4,3,figsize=(10,8),layout="constrained")
    selected=[r for r in rows if r["block"]==2]
    delta=[np.array(r["weights_after"]["orientation_maps"])-np.array(r["weights_before"]["orientation_maps"]) for r in selected]
    limit=max(abs(z).max() for z in delta)
    for line,z,r in zip(axes,delta,selected):
        for j,ax in enumerate(line):
            im=ax.imshow(z[j].reshape(16,9).T,vmin=-limit,vmax=limit,cmap="RdBu_r",origin="lower",aspect="auto")
            ax.set(title=f"{r['mode']} · цифра {r['classes'][j]}",yticks=[0,4,8],yticklabels=["10°","90°","170°"])
    fig.colorbar(im,ax=axes,label="Изменение среднего веса")
    yield "maps",fig
    fig,axes=plt.subplots(2,1,figsize=(10,6),layout="constrained")
    for ax,vals,title in [(axes[0],[r["spikes"]["index"] for r in rows],"Группы"),(axes[1],[r["neuron_selectivity"] for r in rows],"Отдельные E")]:
        im=ax.imshow(np.asarray(vals,dtype=float),aspect="auto",cmap="RdBu_r",vmin=-1,vmax=1)
        ax.set(title=title,yticks=range(12),yticklabels=[r["id"] for r in rows],xlabel="Индекс в порядке групп")
        fig.colorbar(im,ax=ax,label="Избирательность")
    yield "spikes",fig
    fig,ax=plt.subplots(figsize=(9,3.6),layout="constrained")
    for j,(items,label) in enumerate([(groups["direct_f1"],"Прямой вход"),(groups["macro_f1"],"Спайковый argmax"),(extra["cv"],"30 E · CV")]):
        ax.bar(np.arange(4)+.24*(j-1),[100*items[m]["mean"] for m in MODES],width=.23,
               yerr=[100*items[m]["sd"] for m in MODES],capsize=3,label=label)
    ax.axhline(82.38,color=".25",ls=":",label="Центроид HOG")
    ax.set(xticks=range(4),xticklabels=list(MODES),ylim=(0,100),ylabel="Macro F1, %");ax.legend(ncol=2)
    yield "decode",fig
    fig,ax=plt.subplots(figsize=(7,3.4),layout="constrained")
    for j,(k,label) in enumerate([("train_s","Обучение"),("test_s","Валидация")]):
        ax.bar(np.arange(4)+.3*(j-.5),[extra[k][m]["mean"] for m in MODES],width=.28,label=label)
    ax.set(xticks=range(4),xticklabels=list(MODES),ylabel="Секунд на кадр",ylim=(0,2.4));ax.legend()
    yield "time",fig


def material(d):
    rows=d["rows"]; g=d["groups"]; e=d["extra"]
    metric={"accuracy":"Accuracy","macro_f1":"Macro F1","macro_precision":"Macro Precision","macro_recall":"Macro Recall",
            "min_recall":"Мин. Recall","strict":"Строгая победа","target_share":"Доля спайков цели","ties":"Ничьи","silent":"Молчание",
            "strict_accuracy":"Accuracy при одном победителе","dominance":"Макс. доля ответа"}
    detailed=table(["Сеть",*metric.values()],[[r["id"],*[pc(r[k]) for k in metric]] for r in rows])
    summary=table(["Метрика, %",*MODES],[[label,*[pm(g[k][m]) for m in MODES]] for k,label in metric.items()])
    contrast=table(["Метрика","Контраст","Б1","Б2","Б3","Среднее ± SD, п.п."],
        [[metric[k],c,*map(pc,g[k][c]["values"]),pm(g[k][c])] for k in metric for c in CONTRASTS])
    digits=table(["Сеть","Цифра","Precision, %","Recall, %","F1, %","Строка матрицы"],
        [[r["id"],d,pc(r["precision"][i]),pc(r["recall"][i]),pc(r["f1"][i]),r["cm"][i]]
         for r in rows for i,d in enumerate(r["classes"])])
    weights=table(["Сеть","Рост цель / прочие","Снижение цель / прочие","Средний w до → после","Нули, %","Потолок, %"],
        [[r["id"],*[f"{r['plasticity']['target'][k]} / {r['plasticity']['other'][k]}" for k in ("increased","decreased")],
          f"{num(r['weights_before']['mean'],5)} → {num(r['weight_mean'],5)}",pc(r["weight_zero"]),num(100*r["weight_cap"],4)] for r in rows])
    activity=table(["Сеть","Вход / E / I · обучение","Вход / E / I · оценка","Спайки цели / одной чужой группы","Доминирующая цифра"],
        [[r["id"],*[" / ".join(num(r["events"][part][k]) for k in ("input","excitatory","inhibitory")) for part in ("train","test")],
          num(r["target_mean"])+" / "+num(r["off_mean"]),r["dominant_digit"]] for r in rows])
    decode=table(["Конфигурация","Прямой вход, F1 %","Групповой argmax, F1 %","30 E CV, F1 %","Свой минус чужой косинус до → после"],
        [[m,pm(g["direct_f1"][m]),pm(g["macro_f1"][m]),pm(e["cv"][m]),num(e["cos_before"][m]["mean"],4)+" → "+num(e["cos_after"][m]["mean"],4)] for m in MODES])
    gate=table(["Вариант","Средняя Accuracy ≥70%","Средняя F1 ≥70%","Худшая Accuracy ≥60%","Мин. Recall ≥50%","Максимальная доля ответа"],
        [[m,pc(g["accuracy"][m]["mean"]),pc(g["macro_f1"][m]["mean"]),pc(min(g["accuracy"][m]["values"])),
          pc(min(g["min_recall"][m]["values"])),pc(max(g["dominance"][m]["values"]))] for m in MODES])
    timing=table(["Вариант","Обучение, с/кадр","Оценка, с/кадр"],[[m,pm(e["train_s"][m],1),pm(e["test_s"][m],1)] for m in MODES])
    pool=table(["Цифра","Кандидаты вне известных выборок","Резерв"],[[k,v,d["future_pool"]["reserved_counts"][k]] for k,v in enumerate(d["future_pool"]["candidate_counts"])])
    return [
 ("quality","Качество и целостность", """Сверены 9 новых состояний и результатов, 3 исторических B, 1 080 обучающих предъявлений и 2 700 предсказаний на 1 260 различных кадрах. Совпали выборки, порядок, начальные состояния, S1 и RNG внутри блоков. Проверены зарегистрированные коэффициенты и хеш исполняемого кода. Исполнитель проверяет назначение множителей при каждом обучающем предъявлении. Квитанции и SHA-256 совпали, веса при оценке заморожены. В журнале 1 start, 9 submitted, 9 уникальных verified_on_disk и 1 complete. Ошибок, пропусков и дублей нет. 4 500 резервных индексов не пересекаются с серией, пиксели резерва не хешировались, признаки и оценки резерва не вычислялись.

Точки показывают блоки, ромбы и отрезки — среднее и выборочное SD. Доли приведены в процентах. Строгие победы рассчитаны по всем кадрам. Условная Accuracy использует только кадры с единственным максимумом. Молчание входит в ничьи.

**Для выступления.** Лучший средний Macro F1 у D, 66,48%. Прирост к B составляет 0,58 п.п. при заметном различии эффектов между блоками.

"""+detailed+"\n"+summary),
 ("factor","Парные эффекты и взаимодействие", """Разности рассчитаны внутри блока. D−B положительна в Б1 и Б3, отрицательна в Б2. E−B отрицательна во всех трёх блоках. F−D в среднем −4,08 п.п., F−E +5,09 п.п. Взаимодействие в среднем +4,51 п.п., меняет знак в Б3. Положительное взаимодействие означает компенсацию части отрицательного эффекта E относительно аддитивного прогноза. У F всё равно ниже Macro F1, чем у B во всех блоках. Три блока дают описательное сравнение.

**Для выступления.** Усиление потенциации помогает на двух тройках и ухудшает третью. Ослабление депрессии повышает активность, но ухудшает распознавание по зарегистрированному правилу.

"""+contrast),
 ("digits","Ошибки отдельных цифр","""Строки матриц — истинные цифры, столбцы — прогнозы. Шкала общая, 100 кадров на строку. Вариант D в Б2 даёт минимальный Recall 28% и 62% ответов одной цифрой.

**Для выступления.** Средний результат D скрывает потерю распознавания отдельной цифры. Поэтому оцениваем также минимум полноты и доминирование.

"""+digits),
 ("weights","Динамика пластичности","""На графике накопленные по предъявлениям средние изменения веса для своей группы и двух остальных. Тонкие линии отображают отдельные блоки. Подсчёты роста и снижения повторно учитывают связь на разных предъявлениях. E и F сохраняют более высокие средние веса, но дают меньший Macro F1. Высокое насыщение не объясняет общий эффект, доля потолка мала.

"""+weights),
 ("maps","Карты изменений HOG","""Показан Б2. Весовые компоненты усреднены по общим ячейкам перекрывающихся блоков HOG. Ось x — 16 ячеек поля 4×4 по строкам, ось y — угловые интервалы. Цвет задаёт изменение среднего веса с общей симметричной шкалой. Косинусная близость к обучающим прототипам увеличилась, особенно у D. Высокое сходство само по себе не гарантирует правильный Y-ответ по спайкам.""".replace("Y-ответ","ответ")),
 ("spikes","Активность и избирательность","""Индекс равен (свой − чужой)/(свой + чужой) по средним ответам. Границы групп в 30 E проходят через каждые 10 столбцов. Неопределённые значения оставлены пустыми. Средняя доля спайков цели у B, D, E, F составляет 45,21, 47,04, 38,93 и 41,08%. У E больше спайков E, чем у B, при падении доли цели. У F всплеск общей активности также не перешёл в выигрыш по F1.

"""+activity),
 ("decode","Чтение сигнала на трёх уровнях","""На тех же изображениях центроид HOG дал 82,38% Macro F1. Для всех вариантов сохраняется разрыв. D приблизил веса к прототипам по косинусу, тогда как прямой argmax стал слабее, чем в B. Косинус сравнивает направления векторов, прямой вход зависит также от масштабов весов. CV по 30 E обучает центроиды только на четырёх из пяти стратифицированных частей development. Это дополнительная диагностика, основные метрики используют зарегистрированный групповой argmax.

**Для выступления.** Индивидуальные ответы содержат больше информации, чем показывает групповое правило в D и F. Эти данные не разделяют причинный вклад торможения и декодирования.

"""+decode),
 ("time","Время и ресурсы","""PID 17132, девять процессов, 832,0777 с (13 мин 52 с), в пределах прогноза 12–16 мин. Прежняя серия с тем же числом задач заняла 782,95 с. Разница +49,12 с (+6,27%). Эта разница относится к сериям целиком при разных составах задач и системной нагрузке. Средняя загрузка дерева 49,20%, пиковая 51,84%, средняя системная 57,15%. Пиковый RSS 2 314,44 МиБ, минимум доступной памяти 14 720,71 МиБ. Из 1 596 измерений 26 частичные. THM0 максимум 80,05 °C по 12 измерениям, последнее 77,05 °C. THM0 — зона ACPI, температура ядер недоступна.

"""+timing),
 ("decision","Решение и будущий протокол","""**Рекомендация — один дополнительный ограниченный этап.** Взять B как единственного кандидата, сохранить архитектуру, seed, HOG и одну эпоху, увеличить объём до 200 уникальных кадров на цифру. Использовать зарегистрированные вложенные обучающие префиксы диагностики и прежнюю валидацию для трёх блоков. Проверить те же ориентиры без дополнительного поиска пластичности. Если пороги вновь не выполнены, зафиксировать пределы подхода и отдельно решить, оправдано ли подтверждение B как исследовательской базы. Текущие числа не обосновывают фиксацию окончательной конфигурации с заявленной целевой точностью.

Последний столбец проверяет доминирование описательно: численный порог заранее не зарегистрирован. У D 62% одного ответа в Б2, у B пик 46,33%. Все четыре варианта не достигают порогов средних Accuracy и Macro F1.

"""+gate+"""
### Условный план серии без шума

После фиксации модели сохранить 5×5, 25 независимых обучений, три класса и 100 тестовых изображений на класс. Предложенная сетка по умолчанию 10/20/30/40/50 нужна для сопоставления с исходной серией. Если единственный дополнительный этап на 200 покажет выполнение ориентиров, заранее зарегистрировать сетку 10/20/40/50/200, сохранив четыре исходных уровня и включив найденный рабочий объём. Модель, режим обучения, тройки, seed и разб иения фиксируются до просмотра результатов. Вариант сбалансированных троек для пяти серий — (0,1,2), (3,4,5), (6,7,8), (9,0,3), (2,5,8). Порядок классов внутри каждой серии определить заранее, так как он влияет на ничьи.

Предпочтительно взять 7 500 различных тестовых кадров, 300 на сеть, и независимый пул обучения. При этой раскладке на одну цифру приходится максимум 1 000 тестовых кадров и до 640 обучающих даже в расширенной сетке при непересекающемся обучении всех сетей. Ниже показана фактическая ёмкость кандидатов по индексам и RGB вне известных наборов, с исключением точных копий известных нерезервных кадров. Резерв даёт 500 кадров девяти цифр, цифры 2 в нём нет. После фиксации конфигурации можно выделить резерв только на тестирование и добрать недостающие цифры и кадры из отдельного пула. Перед будущей регистрацией сверить хеши дополняющего пула и резерва, проверить дубли, баланс и распределения. Официальный test уже применялся в Grayscale. Если ради парности отложить общий тест на серию для всех пяти объёмов, остаются 25 отдельно обученных сетей, но только 1 500 тестовых кадров при 7 500 предъявлениях. Это зависимость ошибок по объёмам.

""".replace("разб иения","разбиения")+pool+"""
### Условный план оценки с шумом

Заранее выбрать по одной сети на серию из общего уровня 40 на цифру для исходной сетки или 200 для расширенной, если он станет рабочим объёмом. Выбор определяется зарегистрированным дизайном. Один чистый проход и 2×4×3 шумовых прохода на сеть дают 125 проходов и 37 500 предъявлений. Для исходного RGB x = p/127,5 − 1. Гауссовский вариант x + σz, мультипликативный x·(1+σz), z из стандартного нормального распределения. Клиппинг в [−1,1] и обратный перевод в [0,255] выполняются до HOG. σ = 0,05, 0,10, 0,20, 0,30. Заранее фиксируются поля для трёх повторов, общие для сравниваемых условий, и seed спайкового входа. На каждый проход восстанавливается один и тот же обученный checkpoint, часы и RNG, проверяется хеш весов. Нулевые HOG-векторы заранее оговорить и учитывать отдельно. Снижение Accuracy и Macro F1 считать относительно чистой оценки своей сети. Межсетевые SD — по пяти сетям, временные и шумовые повторы внутри сети.

### Прогноз затрат

При 9 процессах 25 чистых задач идут примерно тремя волнами. При 1,62–1,88 с на обучающий и 1,77–1,99 с на оценочный кадр ожидаемо около 40–50 мин для исходной сетки. Для расширенной сетки удобно распределить пять самых длинных задач по разным процессам в первой волне, бюджет порядка 50–70 мин. Для шума 125×300 предъявлений при 1,77–1,99 с дают 18,4–20,7 процессо-часа. При 9 процессах идеализированная оценка около 2,1–2,3 ч, плановый диапазон 2,3–3 ч с учётом восстановления, HOG и записи результатов. Это экстраполяции по текущим измерениям, будущий фактический параллелизм зависит от нагрузки.

**Для выступления.** Заканчиваем поиск правил пластичности. Одна проверка с большим обучающим набором покажет, можно ли фиксировать B. Независимый чистый тест и шумовую оценку запланируем после этого решения.
""")]


def render(data, out):
    sections=material(data)
    nb=dict(nbformat=4,nbformat_minor=5,metadata={},cells=[])
    figures={}
    for key,fig in plots(data):
        buf=io.BytesIO()
        fig.savefig(buf,format="png",dpi=140,bbox_inches="tight")
        plt.close(fig)
        figures[key]=base64.b64encode(buf.getvalue()).decode()
    def md(text,key=None):
        cell=dict(cell_type="markdown",id="plast-"+(key or "talk"),metadata={})
        if key in figures:
            text+="\n\n![Иллюстрация](attachment:figure.png)"
            cell["attachments"]={"figure.png":{"image/png":figures[key]}}
        cell["source"]=text.strip().splitlines(True)
        nb["cells"].append(cell)
    md('<a id="plast-talk"></a>\n\n# Итоги для научного руководителя\n\n'+
       "\n".join(f"- [{title}](#plast-{key})" for key,title,_ in sections)+
       "\n\nПри необходимости используйте те же заголовки в панели «Структура».")
    for key,title,body in sections:
        md(f'<a id="plast-{key}"></a>\n\n## {title}\n\n{body}\n\n[К оглавлению](#plast-talk)',key)
    with (out/"analysis.md").open("x",encoding="utf8") as f:
        f.write("# Факторная серия HOG-SNN · итоговый анализ\n\n"+
                "[Протокол](protocol.md) · [Манифест](manifest.json) · [Численные данные](analysis.json)\n\n"+
                "\n".join(f"## {title}\n\n{body}\n" for _,title,body in sections))
    return nb

