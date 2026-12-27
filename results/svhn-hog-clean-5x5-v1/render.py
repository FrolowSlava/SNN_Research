"""Таблицы, иллюстрации и доклад из подписанного analysis.json."""
import base64
import io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PCT={"accuracy":"Accuracy","macro_precision":"Macro Precision","macro_recall":"Macro Recall",
     "macro_f1":"Macro F1","min_recall":"Мин. Recall","ties":"Ничьи","silent":"Молчание",
     "strict":"Строгая победа","strict_accuracy":"Accuracy при одном победителе",
     "target_share":"Доля спайков цели","dominance":"Макс. доля ответа","direct_f1":"F1 прямого входа"}
COLORS=("#366fac","#b65f43","#287b6d","#825d93","#807d32")


def fmt(v,n=2):
    return "—" if v is None else f"{v:.{n}f}".replace(".",",")


def pc(v):
    return fmt(None if v is None else 100*v)


def pm(d,k=100):
    return fmt(d["mean"]*k)+" ± "+fmt(d["sd"]*k) if "sd" in d else "—"


def table(headers,rows):
    return "| "+" | ".join(headers)+" |\n| "+" | ".join(["---"]*len(headers))+" |\n"+"\n".join(
        "| "+" | ".join(map(str,row))+" |" for row in rows)+"\n"


def plots(data):
    rows=data["results"]; summary=data["summary"]; sizes=data["sizes"]
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for ax,k in zip(axes,("accuracy","macro_f1")):
        v=np.asarray([summary[k]["by_size"][str(n)]["values"] for n in sizes])*100
        for b,line in enumerate(v.T):
            ax.plot(sizes,line,marker=".",alpha=.78,color=COLORS[b],label=f"С{b+1}")
        ax.errorbar(sizes,v.mean(1),yerr=v.std(1,ddof=1),capsize=4,marker="D",color=".15",label="Среднее ± SD")
        ax.axhline(70,color=".55",ls=":");ax.set(xticks=sizes,ylim=(25,85),xlabel="Кадров на цифру",ylabel="%",title=PCT[k])
    axes[0].legend(ncol=2,fontsize=8)
    yield "quality",fig

    fig,axes=plt.subplots(5,5,figsize=(12,11),layout="constrained")
    for ax,r in zip(axes.flat,rows):
        im=ax.imshow(r["cm"],vmin=0,vmax=100,cmap="Blues")
        for (i,j),v in np.ndenumerate(r["cm"]):
            ax.text(j,i,str(v),ha="center",va="center",color="white" if v>55 else "#173b56")
        ax.set(xticks=range(3),yticks=range(3),xticklabels=r["classes"],yticklabels=r["classes"],title=r["id"])
    fig.colorbar(im,ax=axes,label="Кадров из 100")
    yield "digits",fig

    fig,ax=plt.subplots(figsize=(9,3.8),layout="constrained")
    digs=data["digits"]
    bars=ax.bar([t["digit"] for t in digs],[100*t["recall"] for t in digs],color="#247f71")
    ax.bar_label(bars,labels=[pc(t["recall"]) for t in digs],padding=2)
    ax.scatter([t["digit"] for t in digs],[100*t["min_recall"] for t in digs],color="#b65f43",label="Худшая сеть для цифры")
    ax.axhline(50,color=".5",ls=":");ax.set(xticks=range(10),ylim=(0,108),xlabel="Цифра",ylabel="Recall, %")
    ax.legend(loc="upper left",fontsize=8)
    yield "digit-summary",fig

    fig,axes=plt.subplots(2,2,figsize=(10,6),layout="constrained")
    for r,col in zip([r for r in rows if r["train_per_class"]==50],COLORS):
        h=r["history"];steps=range(1,len(h)+1)
        axes[0,0].plot(steps,[np.mean(x["sums"])/324 for x in h],color=col,label=f"С{r['block']}")
        axes[0,1].plot(steps,[sum(x["zero"])/97.2 for x in h],color=col)
        axes[1,0].plot(steps,[sum(x["cap"])/97.2 for x in h],color=col)
        for role,ls in (("target","-"),("other","--")):
            axes[1,1].plot(steps,np.cumsum([x[role]["delta_mean"]*1e6 for x in h]),ls=ls,color=col)
    for ax,label in zip(axes.flat,("Средний вес","Доля нулей, %","На верхней границе, %","Сумма средних Δw, ×10⁻⁶")):
        ax.set(xlabel="Предъявление",ylabel=label)
        for n in sizes:ax.axvline(3*n,color=".7",lw=.6)
    axes[0,0].legend(ncol=3,fontsize=8);axes[1,1].set_title("Сплошная — цель, пунктир — прочие")
    yield "weights",fig

    fig,axes=plt.subplots(2,3,figsize=(12,6),layout="constrained")
    for ax,k,label,scale in zip(axes.flat,("excitatory","inhibitory","target_share","ties","strict","direct_f1"),
        ("Спайков E/кадр","Спайков I/кадр","Доля спайков цели, %","Ничьи, %","Строгие победы, %","F1 прямого входа, %"),
        (1,1,100,100,100,100)):
        values=np.asarray([summary[k]["by_size"][str(n)]["values"] for n in sizes])*scale
        for v,c in zip(values.T,COLORS):ax.plot(sizes,v,color=c,alpha=.30)
        ax.errorbar(sizes,values.mean(1),yerr=values.std(1,ddof=1),capsize=3,marker="o",color="#174d58")
        ax.set(xticks=sizes,xlabel="Кадров на цифру",title=label)
    yield "spikes",fig

    fig,axes=plt.subplots(2,1,figsize=(11,6),layout="constrained")
    for ax,k,title in [(axes[0],"groups","Группы"),(axes[1],"neurons","Отдельные E")]:
        values=[r["spikes"]["index"] if k=="groups" else r["neuron_selectivity"] for r in rows]
        im=ax.imshow(np.asarray(values,dtype=float),aspect="auto",cmap="RdBu_r",vmin=-1,vmax=1)
        ax.set(yticks=range(0,25,2),yticklabels=[r["id"] for r in rows[::2]],title=title,xlabel="Позиция в порядке групп")
        fig.colorbar(im,ax=ax,label="Избирательность")
    yield "selectivity",fig

    fig,ax=plt.subplots(figsize=(10,4),layout="constrained")
    ix=np.arange(25)
    train=[r["train_seconds"] for r in rows]
    ax.bar(ix,train,label="Обучение",color="#466d92")
    ax.bar(ix,[r["test_seconds"] for r in rows],bottom=train,label="Тестирование",color="#2b8a78")
    ax.set(xticks=ix,xticklabels=[r["id"] for r in rows],ylabel="Секунд на сеть")
    ax.tick_params(axis="x",labelrotation=50);ax.legend()
    yield "time",fig


def material(data):
    rows=data["results"]; s=data["summary"]; sizes=data["sizes"]; o=data["overall"]; t=data["telemetry"]
    full=table(["Сеть","Цифры","Seed","Кадров на цифру","Accuracy, %","Macro P, %","Macro R, %","Macro F1, %","Мин. Recall, %","Верно из 300"],
      [[r["id"],", ".join(map(str,r["classes"])),r["seed"],r["train_per_class"],
       *[pc(r[k]) for k in ("accuracy","macro_precision","macro_recall","macro_f1","min_recall")],r["correct"]] for r in rows])
    matrices="\n".join("### "+PCT[k]+" (%)\n\n"+table(["Серия",*map(str,sizes)],
      [[b+1,*[pc(s[k]["by_size"][str(n)]["values"][b]) for n in sizes]] for b in range(5)])
      for k in ("accuracy","macro_f1"))
    summaries=table(["Метрика","Кадров","Среднее ± SD, %","Минимум, %","Медиана, %","Максимум, %"],
      [[PCT[k],n,pm(v),pc(v["minimum"]),pc(v["median"]),pc(v["maximum"])]
       for k in ("accuracy","macro_precision","macro_recall","macro_f1","min_recall")
       for n in sizes for v in [s[k]["by_size"][str(n)]]])
    overall=table(["Метрика","Среднее ± описательное SD, %","Мин. / медиана / макс., %"],
       [[PCT[k],pm(o[k])," / ".join(pc(o[k][i]) for i in ("minimum","median","maximum"))]
        for k in ("accuracy","macro_precision","macro_recall","macro_f1","min_recall")])
    paired=table(["Метрика","Контраст","С1","С2","С3","С4","С5","Среднее ± SD, п.п."],
       [[PCT[k],f"{b}−{a}",*map(pc,v["values"]),pm(v)] for k in ("accuracy","macro_f1") for a in sizes
        for b in sizes if b>a for v in [s[k]["paired"][f"{b}-{a}"]]])
    digit=table(["Сеть","Цифра","Precision, %","Recall, %","F1, %","Предсказаний","Строка матрицы"],
       [[r["id"],d,pc(r["precision"][i]),pc(r["recall"][i]),pc(r["f1"][i]),r["predicted_counts"][i],r["cm"][i]]
        for r in rows for i,d in enumerate(r["classes"])])
    all_digits=table(["Цифра","Серий","Уникальных кадров","Предъявлений","Верно","Precision, %","Recall, %","F1, %","Мин. Recall, %"],
       [[v["digit"],len(v["series"]),v["images"],v["exposures"],v["correct"],*[pc(v[k]) for k in
         ("precision","recall","f1","min_recall")]] for v in data["digits"]])
    spiking=table(["Сеть","Вход / E / I","Ничьи %","Молчание %","Строгие %","Accuracy при одном победителе %",
                   "Доля спайков цели %","Самая частая цифра / %","F1 прямого входа %"],
       [[r["id"]," / ".join(fmt(r[k]) for k in ("input","excitatory","inhibitory")),
         *[pc(r[k]) for k in ("ties","silent","strict","strict_accuracy","target_share")],
         f"{r['dominant_digit']} / {pc(r['dominance'])}",pc(r["direct_f1"])] for r in rows])
    weight=table(["Кадров","Средний вес","Нули, %","Потолок, %","Изменение за кадр цели / прочих, ×10⁻⁶"],
       [[n,pm(s["mean_weight"]["by_size"][str(n)],1),pm(s["zeros"]["by_size"][str(n)]),
         pm(s["saturated"]["by_size"][str(n)])," / ".join(fmt(1e6*np.mean([h[role]["delta_mean"]
            for r in rows if r["train_per_class"]==n for h in r["history"]])) for role in ("target","other"))] for n in sizes])
    # Для весов нужны пять знаков после запятой.
    weight=weight.splitlines()
    for i,n in enumerate(sizes,2):
        v=s["mean_weight"]["by_size"][str(n)]
        weight[i]=weight[i].replace(pm(v,1),fmt(v["mean"],5)+" ± "+fmt(v["sd"],5),1)
    times=table(["Сеть","Обучение, с","Тест, с","Сумма, с","Выдача → квитанция, с","Обучение, с/кадр","Тест, с/кадр"],
       [[r["id"],*[fmt(r[k],3) for k in ("train_seconds","test_seconds","worker_seconds","dispatch_seconds",
         "train_s_per_frame","test_s_per_frame")]] for r in rows])
    total_correct=sum(r["correct"] for r in rows)
    per_train=sum(r["train_seconds"] for r in rows)/2250
    per_test=sum(r["test_seconds"] for r in rows)/7500
    gates=table(["Ориентир","B40","50 кадров","Результат"],
       [["Средняя Accuracy ≥70%","62,47","65,00","Не выполнен"],
        ["Средняя Macro F1 ≥70%","61,10","63,87","Не выполнен"],
        ["Худшая серия ≥60% Accuracy","49,33","54,00","Не выполнен"],
        ["Recall каждой цифры ≥50%","23,00","37,00","Не выполнен"],
        ["Отсутствие выраженного доминирования","61,67% одного ответа","51,00% одного ответа","Описательная проверка"]])
    per_size=table(["На цифру","Худшая Accuracy, %","Минимальный Recall, %","Макс. доля ответа, %"],
       [[n,pc(min(a["accuracy"] for a in rows if a["train_per_class"]==n)),
         pc(min(a["min_recall"] for a in rows if a["train_per_class"]==n)),
         pc(max(a["dominance"] for a in rows if a["train_per_class"]==n))] for n in sizes])
    return [
     ("integrity","Протокол и проверка целостности","""Зафиксированная модель B использует HOG 8×8 L1 и исходный STDP+All-LTD. Зарегистрированная основная метрика — Macro F1. Пять серий имеют разные тройки и seed. В каждой серии пять вложенных обучающих выборок и общий тест. Все 25 сетей обучены заново. Между сериями исходные изображения не пересекаются.

Подтверждены 25 checkpoints и 25 тестовых комплектов, 2 250 обучающих предъявлений и 7 500 предсказаний на 750 уникальных обучающих и 1 500 тестовых изображениях. В тесте 1 400 из закрытого резерва и 100 дополнительных кадров цифры 2. Сверены индексы с учётом split, SHA-256 исходных RGB, частоты HOG, изоляция от зарегистрированных development- и технических данных. Все десять цифр представлены.

Пассивно сверены SHA-256 checkpoints, квитанций и весов до и после теста. В каждой серии совпали начальные состояния, RNG, общие префиксы, история весов и спайковые ответы с исключением времени исполнения. Журнал содержит 1 start, 25 submitted, 25 verified_on_disk и 1 complete, без ошибок, пропусков и дублей. Пилот исключён. Снимки проверены по хешам без десериализации.

**Для выступления.** Мы завершили независимую от зарегистрированных development-выборок проверку зафиксированной HOG-модели. Повторное использование кадров внутри серии позволяет парно сравнить объёмы. Для каждой точки кривой используем пять серий."""),
     ("quality","Качество 25 сетей","""Цветные линии — отдельные серии. Тёмные ромбы и отрезки — среднее и выборочное SD по пяти сериям. Горизонталь отмечает рабочий ориентир 70%. Из-за баланса 100 примеров на каждый класс Macro Recall совпадает с Accuracy. Сводка по 25 сетям описательная, результаты внутри одной серии зависимы.

**Для выступления.** Все 25 точек Accuracy выше 33,33%, а средние Accuracy и Macro F1 растут при увеличении числа кадров. Лучшее среднее наблюдалось на 50 кадрах, но отдельные тройки дали спады.

"""+full+"\n"+matrices+"\n### Сводка по объёмам\n\n"+summaries+
       "\n### Описательная сводка\n\n"+f"Правильных решений {total_correct} из 7 500 предъявлений.\n\n"+overall),
     ("paired","Изменение по объёмам","""Опорное сравнение 50−10 дало +17,13 ± 9,83 п.п. Accuracy и +17,14 ± 9,68 п.п. Macro F1. Прирост наблюдался во всех пяти сериях. Средние обеих метрик монотонно растут, индивидуальные кривые не всегда монотонны. В частности, третья серия достигла 70,00% Accuracy при 20 кадрах, снизилась до 64,33% при 40 и вернулась к 71,33% при 50. 50 — верхняя изученная граница, оптимум за пределами сетки не определён.

У подтверждающей B40 Accuracy 62,47 ± 7,97% и Macro F1 61,10 ± 9,02% против 66,00 ± 11,92% и 65,90 ± 11,93% в development. Разности средних −3,53 и −4,80 п.п. описательны. Тройки и кадры различаются, сравнение между этапами непарное.

"""+paired),
     ("digits","25 матриц ошибок и метрики цифр","""Строки — истинные цифры, столбцы — прогнозы в порядке групп. Шкала одинакова, 100 кадров на строку. Верные ответы лежат на диагонали. Таблица содержит наблюдаемое распределение прогнозов через столбец «Предсказаний». Вырожденных сетей с единственным выходным классом нет.

"""+digit),
     ("digit-summary","Совокупное распознавание десяти цифр","""Все десять цифр имеют верные предсказания. Это агрегат отдельных трёхклассовых задач. Тестовые фотографии внутри серии предъявляются пяти сетям. Метрики ниже микроагрегированы по строкам и столбцам матриц тех сетей, где цифра присутствует. Разные тройки и объёмы не дают основания считать этот агрегат качеством десятиклассовой модели.

Наиболее слабая цифра 8, Recall 31,60%. Для 4 и 3 — 47,00% и 48,40%. У 2 Recall 95,00%, она представлена одной серией. Прогнозы s1-40 и s3-40 сосредоточены на одной цифре в 61,67% и 60,67% случаев.

**Для выступления.** Модель распознаёт каждую цифру в совокупности трёхклассовых задач. По восьмёрке, четвёрке и тройке видны недостатки, которые общий средний показатель сглаживает.

"""+all_digits),
     ("weights","Пластичность по сохранённой траектории","""На графике пять траекторий максимального объёма, по одной на серию. Вертикали — границы общих префиксов 30, 60, 90, 120, 150 предъявлений. Средний вес падает, доля нулевых связей растёт, насыщение мало. В последней панели накоплены средние изменения веса на кадр по роли группы. Пластичность увеличивает веса цели, среднее изменение прочих отрицательное. На промежуточных границах новых тестов не проводилось.

"""+ "\n".join(weight)),
     ("spikes","Спайки, ничьи и прямой вход","""Средние E/I снизились с 34,09/99,57 до 9,78/28,54 спайка на тестовый кадр. Молчания нет во всей серии. Строгие победы выросли с 42,27% до 57,47%, F1 ожидаемого прямого входа — с 49,10% до 68,48%. Прямой вход диагностический, основное решение использует сохранённый argmax.

Из 7 500 решений 1 106 содержали ничью (14,75%). При первом максимуме победили позиции 1/2/3 соответственно 718/388/0 раз. Среди ничьих 495 верных решений. Если условно назначить равные шансы всем совместным максимумам, ожидаемая доля верных ответов на всём наборе была бы ниже примерно на 0,88 п.п. Это расчёт по сохранённым максимумам, основной декодер сохранён.

**Для выступления.** Ослабление весов сопровождается уменьшением общей активности. На 10–50 кадрах это сочетается с ростом качества в среднем, без молчания. Коллапс активности, наблюдавшийся при B200, здесь не воспроизвёлся.

"""+spiking),
     ("selectivity","Классовая избирательность","""Показан индекс (свой − чужой)/(свой + чужой) для каждой группы и её E-нейронов, по средним ответам на валидации. Красное соответствует предпочтению собственной цифры. Порядок трёх групп следует манифесту. Условная Accuracy по единственным победителям в среднем 61,55%, доля спайков цели 41,79%. Это дополняет показатели доминирования и ничьих. Причинный вклад торможения и веса отдельно не измерялся."""),
     ("history","Место среди предыдущих исследований","""| Этап | Результат | Существенные отличия |
|---|---|---|
| Антонов MNIST, локальное воспроизведение | 78,59% Accuracy по 25 опытам | Три класса, 10–50 кадров на класс, пиксельные входы 28×28, другой датасет и выбор классов |
| SVHN Grayscale | 33,12% Accuracy по 25 опытам | Три класса, 10–50/100 на класс, 784 яркостных входа, официальный SVHN test, другой дизайн троек |
| SVHN RGB + α | 33,11 ± 1,02% Accuracy и 27,43 ± 3,19% Macro F1 при α₁ | 3 072 RGB-входа, масштаб частот, три блока и три α, 40/100 на класс в development |
| Индивидуальная нормализация RGB | 32,78 → 34,78% Accuracy, 27,58 → 34,19% Macro F1 | Варианты парно внутри трёх development-блоков, 40/100 на класс, 3 072 входа |
| Локальный контраст | 32,00 → 33,89% Accuracy, 30,86 → 32,91% Macro F1 | 3 072 входа, модуль контраста, три пары 40/100 на класс в development |
| HOG-SNN A/B/C | 30,36 / 65,90 / 60,37% Macro F1 | Три блока 40/100 на класс. A — RGB, B — 324 HOG-входа, C — HOG с весовой нормализацией |
| Пластичность B/D/E/F | 65,90 / 66,48 / 57,31 / 62,40% Macro F1 | Те же HOG development-блоки 40/100 на класс, изменены множители локального правила |
| B40/B200 | 66,00 → 55,11% Accuracy, 65,90 → 51,48% Macro F1 | Те же тройки development, 40/200 обучающих на класс, B200 — 35,89% молчания |
| SVHN surrogate | Финальная чистая Accuracy после 15-й эпохи — IF 85,47%, LIF 86,25%, Synaptic (ALIF в архиве) 80,16%, RLeaky (SLIF в архиве) 83,13% | Четыре свёрточные RGB-SNN на 10 классах, обучение суррогатными градиентами на 73 257 кадрах с аугментацией, официальные 26 032 test использовались для поэпоховой и финальной оценки |

Источник чисел — строки `Clean Test Acc (sigma=0)` в сохранённых выводах ячеек 0–3 архивного Colab Notebook. Значения 84,01 / 84,62 / 76,04 / 81,92% относятся к строкам `Val Acc` 11-й эпохи тех же запусков. В архиве ALIF реализован двумя слоями `snn.Synaptic` с α = β = 0,9 и без явного адаптивного порога. SLIF реализован двумя слоями `snn.RLeaky` с β = 0,9, с рекуррентностью и `linear_features` 512 и 10. У SLIF максимум 84,40% на 12-й эпохе, чистая оценка после 15-й эпохи — 83,13%. Код хранит максимум как число и не восстанавливает веса лучшей эпохи.
| Настоящая 5×5 | 59,11% Accuracy, 57,68% Macro F1 по 25 сетям | HOG B, три класса на сеть, 10–50/100 на класс, закрытые для разработки кадры SVHN train |

Предыдущие RGB, HOG и факторные результаты относятся к разработке. Новый тест изолирован от зарегистрированных локальных development-выборок. Отличия архитектур, данных и обучения ограничивают сравнение. Эти показатели не доказывают превосходства одной схемы обучения над другой."""),
     ("time","Вычислительная производительность",f"""PID {data['status']['pid']}, 6 процессов, {fmt(t['elapsed_s'])} с (42 мин 31 с). Это примерно на 2 мин 29 с быстрее нижней границы прогноза 45–65 мин. Пропускная способность {fmt(9750/t['elapsed_s'])} предъявления/с. Среднее время на кадр суммарно по рабочим таймерам — {fmt(per_train,3)} с обучения и {fmt(per_test,3)} с теста. Среднее по сетям раздельно приведено в JSON. Время выдача → квитанция включает подготовку, запись и обработку завершения.

Средняя и пиковая загрузка дерева процессов {fmt(t['mean_cpu_pct'])}% и {fmt(t['peak_cpu_pct'])}%, средняя системная {fmt(t['mean_system_cpu_pct'])}%. Пиковый RSS {fmt(t['peak_rss_mib'])} МиБ, минимум доступной памяти {fmt(t['min_available_mib'])} МиБ. THM0 достигла {fmt(t['temperature']['peak_celsius'])} °C, {t['temperature']['readings']} замера. THM0 — зона ACPI, температура ядер недоступна. Телеметрия содержит {t['samples_count']} замеров, {t['partial_count']} частичных. Сопоставимый последовательный бенчмарк отсутствует.

"""+times),
     ("decision","Итог научного исследования","""**Работоспособность в трёхклассовой постановке подтверждена.** Все сети выше сбалансированного ориентира Accuracy 33,33%. Общее среднее выше на 25,77 п.п., при 50 кадрах — на 31,67 п.п. Ориентир случайного угадывания применяется к Accuracy. Для Macro F1 универсальный порог из него не следует.

Исторический B40 подтвердился по работоспособности и порядку величины, средние ниже на 3,53 п.п. Accuracy и 4,80 п.п. Macro F1. Рост объёма помог в среднем, но не гарантировал прирост внутри каждой серии. Все цифры распознаются в совокупности задач, с ограниченной полнотой отдельных групп и смещением при ничьих.

Рабочие ориентиры сверены по каждому объёму. Ни один объём не достиг обеих средних 70% и минимальной полноты 50%. Даже лучший по среднему объём 50 дал минимум Accuracy 54%. Для доминирования сохранена описательная проверка без нового порога. Примеры B40 и максимальная доля ответа при 50 показаны ниже. Пять серий ограничивают широту обобщения.

Чистого качества достаточно для содержательной оценки изменения ответов относительно своего базового уровня, поскольку у сети есть сигнал распознавания заметно выше угадывания. Неоднородная полнота и невыполненные ориентиры ограничивают интерпретацию на уровне цифр и переноса на другие задачи.

**Для выступления.** Подтверждающая серия показала, что адаптированная сеть работает на новых кадрах SVHN. На 50 обучающих кадрах средние достигли 65,00% Accuracy и 63,87% Macro F1. Главное ограничение — баланс качества между цифрами и сериями. На этом исследование чистого SVHN завершено.

"""+gates+"\n"+per_size)]


def render(data,out):
    content=material(data)
    nb=dict(nbformat=4,nbformat_minor=5,metadata={},cells=[])
    images={}
    for key,fig in plots(data):
        buf=io.BytesIO()
        fig.savefig(buf,format="png",dpi=145,bbox_inches="tight")
        plt.close(fig)
        images[key]=base64.b64encode(buf.getvalue()).decode()
    def md(text,key):
        cell=dict(cell_type="markdown",id="clean-"+key,metadata={})
        if key in images:
            text+="\n\n![Иллюстрация](attachment:figure.png)"
            cell["attachments"]={"figure.png":{"image/png":images[key]}}
        cell["source"]=text.strip().splitlines(True)
        nb["cells"].append(cell)
    md('<a id="clean-talk"></a>\n\n# Итоги для научного руководителя\n\n'+
       "\n".join(f"- [{title}](#clean-{key})" for key,title,_ in content)+
       "\n\nЕсли переходы по якорям недоступны, используйте те же заголовки в панели «Структура».","talk")
    for key,title,body in content:
        md(f'<a id="clean-{key}"></a>\n\n## {title}\n\n{body}\n\n[К оглавлению](#clean-talk)',key)
    with (out/"analysis.md").open("x",encoding="utf8") as file:
        file.write("# SVHN HOG-SNN без шума · итоговый научный анализ\n\n"+
          "[Протокол](protocol.md) · [Манифест](manifest.json) · [Числа](analysis.json) · [Код](reproduce.py)\n\n"+
          "\n".join(f"## {title}\n\n{body}\n" for _,title,body in content)+
          "\n## Воспроизведение\n\nИз корня проекта в новый каталог. Режим `--load` строит таблицы и рисунки по готовому JSON.\n\n"+
          "```powershell\n& .\\.venv313\\Scripts\\python.exe -B -X utf8 results\\svhn-hog-clean-5x5-v1\\reproduce.py --out results\\svhn-hog-clean-replay\n```\n")
    return nb

