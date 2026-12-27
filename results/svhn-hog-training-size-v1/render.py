"""Воспроизводимые таблицы и рисунки из подписанного отчёта."""
import base64
import io
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS=("#446384","#b95537","#228273")
SIZES=("B40","B200","B200-B40")
KEYS={"accuracy":"Accuracy","macro_precision":"Macro Precision","macro_recall":"Macro Recall",
      "macro_f1":"Macro F1","min_recall":"Мин. Recall","ties":"Ничьи","silent":"Молчание",
      "dominance":"Макс. доля ответа","strict":"Строгая победа","strict_accuracy":"Accuracy при одном победителе",
      "target_share":"Доля спайков цели","direct_f1":"Macro F1 прямого входа"}


def fm(v,n=2):
    return "—" if v is None else f"{v:.{n}f}".replace(".",",")


def pc(v):
    return fm(100*v if v is not None else None)


def pm(entry,k=100):
    return fm(k*entry["mean"])+" ± "+fm(k*entry["sd"]) if "sd" in entry else "—"


def table(headers, rows):
    return "| "+" | ".join(headers)+" |\n| "+" | ".join(["---"]*len(headers))+" |\n"+"\n".join(
        "| "+" | ".join(map(str,row))+" |" for row in rows)+"\n"


def plots(data):
    rows=data["rows"]; groups=data["groups"]
    fig,axes=plt.subplots(1,3,figsize=(11,3.8),layout="constrained")
    for ax,k in zip(axes,("accuracy","macro_f1","min_recall")):
        for i,col in enumerate(COLORS):
            y=[100*groups[k][size]["values"][i] for size in SIZES[:2]]
            ax.plot([0,1],y,marker="o",color=col,label=f"Б{i+1}")
        for i,size in enumerate(SIZES[:2]):
            s=groups[k][size]
            ax.errorbar(i+.10,100*s["mean"],yerr=100*s["sd"],fmt="D",capsize=3,color=".25")
        ax.set(xticks=[0,1],xticklabels=SIZES[:2],xlim=(-.2,1.25),ylim=(0,100),ylabel="%",title=KEYS[k])
    axes[0].legend(loc="lower left",ncol=3,fontsize=8)
    yield "quality",fig

    fig,axes=plt.subplots(3,2,figsize=(7.8,9),layout="constrained")
    for ax,row in zip(axes.flat,rows):
        im=ax.imshow(row["cm"],vmin=0,vmax=100,cmap="Blues")
        for (i,j),v in np.ndenumerate(row["cm"]):
            ax.text(j,i,str(v),ha="center",va="center",color="white" if v>55 else "#173b56")
        ax.set(xticks=range(3),yticks=range(3),xticklabels=row["classes"],yticklabels=row["classes"],
               title=f"Б{row['block']} · B{row['size']}",xlabel="Ответ",ylabel="Истина")
    fig.colorbar(im,ax=axes,label="Кадров из 100")
    yield "digits",fig

    fig,ax=plt.subplots(figsize=(9,3.7),layout="constrained")
    ks=("accuracy","macro_f1","min_recall","strict","ties","silent","direct_f1")
    for j,k in enumerate(ks):
        s=groups[k][SIZES[2]]
        y=100*np.asarray(s["values"])
        ax.scatter(j+np.array([-.12,0,.12]),y,c=COLORS,s=23)
        ax.errorbar(j,100*s["mean"],yerr=100*s["sd"],fmt="D",capsize=4,color=".2")
    ax.axhline(0,color=".4",lw=.8)
    ax.set(xticks=range(len(ks)),xticklabels=["Accuracy","Macro F1","Мин. Recall","Строгая победа","Ничьи","Молчание","F1 прямого входа"],ylabel="B200−B40, п.п.")
    ax.tick_params(axis="x",labelrotation=17)
    yield "paired",fig

    fig,axes=plt.subplots(2,2,figsize=(10,6),layout="constrained")
    for r,col in zip(rows[1::2],COLORS):
        m=r["milestones"]; x=[v["per_digit"] for v in m]
        for ax,k,label,scale in zip(axes.flat,("mean","zero","cap","delta_target"),
            ("Средний вес","Доля нулей, %","На верхней границе, %","Δ веса за кадр, ×10⁻⁶"),(1,100,100,1e6)):
            ax.plot(x,[scale*v[k] for v in m],marker="o",color=col,label=f"Б{r['block']}")
            ax.set(xticks=x,xlabel="Обучающих кадров на цифру",ylabel=label)
        axes[1,1].plot(x,[1e6*v["delta_other"] for v in m],marker="x",ls="--",color=col)
    axes[0,0].legend()
    axes[1,1].set_title("Сплошная — цель, пунктир — остальные")
    yield "weights",fig

    fig,axes=plt.subplots(2,3,figsize=(12,6),layout="constrained")
    for r,col in zip(rows[1::2],COLORS):
        m=r["milestones"];x=[v["per_digit"] for v in m]
        for ax,k,label,scale in zip(axes.flat,("exc","inh","silence","selectivity","drive_target","strict"),
            ("E, спайков/кадр","I, спайков/кадр","Молчание, %","Избирательность групп","Ожидаемый прямой вход","Строгие победы, %"),
            (1,1,100,1,1,100)):
            ax.plot(x,[v[k]*scale for v in m],marker="o",color=col,label=f"Б{r['block']}")
            ax.set(xticks=x,xlabel="Обучающих кадров на цифру",ylabel=label)
        axes[1,1].plot(x,[v["drive_other"] for v in m],ls="--",color=col)
    axes[0,0].legend()
    axes[1,1].set_title("Сплошная — цель, пунктир — остальные")
    yield "spikes",fig

    fig,ax=plt.subplots(figsize=(8,3.7),layout="constrained")
    for j,k in enumerate(("train_s_per_frame","test_s_per_frame")):
        data_k=[groups[k][s] for s in SIZES[:2]]
        ax.bar(np.arange(2)+.32*(j-.5),[g["mean"] for g in data_k],width=.30,
               yerr=[g["sd"] for g in data_k],capsize=4,label=("Обучение","Валидация")[j])
    ax.set(xticks=[0,1],xticklabels=SIZES[:2],ylabel="Секунд на кадр",ylim=(0,2.1)); ax.legend()
    yield "time",fig


def material(data):
    rows=data["rows"]; g=data["groups"]
    labels=[KEYS[k] for k in KEYS]
    tables=table(["Сеть",*labels],[[r["id"],*[pc(r[k]) for k in KEYS]] for r in rows])
    summary=table(["Метрика, %",*SIZES],[[name,*[pm(g[k][s]) for s in SIZES]] for k,name in KEYS.items()])
    contrasts=table(["Метрика","Б1","Б2","Б3","Среднее ± SD, п.п."],
        [[name,*map(pc,g[k][SIZES[2]]["values"]),pm(g[k][SIZES[2]])] for k,name in KEYS.items()])
    digits=table(["Сеть","Цифра","Precision, %","Recall, %","F1, %","Строка матрицы"],
        [[r["id"],digit,pc(r["precision"][i]),pc(r["recall"][i]),pc(r["f1"][i]),r["cm"][i]]
         for r in rows for i,digit in enumerate(r["classes"])])
    dominance=table(["Сеть","Самая частая цифра","Доля, %","Вход / E / I за стимул"],
        [[r["id"],r["dominant_digit"],pc(r["dominance"])," / ".join(fm(r["validation_"+k]) for k in ("input","excitatory","inhibitory"))] for r in rows])
    milestones=table(["Блок","Кадров на цифру","Вес","Нули, %","Потолок, %","Δ цель / прочие, ×10⁻⁶"],
        [[r["block"],m["per_digit"],fm(m["mean"],5),pc(m["zero"]),fm(100*m["cap"],3),
          fm(1e6*m["delta_target"])+" / "+fm(1e6*m["delta_other"])]
         for r in rows[1::2] for m in r["milestones"]])
    spiking=table(["Блок","Кадров на цифру","E / I","Молчание, %","Доля спайков цели, %","Строгие, %","Избирательность",
           "Прямой вход цели / прочих"],[[r["block"],m["per_digit"],fm(m["exc"])+" / "+fm(m["inh"]),pc(m["silence"]),pc(m["target_share"]),
           pc(m["strict"]),fm(m["selectivity"],3),fm(m["drive_target"])+" / "+fm(m["drive_other"])]
         for r in rows[1::2] for m in r["milestones"]])
    times=table(["Режим","Обучение, с/кадр","Валидация, с/кадр"],
        [[s,pm(g["train_s_per_frame"][s],1),pm(g["test_s_per_frame"][s],1)] for s in SIZES[:2]])
    gates=table(["Рабочий ориентир","B40","B200"],[
      ["Средняя Accuracy ≥70%",pc(g["accuracy"]["B40"]["mean"]),pc(g["accuracy"]["B200"]["mean"])],
      ["Средняя Macro F1 ≥70%",pc(g["macro_f1"]["B40"]["mean"]),pc(g["macro_f1"]["B200"]["mean"])],
      ["Худшая Accuracy ≥60%",*[pc(min(g["accuracy"][s]["values"])) for s in SIZES[:2]]],
      ["Recall каждой цифры ≥50%",*[pc(min(g["min_recall"][s]["values"])) for s in SIZES[:2]]],
      ["Отсутствие выраженного доминирования · макс. доля ответа",*[pc(max(g["dominance"][s]["values"])) for s in SIZES[:2]]]])
    return [
       ("integrity","Протокол и целостность","""B40 и B200 используют одинаковый HOG 8×8 L1 и STDP+All-LTD. Три парных блока имеют общий порядок классов, начальные состояния, веса и RNG. Первые 120 кадров совпали по порядку, спайкам и динамике весов, если исключить время вычисления. После дополнительных 480 кадров RNG оценки может отличаться. Валидационные изображения и частоты HOG совпали.

Сверены 3 исторических B40 и 3 новых B200, 1 800 новых обучающих предъявлений и 900 предсказаний на 2 700 различных кадрах. Совпали квитанции, SHA-256 снимков и хеши весов до и после валидации. В журнале 1 start, 3 submitted, 3 verified_on_disk и 1 complete. Проверены 4 500 резервных кадров на пересечения по индексам и SHA-256 RGB. Из них не извлекались признаки и не вычислялись оценки.

**Для выступления.** Сравниваем длительность обучения на одних и тех же проверочных кадрах. Проверка начальных условий и совпадение первых 120 предъявлений подтверждают, что сравнение отличается добавленным обучающим префиксом."""),
       ("quality","Качество шести сетей","""Линии соединяют парные результаты, ромбы и отрезки показывают среднее и выборочное SD трёх блоков. В таблицах доли выражены в процентах. Молчание входит в ничьи, условная Accuracy использует только случаи с одним победителем, строгая победа делится на все кадры. Macro Recall равен Accuracy при одинаковом числе кадров на цифру. Доля спайков цели относится ко всем спайкам E.

**Для выступления.** B200 снизил среднюю Accuracy с 66,00 до 55,11%, Macro F1 с 65,90 до 51,48%. Разброс уменьшился, но результаты стали сходнее на более низком уровне.

"""+tables+"\n"+summary),
       ("digits","Ошибки отдельных цифр","""Строки — истинные цифры, столбцы — прогнозы. Во всех трёх B200 самый частый ответ совпал с первым классом в порядке argmax. В случаях молчания этот ответ выбирается автоматически. Recall вырос у 9, 4 и 7 и снизился у остальных шести цифр. Наиболее резкие потери — 8 (51% → 15%), 1 (62% → 25%) и 0 (79% → 17%). Это потери полноты, которые средняя Accuracy сглаживает.

**Для выступления.** Улучшение трёх цифр не компенсировало ухудшение остальных. Первые классы соответствуют классу, который получает ответ при молчании.

"""+digits+"\n"+dominance),
       ("paired","Парные разности","""Три точки в каждом столбце — изменения в отдельных блоках. Ромб и отрезок — среднее и выборочное SD этих изменений. Макро-F1 снизилась на 6,48, 13,46 и 23,34 п.п. по блокам. Выводы описательны для трёх блоков.

"""+contrasts),
       ("weights","Длительное обучение · веса","""Вес, разреженность и насыщение измерены на границах. Изменения цели и остальных групп усреднены по предыдущим 120 кадрам. Средний вес по блокам уменьшился с 0,01503 до 0,01125. Доля нулей выросла с 14,30% до 17,49%, при этом на отдельных участках она снижалась. Насыщение практически отсутствовало. Средний вес цели за кадр рос, остальные веса снижались. В более поздних окнах оба эффекта ослабли.

"""+milestones),
       ("spikes","Длительное обучение · спайки и прямой вход","""Каждая точка суммирует предыдущие 120 обучающих предъявлений. Доля цели усреднена по активным кадрам, строгость — по всем кадрам. Индекс групповой избирательности вычислен как (свой − чужой)/(свой + чужой) по средним спайкам цели и одной нецелевой группы. Прямой вход рассчитан из сохранённых частот и весов перед стимулом. Эти окна наблюдают обучение без промежуточного тестирования.

У всех трёх сетей падали абсолютные E/I-ответы и прямой вход. Спайковая доля цели и избирательность часто росли на фоне падения общего числа спайков. На валидации E/I упали с 12,25/35,86 до 1,93/5,56 спайка на кадр, молчание выросло с 0 до 35,89%, строгие победы упали с 61,00 до 40,89%. Диагностический Macro F1 argmax по ожидаемому прямому входу вырос с 73,71 до 80,03%. Среднее преимущество косинусного сходства со своим общим HOG-прототипом выросло с 0,0225 до 0,0305. Сохранённая геометрия весов и качество спайковых ответов разошлись.

**Для выступления.** Динамика согласуется с чрезмерной депрессией для текущих порогов и считывания. Веса стали лучше различать классы по ожидаемому входу, но возбуждающие нейроны стали много молчать. Из данного сравнения нельзя выделить независимый причинный вклад торможения или доказать, что падение веса единственная причина.

"""+spiking),
       ("time","Вычислительная производительность","""B200 завершился за 934,29 с (15 мин 34 с), PID 28448, 3 процесса. Это в пределах прогноза 15–27 мин. Пропускная способность 2,89 предъявления/с по 2 700 новым предъявлениям. Средняя и пиковая загрузка дерева процессов 16,47% и 17,49%, средняя системная 22,32%. Пиковый RSS 973,04 МиБ, минимум доступной памяти 15 783 МиБ. THM0 достигла 91,05 °C по 16 замерам, температура ядер недоступна. Телеметрия содержит 1 826 измерений, 10 частичных.

У B40 значения взяты из исторической серии с девятью процессами и смешанным набором A/B/C. Разница секунд на кадр включает отличие параллельной нагрузки и динамики. Отдельного замера ускорения при одинаковой нагрузке нет.

"""+times),
       ("decision","Научный вывод","""**B40 предпочтительнее как исследовательская база.** Его Macro F1 выше во всех трёх блоках, полнота более равномерна, молчание отсутствует. У B200 SD Macro F1 уменьшилось с 11,93 до 4,00 п.п., а SD Accuracy с 11,92 до 3,66 п.п. Сужение разброса произошло одновременно со снижением качества.

Четыре численных ориентира не выполнены ни B40, ни B200. Доминирование оценивали описательно, без добавления порога: у B200 62–64% прогнозов приходится на одну цифру в каждом блоке против 35–46% у B40. Значения относятся к трём внутренним блокам, согласованные ориентиры сохранены. Длительность и количество уникальных кадров менялись совместно, поэтому их отдельные эффекты не определены.

**Для выступления.** Увеличение обучающей выборки с 40 до 200 кадров на цифру ухудшило работу спайкового классификатора. Для результатов этой серии выбираем B40 как более сбалансированный вариант и фиксируем пределы достигнутого качества.

"""+gates)]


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
        cell=dict(cell_type="markdown",id="size-"+key,metadata={})
        if key in images:
            text+="\n\n![Иллюстрация](attachment:figure.png)"
            cell["attachments"]={"figure.png":{"image/png":images[key]}}
        cell["source"]=text.strip().splitlines(True)
        nb["cells"].append(cell)
    md('<a id="size-talk"></a>\n\n# Итоги для научного руководителя\n\n'+
       "\n".join(f"- [{title}](#size-{key})" for key,title,_ in content)+
       "\n\nЕсли переходы по якорям недоступны, используйте те же заголовки в панели «Структура».","talk")
    for key,title,body in content:
        md(f'<a id="size-{key}"></a>\n\n## {title}\n\n{body}\n\n[К оглавлению](#size-talk)',key)
    with (out/"analysis.md").open("x",encoding="utf8") as file:
        file.write("# B40 и B200 · итоговый научный анализ\n\n"+
          "[Протокол](protocol.md) · [Манифест](manifest.json) · [Числа](analysis.json) · [Код](reproduce.py)\n\n"+
          "\n".join(f"## {title}\n\n{body}\n" for _,title,body in content)+
          "\n## Воспроизведение\n\nИз корня проекта в новый каталог. Режим `--load` строит таблицы и графики по готовому JSON.\n\n"+
          "```powershell\n& .\\.venv313\\Scripts\\python.exe -B -X utf8 results\\svhn-hog-training-size-v1\\reproduce.py --out results\\svhn-hog-training-size-replay\n```\n")
    return nb

