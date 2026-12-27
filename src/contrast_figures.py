"""Встроенные таблицы и рисунки нормализации, без запуска модели."""
import numpy as np
from rgb_figures import table, fmt, panel, show, matrix, colors

NAMES={"control":"Контроль","normalized":"Контраст"}
METRICS={
    "macro_f1":"Macro F1","accuracy":"Accuracy","macro_p":"Макроточность","macro_r":"Макрополнота",
    "strict":"Строгая победа цели","target_share_nonzero":"Доля цели при ответе",
    "ties":"Ничьи","silence":"Молчание","unique_accuracy":"Accuracy без ничьих",
    "dominance":"Доминирование","first_prediction":"Ответ первой группы",
    "zero":"Нулевые веса","first_cumulative_fraction":"Первый лидер накопительно",
    "first_single_fraction":"Первый лидер по стимулам"}
EXTRA={"w_before":"Вес до","w_after":"Вес после","group_gap":"Размах средних весов",
       "first_thirds":"Первый лидер по третям","first_total":"Первый лидер по сумме"}
for tag,label in (("fit","Обучение"),("val","Валидация")):
    for key,name in (("brightness_E","r яркость и E"),("expected","вход ожидаемый"),("input","вход фактический"),
                     ("excitatory","спайки E"),("inhibitory","спайки I"),("alignment","r остаточных карт"),
                     ("drive_target","частота максимума входа у цели")):
        EXTRA[tag+"_"+key]=label+" · "+name

def render(report):
    if not report["complete"]:
        print("Завершено сетей",len(report["runs"]),"· итоговые таблицы появятся после полной серии.")
        return
    rows=report["runs"]
    def name(d):
        return f"Б{d['block']} · "+NAMES[d["mode"]]
    def perc(v):
        return fmt(100*v) if v is not None else "—"
    def vec(v,k=0):
        return " / ".join(fmt(a,k) for a in v)
    for keys in (list(METRICS)[:6],list(METRICS)[6:]):
        table("Абсолютные значения, %",["Сеть"]+[METRICS[k] for k in keys],
              [[name(r)]+[perc(r[k]) for k in keys] for r in rows])
    table("Классы и ответы",["Сеть","Цифра","Ответов","Точность, %","Полнота, %","F1, %"],
          [[name(r),digit,r["predicted"][i],*[perc(r["by_class"][k][i]) for k in ("precision","recall","f1")]]
           for r in rows for i,digit in enumerate(r["classes"])])
    table("Лидерство в ходе обучения · спайки E по позициям",["Сеть","I треть","II треть","III треть","Лидерство 1 из 3","Средние веса"],
          [[name(r),*[vec(v) for v in r["thirds"]],r["first_thirds"],vec(r["group_weights"],6)] for r in rows])
    pair=report["paired"]
    for title,keys,scale in (("Доли в %, разности в п.п.",METRICS,100),("Прочие величины в исходных единицах",EXTRA,1)):
        lines=[]
        for k,label in keys.items():
            row=pair["metrics"][k]
            def value(t):
                return fmt(t*scale,2 if scale==100 else 6) if t is not None else "—"
            def desc(t):
                return value(t["mean"])+" ± "+value(t["sd"])+f" (n={t['n']})"
            lines.append([label,*[value(x) for x in row["by_block"]],*[desc(row[q]) for q in ("control","normalized","delta")]])
        table(title,["Показатель",*[f"Δ Б{j}" for j in pair["blocks"]],"Контроль","Контраст","Δ пар"],lines)
    fig,ax=panel("Матрицы ошибок · одинаковая шкала",len(rows)//2,2,h=3*len(rows)//2+.6)
    for a,r in zip(ax.flat,rows):
        im=matrix(a,r)
        a.set_title(name(r),fontsize=10)
    fig.colorbar(im,ax=ax.ravel().tolist(),label="Число предъявлений",shrink=.8)
    show(fig)
    fig,ax=panel("Связанные измерения · слева контроль, справа контраст",2,2,h=6.4)
    for a,k in zip(ax.flat,["macro_f1","accuracy","strict","dominance"]):
        for j in range(len(rows)//2):
            a.plot([0,1],[rows[i][k]*100 for i in [2*j,2*j+1]],"o-",label=f"Блок {j+1}",color=colors[j])
        a.set_xticks([0,1],["Контроль","Контраст"])
        a.set_ylabel(METRICS[k]+", %")
        a.set_ylim(0,100)
    ax[0,0].legend(fontsize=8)
    show(fig)
    for tag,label in (("fit","Обучение"),("val","Валидация")):
        table(label+" · средние за стимул и сопоставление карт",["Сеть","Вход ожид.","Вход факт.","E","I","r ярк. и E","r карт цели","r ост. цели"],
            [[name(r),*[fmt(r[tag+"_"+k],3) for k in ("expected","input","excitatory","inhibitory","brightness_E")],
            *[vec([r[tag+"_"+q][i][i] for i in range(3)],3) for q in ("similarity","residual")]] for r in rows])
        table(label+" · прямой вход по группам при конечных весах",
              ["Сеть","Истина","Группа 1","Группа 2","Группа 3"],
              [[name(r),d,*[fmt(v,4) for v in r[tag+"_drive"][i]]] for r in rows for i,d in enumerate(r["classes"])])

    for tag,label in (("fit","Обучение"),("val","Валидация")):
        values=np.asarray([r[tag+"_activity"] for r in rows])
        fig,ax=panel(label+" · спайки E за стимул",len(rows)//2,2,h=2.8*len(rows)//2+1)
        for a,m,r in zip(ax.flat,values,rows):
            a.grid(False)
            im=a.imshow(m,cmap="Blues",vmin=0,vmax=max(values.max(),1))
            a.set_xticks(range(3),r["classes"])
            a.set_yticks(range(3),r["classes"])
            a.set(xlabel="Группа",ylabel="Истинная цифра",title=name(r))
            for (i,j),v in np.ndenumerate(m):
                a.text(j,i,fmt(v,1),ha="center",va="center",color="white" if v>values.max()*.55 else "black")
        fig.colorbar(im,ax=ax.ravel().tolist(),shrink=.8)
        show(fig)
