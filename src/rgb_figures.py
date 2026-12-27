"""Встроенные таблицы и рисунки для RGB SVHN. Все аргументы получены пассивно."""
from io import BytesIO
from html import escape
import numpy as np
from IPython.display import HTML, Image, display
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter
from matplotlib.colors import LinearSegmentedColormap

navy, teal, amber, blue = "#153651","#00786A","#B74622","#315FAD"
colors=[blue,teal,amber]
labels=["0,5 α₀","α₀","2 α₀"]
def fmt(x,k=2):
    return "—" if x is None else f"{x:.{k}f}".replace(".",",")

def table(title, cols, rows):
    def row(items,i):
        bg=navy if not i else ["#F5F9FC","#E8F1F4"][i%2]
        fg="white" if not i else navy
        st=f'background:{bg};color:{fg};padding:6px 9px;white-space:nowrap;text-align:right'
        return "<tr>"+"".join(f'<td style="{st}">{escape(str(v))}</td>' for v in items)+"</tr>"
    body="".join(row(v,i) for i,v in enumerate([cols,*rows]))
    display(HTML(f'<div style="overflow:auto"><b>{title}</b><table style="font-size:13px;margin:6px 0">{body}</table></div>'))

def panel(title,n=1,m=1,h=3.8,w=10.6):
    fig=Figure(figsize=(w,h),layout="constrained",facecolor="white")
    fig.suptitle(title,fontsize=14,color=navy,weight="bold")
    axes=fig.subplots(n,m,squeeze=False)
    for a in axes.flat:
        a.spines[["top","right"]].set_visible(False)
        a.tick_params(labelsize=9,colors=navy)
        a.set_axisbelow(True)
        a.grid(axis="y",color="#E4EDF2")
        a.yaxis.set_major_formatter(FuncFormatter(lambda x,_:fmt(x,2).rstrip("0").rstrip(",")))
    return fig,axes

def show(fig):
    buf=BytesIO()
    fig.savefig(buf,format="png",dpi=119,bbox_inches="tight")
    display(Image(data=buf.getvalue(),format="png"))

def matrix(a,r):
    a.grid(False)
    cm=np.array(r["cm"])
    cap=int(cm[0].sum())
    cmap=LinearSegmentedColormap.from_list("ocean",["#f2f8fb","#7bcbbd","#13686e","#123452"])
    im=a.imshow(cm,vmin=0,vmax=cap,cmap=cmap,interpolation="nearest")
    a.set_xticks(range(3),r["classes"])
    a.set_yticks(range(3),r["classes"])
    a.set(xlabel="Ответ",ylabel="Истина")
    for (i,j),v in np.ndenumerate(cm):
        a.text(j,i,str(v),ha="center",va="center",color="white" if v>cap*.55 else navy)
    return im

def weights(a,bundle):
    for x,col,label in zip(bundle[1:],[blue,teal],["До","После"]):
        h,e=np.histogram(x,bins=np.linspace(0,.05,41))
        a.stairs(h*100/x.size,e*1000,color=col,label=label,lw=1.6,baseline=None)
    a.set(xlabel="Вес × 10³",ylabel="Доля S1, %")
    a.legend(frameon=False,fontsize=8)

def single(r,bundle):
    table("Один технический опыт · две фазы",["Фаза","Секунд","Вход, ожид.","Вход, факт","E","I","Спайки E по группам, сумма"],
          [[title,fmt(r[t]),*[fmt(r[p+"_"+k]) for k in ("expected","input","excitatory","inhibitory")],
            " / ".join(str(r[f"{p}_g{i}"]) for i in [1,2,3])]
           for p,t,title in [("fit","train_s","Обучение"),("val","validation_s","Проверка")]])
    table("Распознавание · 3 изображения каждой цифры",["Цифра","Точность ответа, %","Полнота, %","F1, %","Ответов"],
          [[digit,*[fmt(r["by_class"][k][i]*100) for k in ("precision","recall","f1")],r["predicted"][i]]
           for i,digit in enumerate(r["classes"])])
    table("Решения · проценты",["Accuracy","Macro P","Macro R","Macro F1","Ничьи","Молчание","Лидер","Без ничьих"],
          [[fmt(r[k]*100) for k in ("accuracy","macro_p","macro_r","macro_f1","ties","silence","dominance","unique_accuracy")]])
    fig,ax=panel("Пилот   ·   ответы и синаптические веса",1,2,3.8)
    im=matrix(ax[0,0],r)
    fig.colorbar(im,ax=ax[0,0],ticks=[0,1,2,3],label="Из 3")
    weights(ax[0,1],bundle)
    show(fig)

def validation(report,bundles):
    rows=report["runs"]
    print(f"Проверено сетей {len(rows)} из 9.")
    if not rows:
        print("Манифест зарегистрирован. Метрик валидации пока нет.")
        return
    row_keys=[
        ("Классификация, %",["accuracy","macro_p","macro_r","macro_f1","unique_accuracy","silence","ties","dominance"],
         ["Accuracy","Macro P","Macro R","Macro F1","Без ничьих","Молчание","Ничьи","Лидер"],100),
        ("Синаптические веса и время",["w_before","w_after","zero","cap","train_s","validation_s"],
         ["Вес до","Вес после","Доля нулей","Доля на 0,05","Обучение, с","Оценка, с"],1)]
    for p,label in [("fit","обучение"),("val","валидация")]:
        row_keys.append(("Спайки · "+label,[p+"_"+k for k in ["expected","input","excitatory","inhibitory","g1","g2","g3"]],
                         ["Ожид.","Вход","E","I","Гр. 1, Σ","Гр. 2, Σ","Гр. 3, Σ"],1))
    for title,keys,cols,mul in row_keys:
        def cell(k,x):
            return fmt(x*mul,6 if k.startswith("w_") else 4 if k in ("zero","cap") else 2) if x is not None else "—"
        table(title,["Блок","α",*cols],[[r["block"],labels[r["level"]-1],*[cell(k,r[k]) for k in keys]] for r in rows])
        if report["complete"]:
            sums=[]
            for g in report["by_level"]:
                for s,t in [("mean","Среднее"),("sd","SD")]:
                    sums.append([labels[g["level"]-1],t,*[cell(k,g["metrics"][k][s]) for k in keys]])
            table("Между сетями · "+title,["α","Мера",*cols],sums)
    table("Каждая цифра в своём блоке",["Блок","α","Цифра","Ответов","Precision, %","Recall, %","F1, %"],
          [[r["block"],labels[r["level"]-1],digit,r["predicted"][i],*[fmt(100*r["by_class"][k][i]) for k in
            ("precision","recall","f1")]] for r in rows for i,digit in enumerate(r["classes"])])
    if not report["complete"]:
        print("Неполная сетка. Итоговое ранжирование отложено.")
        return
    def grid(k):
        return np.array([r[k] for r in rows]).reshape(3,3)
    fig,axes=panel("Валидация   ·   среднее ± SD и парные результаты",1,2,4.2)
    for a,key,title in zip(axes.flat,["accuracy","macro_f1"],["Accuracy, %","Macro F1, %"]):
        z=100*grid(key)
        for j,y in enumerate(z):
            a.plot(labels,y,"o--",alpha=.7,color=colors[j],label=f"Блок {j+1}")
        a.errorbar(labels,z.mean(0),yerr=z.std(0,ddof=1),fmt="ks-",capsize=5,label="Среднее")
        if key=="accuracy":
            a.axhline(100/3,color=amber,ls=":")
        a.set(ylim=(0,100),ylabel=title)
        a.legend(fontsize=8,frameon=False,ncol=2)
    show(fig)
    fig,axes=panel("Строки — блоки, столбцы — уровни α",3,3,9)
    for a,r in zip(axes.flat,rows):
        im=matrix(a,r)
        a.set_title(f"Блок {r['block']} · {labels[r['level']-1]} · {fmt(100*r['accuracy'])}%",fontsize=10)
    fig.colorbar(im,ax=axes.ravel().tolist(),label="Из 100",shrink=.7)
    show(fig)
    fig,axes=panel("Условия решения и активность",2,3,6.1)
    for a,k,title in zip(axes.flat,["ties","silence","dominance","zero","val_excitatory","val_inhibitory"],
                         ["Ничьи, %","Молчание, %","Доля лидера, %","Нулевые веса, %","E за стимул","I за стимул"]):
        pct=not k.startswith("val")
        for j,vals in enumerate(grid(k)):
            a.plot(labels,vals*(100 if pct else 1),"o-",color=colors[j],label=f"Блок {j+1}")
        a.set(title=title,ylim=(0,100 if pct else None))
    axes[0,0].legend(fontsize=8,frameon=False)
    show(fig)
    fig,axes=panel("Распределение весов S1   ·   до и после обучения",3,3,8.5)
    for a,r in zip(axes.flat,rows):
        weights(a,bundles[r["id"]])
        a.set_title(f"Блок {r['block']} · {labels[r['level']-1]}",fontsize=10)
    hi=max(a.get_ylim()[1] for a in axes.flat)
    for a in axes.flat:
        a.set_ylim(0,hi)
    show(fig)
    print("Максимум средней Macro F1 у",", ".join(labels[i-1] for i in report["leaders"]))
    print("Оцените распознавание всех классов, молчание и доминирование. Ранг сам по себе не доказывает эффективность.")
