"""Графики и русскоязычный отчёт. По умолчанию блокнот не изменяется."""
from reproduce import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import base64, io, re, warnings
from PIL import Image
warnings.filterwarnings('error',message='Glyph .*')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.right':False,
    'axes.spines.top':False,'axes.labelcolor':'#23384a','text.color':'#122e44','axes.titleweight':'bold',
    'axes.edgecolor':'#8796a2','axes.titlesize':11,'axes.titlepad':9,'figure.facecolor':'white'})
NB=next((ROOT/'notebooks').glob('*HOG_Noise.ipynb'))
K=conditions
X=[0,.05,.1,.2,.3]
lines={'G':'#166bb0','M':'#d5660a','C':'#525e6b'}
palette=['#6744a0','#038279','#ac375f','#7a6616','#30548a']
legend={'G':'Гауссовский','M':'Мультипликативный','C':'Контроль'}
def fmt(a,d=2):return f'{a:.{d}f}'.replace('.',',')
def pc(x):return fmt(x*100)
def pm(d,m=100):return fmt(d['mean']*m)+' ± '+fmt(d['sd']*m)
def seq(xs,f=pc):return ' / '.join(map(f,xs))
def digits(x):return '·'.join(map(str,x))
def table(head,rows):
    return '\n'.join('| '+' | '.join(map(str,r))+' |' for r in [head.split('|'),['---']*(head.count('|')+1),*rows])
def mean(k,z='accuracy',d='SVHN'):return data[d]['summary'][k]['stats'][z]['mean']
def pct(k,z='accuracy',d='SVHN'):return pc(mean(k,z,d))
def get(k,z='accuracy',d='SVHN'):return pm(data[d]['summary'][k]['stats'][z])
def net(i,k,z='accuracy',d='SVHN'):return data[d]['networks'][str(i)][k]['mean'][z]
def hist(g,z='macro_f1'):return H[g][z]['mean']
def histp(g,z='macro_f1'):return pc(hist(g,z))
def subset(t):return [k for k in K if k[0] in ('C',t)]
def info(folder):
    global data,S,M,H,raw,proof,F,imgs
    F=folder
    data=read(F/'extended.json')
    S=data['SVHN'];M=data['MNIST'];H=data['history']
    raw=read(F/'analysis.json');proof=read(F/'verification.json')
    imgs={}
def grid(r,c,h=3.25,w=5.1):
    f,a=plt.subplots(r,c,figsize=(c*w,r*h),layout='constrained',squeeze=False)
    return f,a
def finish(id,title,f):
    f.suptitle(f'Рисунок {id}   ·   {title}',size=14,weight='bold')
    file=F/'figures'/f'fig-{id:02}.png'
    f.savefig(file,dpi=135,bbox_inches='tight',pad_inches=.14)
    plt.close(f)
    imgs[id]=(title,file)
def style(ax,title,y='%',x=True):
    ax.set(title=title,ylabel=y)
    if x:ax.set(xticks=X,xticklabels=[fmt(x) for x in X],xlabel='Интенсивность σ')
    ax.grid(axis='y',color='#d9e3eb',alpha=.8)
    ax.set_axisbelow(True)
def curves(id,title,fields,c=2,sets=('SVHN',),types='GM'):
    f,a=grid((len(fields)+c-1)//c,c)
    for ax,(u,label,unit) in zip(a.flat,fields):
        for d in sets:
            for t in types:
                ks=[k for k in subset(t) if u in data[d]['summary'][k]['stats']]
                vals=[data[d]['summary'][k]['stats'][u] for k in ks]
                scale=100 if unit in ('%','п.п.') else 1
                xx=np.array(X[-len(ks):])
                color=lines[t]
                ax.errorbar(xx,[z['mean']*scale for z in vals],yerr=[z['sd']*scale for z in vals],
                    label=(d+' · ' if len(sets)>1 else '')+legend[t],color=color,marker='o' if d=='SVHN' else 's',
                    linestyle='-' if d=='SVHN' else '--',ms=4,capsize=3,lw=1.8,elinewidth=1)
                if ks[0]=='C':
                    ax.errorbar(0,vals[0]['mean']*scale,yerr=vals[0]['sd']*scale,color=lines['C'],fmt='o' if d=='SVHN' else 's',capsize=3,zorder=4)
        style(ax,label,unit)
        if u.startswith('loss'):ax.axhline(0,color='#8998a1',lw=.8)
        if u=='accuracy':ax.axhline(100/3,color='#666',ls=':',lw=1)
        if u=='silent' and sets==('SVHN',):ax.set_ylim(-.1,2)
    a[-1,0].legend(loc='upper left',bbox_to_anchor=(0,-.31),ncol=2,fontsize=8,frameon=False)
    finish(id,title,f)

def heat(ax,arr,cols,rows,title,lo=0,hi=100,cm='Blues',fmtx=None,fs=9):
    b=np.asarray(arr)
    im=ax.imshow(b,cmap=cm,vmin=lo,vmax=hi,aspect='auto')
    ax.set(xticks=range(len(cols)),xticklabels=cols,yticks=range(len(rows)),yticklabels=rows,title=title)
    ax.tick_params(length=0,pad=5)
    for (i,j),q in np.ndenumerate(b):
        rgb=im.cmap(im.norm(q))[:3]
        ax.text(j,i,fmt(q,1) if fmtx is None else fmtx(i,j,q),ha='center',va='center',fontsize=fs,
                color='white' if np.dot(rgb,[.299,.587,.114])<.51 else '#142736')
    return im

def visual_inputs():
    def frame(i,pos,k):
        it=plan['sources'][i]['run']
        pic=rgb[it['test_indices'][pos]]
        if k!='C':
            seed=plan['fields'][i][0]['seed']
            z=p.make_field(seed,(300,32,32,3))[pos]
            pic=p.pixels(pic,'gaussian' if k[0]=='G' else 'multiplicative',int(k[1:])/100,z)[0]
        u,v=p.hog.diag.hog_one(pic,8,visualize=True)
        return pic/255.,v,(u/u.sum()).reshape(9,36)
    plan=read(p.MANIFEST)
    rgb,_=p.load_split('train')
    key='s1-40'
    px=[frame(key,0,k) for k in K]
    src=read(D.parent/'mnist-antonov-noise-expanded-manifest.json')['runs'][0]
    mn=np.fromfile(ROOT/'data/MNIST/raw/t10k-images-idx3-ubyte',np.uint8,offset=16).reshape(-1,28,28)[src['test_indices'][0]]
    f,a=grid(1,4,3.1,2.85)
    for ax,arr,name in zip(a.flat,[mn,*px[0]],['MNIST · 28×28','SVHN · 32×32×3','Линии HOG','9 блоков × 36 долей L1']):
        ax.imshow(arr,cmap='gray' if ax!=a[0,3] else 'viridis',aspect='auto')
        ax.axis('off');ax.set_title(name)
    finish(2,'Два входных представления на реальных кадрах',f)
    f,a=grid(1,4,3.1,2.9)
    for ax,arr,name in zip(a.flat,[*px[0],px[0][2]*3300],['RGB','Градиенты HOG','Доли после L1','Частоты Пуассона, Гц']):
        im=ax.imshow(arr,cmap='inferno' if ax==a[0,1] else 'viridis',aspect='auto')
        ax.axis('off');ax.set_title(name)
        if ax in a[0,2:]:f.colorbar(im,ax=ax,orientation='horizontal',shrink=.82)
    finish(3,'Путь сигнала от пикселей до 324 входов',f)
    vmax=max(q[1].max() for q in px)
    lim=max(abs(q[2]-px[0][2]).max() for q in px)
    for n,t in enumerate('GM',4):
        f,a=grid(3,5,2.25,2.45)
        for col,k in enumerate(subset(t)):
            u,v,b=px[K.index(k)]
            for row,arr in enumerate([u,v,b-px[0][2]]):
                ax=a[row,col]
                if not row:
                    ax.imshow(arr);ax.set_title('Контроль' if k=='C' else 'σ = '+fmt(X[col]),color=lines[k[0]])
                elif row==1:ax.imshow(arr,cmap='inferno',vmin=0,vmax=vmax)
                else:im=ax.imshow(arr,cmap='RdBu_r',vmin=-lim,vmax=lim,aspect='auto')
                if not col:ax.set_ylabel(['RGB','Линии HOG','Δ доли L1'][row])
                ax.set(xticks=[],yticks=[])
        f.colorbar(im,ax=a[-1,:],orientation='horizontal',shrink=.53,label='Изменение доли признака относительно контроля')
        finish(n,legend[t]+' шум до выделения признаков',f)
    f,a=grid(4,3,2.15,3.45)
    for r,(tag,title) in enumerate(zip(['stable','loss','fix','switch'],['Успех 3/3','Потеря','Исправление','Другая ошибка'])):
        item=S['examples'][tag];i=item['id'][:5];pos=item['pos']
        for c,k in enumerate(['C','G30']):
            ax=a[r,c];ax.imshow(frame(i,pos,k)[0]);ax.axis('off')
            ax.set_title(('Чистый' if c==0 else 'Шум')+' → '+str(item[['old','new'][c]]))
        ax=a[r,2];x=np.arange(3)
        for offset,label,col in [(-.18,'before','C'),(.18,'after','G')]:
            ax.bar(x+offset,item[label],.36,color=lines[col])
        ax.set(xticks=x,xticklabels=item['classes'],ylabel='Спайки E',xlabel='Цифра группы')
        ax.set_title(f"{title} · верно {item['truth']} · С{i[1]}")
    finish(18,'Решения при σ = 0,30 · серый контроль и синий шум',f)

def plots():
    (F/'figures').mkdir(exist_ok=True)
    f,a=grid(1,1,4.2,11)
    groups=['gray','a1','normalizednormalized','contrastnormalized','A','B','C','D','E','F','B200','size40','size50']
    ax=a[0,0]
    xx=np.arange(len(groups))
    ax.bar(xx,[hist(z)*100 for z in groups],yerr=[H[z]['macro_f1']['sd']*100 for z in groups],
           capsize=3,color=['#617986']*5+['#008575']+['#617986']*5+['#008575','#617986'])
    ax.set(xticks=xx,xticklabels=['Серый','RGB α₁','Норма','Контраст','A','B','C','D','E','F','B200','B40','B50'])
    style(ax,'Разные выборки · последнее семейство проверено на пяти сериях','Macro F1, %',False)
    finish(1,'Этапы адаптации к SVHN',f)
    visual_inputs()
    q=('accuracy','Accuracy','%');u=('macro_f1','Macro F1','%')
    losses=[('loss_accuracy','Потеря Accuracy','п.п.'),('loss_macro_f1','Потеря Macro F1','п.п.')]
    ret=[('ret_accuracy','Сохранение Accuracy','%'),('ret_macro_f1','Сохранение Macro F1','%'),('above','Остаток сверх ⅓ Accuracy','%')]
    curves(6,'Качество классификации на SVHN',[q,u,('macro_precision','Средняя точность классов','%'),('macro_recall','Средняя полнота классов','%')])
    curves(7,'Парная потеря от собственного контроля',losses)
    curves(8,'Относительная устойчивость SVHN',ret,3)
    f,a=grid(1,2,3.6,5.3)
    for ax,(z,title,_) in zip(a.flat,[q,u]):
        for n,t in enumerate('GM'):
            b=[d['area'][z][t] for d in (M,S)]
            ax.bar(np.arange(2)+.36*(n-.5),[v['mean']*100 for v in b],.35,yerr=[v['sd']*100 for v in b],capsize=4,color=lines[t],label=legend[t])
        ax.set(xticks=[0,1],xticklabels=['MNIST','SVHN'],ylim=(0,110));style(ax,title,'Площадь / 0,30, %',False)
    a[0,0].legend(frameon=False,fontsize=9,ncol=2)
    finish(9,'Среднее качество по диапазону σ',f)
    f,a=grid(2,2)
    for i,t in enumerate('GM'):
        for j,(z,title,_) in enumerate([q,u]):
            ax=a[i,j]
            for l,c in enumerate(palette,1):
                y=[net(l,k,z)*100 for k in subset(t)]
                ax.plot(X,y,color=c,marker='o',label=f'С{l}')
                ax.scatter([0],y[:1],c=lines['C'],s=20,zorder=5)
            ax.set_ylim(0,85);style(ax,legend[t]+' · '+title)
    a[0,0].legend(fontsize=8,frameon=False,ncol=5,loc='lower left')
    finish(10,'Пять обученных сетей',f)
    f,a=grid(2,1,2.65,10)
    for ax,z,title in zip(a.flat,['macro_f1','loss_macro_f1'],['Macro F1, %','Потеря Macro F1, п.п.']):
        heat(ax,[[100*net(i,k,z) for k in K] for i in S['networks']],K,['С'+i for i in S['networks']],title,
             *(() if z=='macro_f1' else (-50,50,'RdBu_r')))
    finish(11,'Исходный уровень и цена шума',f)
    for i,b in S['networks'].items():
        f,a=grid(4,5,2.13,2.45)
        for line,t in enumerate('GM'):
            for col,k in enumerate(subset(t)):
                v=b[k];cl=v['classes'];n=v['n'];counts=np.array(v['cm'])
                if line==1 and col==0:
                    for ax in a[2:,0]:ax.axis('off')
                    a[2,0].text(.5,.5,'Общий контроль\nвверху слева\n\nСтрока — истина\nСтолбец — ответ',ha='center',va='center')
                    a[3,0].text(.5,.5,'Синий · 0…100%\nΔ · −100…+100 п.п.\nКрасный — рост\nСиний — убыль',ha='center',va='center')
                    continue
                ax=a[line*2,col];ax2=a[line*2+1,col]
                heat(ax,counts/n,cl,cl,k+f'  ·  n = {100*n}',fmtx=lambda r,c,x:str(counts[r,c])+'\n'+fmt(x,1)+'%',fs=8)
                ax.title.set_color(lines[k[0]])
                if k=='C':ax2.axis('off');ax2.text(.5,.5,'n на строку\nЧисло и доля\nвнутри строки',ha='center',va='center')
                else:heat(ax2,v['diff'],cl,cl,'Δ к контролю',-100,100,'RdBu_r')
        finish(11+int(i),'С'+i+'   ·   матрицы ответов и изменения по строкам',f)
    f,a=grid(1,2,5.5,6.65)
    for ax,z,title in zip(a.flat,['recall','drop_digit'],['Полнота, %','Потеря полноты, п.п.']):
        heat(ax,[[100*S['digits'][k][str(i)][z] for k in K] for i in range(10)],K,range(10),title,
             *(() if z=='recall' else (-60,60,'RdBu_r')),fs=8)
    finish(17,'Цифры в трёхклассовых задачах',f)

    f,a=grid(1,2,4.35,5.75)
    for ax,t in zip(a.flat,'GM'):
        xx=np.arange(4);bot=np.zeros(4)
        for i,(label,c) in enumerate(zip(['Верно → верно','Потеря','Исправление','Та же ошибка','Другая ошибка'],['#277668','#af3452','#6bcbbb','#94a7b3','#e5ac4a'])):
            ys=np.array([mean(k,'transition')[i]/3 for k in subset(t)[1:]])
            ax.bar(xx,ys,bottom=bot,color=c,label=label)
            bot+=ys
        ax.set(xticks=xx,xticklabels=subset(t)[1:]);style(ax,legend[t],'Доля решений, %',False)
    a[0,0].legend(loc='upper left',bbox_to_anchor=(0,-.14),ncol=3,fontsize=8,frameon=False)
    finish(19,'Баланс исходов для тех же изображений',f)
    curves(20,'Какие решения переживают повторение шума',[('lost','Потери среди верных','%'),('fixed','Исправления среди ошибок','%'),
        ('consistent','Правильно во всех повторах','%'),('unstable','Ответы повторов различаются','%')])
    curves(21,'События в окне 350 мс',[('input','Вход','спайки'),('excitatory','Возбуждение E','спайки'),('inhibitory','Торможение I','спайки')],3)
    curves(22,'Групповая конкуренция',[('ties','Ничьи','%'),('silent','Молчание','%'),('dominance','Самый частый ответ','%'),
         ('target_share','Доля спайков цели','%'),('strict','Строгая победа цели','%'),('gap','Отрыв лидера','спайки')],3)
    curves(23,'Диагностика ожидаемого входа и реальные решения',[('direct_acc','Вход · Accuracy','%'),q,('direct_f1','Вход · Macro F1','%'),u])
    curves(24,'Возмущение до и после HOG',[('rgb_rmse','Среднеквадратичное (RMSE)','уровни RGB'),('rgb_mae','Абсолютное (MAE)','уровни RGB'),
        ('clip_fraction','За пределами шкалы','%'),('hog_l1','Расстояние HOG','L1')])
    curves(25,'Куда перераспределяются частоты',[('peak_hz','Максимум по признакам','Гц'),('freq_sd','Разброс по признакам','Гц'),
        ('orient_l1','Сдвиг по ориентациям','L1'),('block_l1','Сдвиг по блокам','L1')])
    f,a=grid(1,2,3.8,5.7)
    for i,c in enumerate(palette,1):
        for t in 'GM':
            ks=subset(t)[1:]
            a[0,0].plot([net(i,k,'hog_l1') for k in ks],[net(i,k,'loss_macro_f1')*100 for k in ks],
                        color=c,ls='-' if t=='G' else '--',marker='o' if t=='G' else 's',label='С'+str(i) if t=='G' else None)
            a[0,1].plot([net(i,k,'hog_same') for k in ks],[net(i,k,'hog_change') for k in ks],color=c,
                        ls='-' if t=='G' else '--',marker='o' if t=='G' else 's')
    style(a[0,0],'Искажение и качество','Потеря Macro F1, п.п.',False)
    a[0,0].set_xlabel('L1 по всем примерам');a[0,0].legend(fontsize=8,frameon=False,ncol=3,loc='lower right')
    style(a[0,1],'Смена ответа','L1 при смене ответа',False)
    a[0,1].set_xlabel('L1 при том же ответе');a[0,1].plot([.15,.85],[.15,.85],':',color='gray')
    finish(26,'Искажение признаков · круги G и квадраты M',f)
    f,a=grid(2,1,2.7,10)
    for ax,z,title in zip(a.flat,['accuracy','macro_f1'],['Accuracy','Macro F1']):
        heat(ax,[[100*b[k]['sd'][z] for k in K[1:]] for b in S['networks'].values()],K[1:],['С'+i for i in S['networks']],
             title+' · SD трёх полей, п.п.',0,max(b[k]['sd'][u]*100 for b in S['networks'].values() for k in K[1:] for u in names[:2]),'Purples')
    finish(27,'Вариативность при одной обученной сети',f)
    both=('SVHN','MNIST')
    curves(28,'Гауссовский шум · собственный контроль каждого набора',[q,u],sets=both,types='G')
    curves(29,'Мультипликативный шум · масштабирование от середины',[q,u],sets=both,types='M')
    curves(30,'Цена шума в двух задачах',losses,sets=both)
    curves(31,'Сохранение относительно собственной базы',ret,3,sets=both)
    curves(32,'Решения и активность в двух задачах',[('changed','Смена ответа','%'),('excitatory','Спайки E','на кадр'),('ties','Ничьи','%'),('silent','Молчание','%')],sets=both)
    f,a=grid(1,2,3.7,5.55)
    for ax,d in zip(a.flat,['MNIST','SVHN']):
        for l,k in enumerate(['C','G30','M30']):
            st=data[d]['summary'][k]['stats']
            vals=[st[z] for z in names[:2]+['changed']]
            ax.bar(np.arange(3)+.25*(l-1),[100*x['mean'] for x in vals],.24,yerr=[100*x['sd'] for x in vals],
                   capsize=3,color=lines[k[0]],label=k)
        ax.set(xticks=[0,1,2],xticklabels=['Accuracy','Macro F1','Смена ответа'],ylim=(0,110));style(ax,d,'%',False)
    a[0,0].legend(ncol=3,frameon=False)
    finish(33,'При максимальном шуме · качество и стабильность ответов',f)

    f,a=grid(1,2,3.55,5.25)
    for ax,(u,title,_) in zip(a.flat,[q,('macro_f1','Macro F1','%')]):
        lengths=[10,20,30,40,50]
        for i,col in enumerate(palette,1):
            ys=[next(t[u]*100 for t in H['individual']['size'+str(n)] if t['id']==f's{i}-{n}') for n in lengths]
            ax.plot(lengths,ys,marker='o',ms=3,alpha=.72,color=col,label='С'+str(i))
        b=[H['size'+str(n)][u] for n in lengths]
        ax.errorbar(lengths,[t['mean']*100 for t in b],yerr=[t['sd']*100 for t in b],color=lines['C'],lw=2.3,capsize=4,label='Среднее')
        style(ax,title,'%',False);ax.set(xticks=lengths,xlabel='Кадры на цифру',ylim=(20,90))
    a[0,0].legend(ncol=3,loc='lower right',fontsize=8,frameon=False)
    finish(34,'Подтверждающая серия SVHN без шума',f)
    curves(35,'MNIST · пиксельное кодирование',[('accuracy','Accuracy','%'),('macro_f1','Macro F1','%'),('silent','Молчание','%'),('changed','Смена решения · сети 2–5','%')],sets=('MNIST',))

def protocols():
    def triples(g):return ', '.join(digits(x['C']['classes']) for x in g['networks'].values())
    return table('Компонент|MNIST с шумом|SVHN B40 с шумом',[
        ['Источник','Официальные train и test','Раздельные части train, внутренний подтверждающий тест'],
        ['Кадр','28×28, серый, 1 канал','32×32, RGB, 3 канала'],
        ['Вход','Яркости в порядке строк','Градиенты, блоки L2-Hys, L1'],
        ['Частоты','Пиксель / 4 Гц, сумма переменна','3300 hᵢ / Σhⱼ Гц, сумма фиксирована'],
        ['Входы × 30 E','784 × 30 = 23 520 S1','324 × 30 = 9 720 S1'],
        ['Возбуждение / торможение','30 E и 30 I','30 E и 30 I'],
        ['Код и решение','Пуассон, первый максимум','Пуассон, первый максимум'],
        ['Пластичность','STDP+All-LTD, (1, 1) и (1, −1)','Та же, без нормализации весов C'],
        ['Следы pre / post','+0,0005 / −0,000525, 20 мс','+0,0005 / −0,000525, 20 мс'],
        ['Стимул / пауза / шаг','350 / 150 / 0,1 мс','350 / 150 / 0,1 мс'],
        ['Обучение','5 сетей, однократно 3 × 40','5 готовых сетей, однократно 3 × 40'],
        ['Тест на сеть','3 × 100, те же кадры во всех условиях','3 × 100, те же кадры во всех условиях'],
        ['Тройки по порядку',triples(M),triples(S)],
        ['Шум','G и M до частот','G и M до HOG'],
        ['σ и поля','0 один раз, 0,05 / 0,10 / 0,20 / 0,30 по 3','Тот же план с собственными полями'],
        ['Восстановление','После обучения, включая RNG, до прохода','После обучения, включая RNG, до прохода'],
        ['Первичная метрика','Потеря Accuracy','Macro F1']])

def chronology():
    return table('Этап|Проблема|Предположение|Изменение|Наблюдение, %|Вывод|Зачем идти дальше',[
        ['1. MNIST','Переносимость исходного протокола','Важен способ отбора','Две серии по 25','Accuracy '+pc(H['18']['mean'])+' и '+pc(H['41']['mean']),'Есть распознавание','Проверить фотографии'],
        ['2. Серый SVHN','Фон и соседние цифры','Достаточно того же входа','28×28, p/4','Accuracy '+histp('gray','accuracy'),'Близко к ⅓','Проверить масштаб входа'],
        ['3. RGB','Много событий','Сохранить цвет и уменьшить поток','Три α','Лучший F1 '+histp('a1'),'Общего масштаба мало','Убрать зависимость от яркости'],
        ['4. Норма','Разные суммы','Уравнять бюджет','На каждом кадре','F1 '+histp('normalizedcontrol')+' → '+histp('normalizednormalized'),'Связь яркости с E ослабла','Выделить границы'],
        ['5. Контраст','Фон','Важны локальные перепады','Модуль остатка','F1 '+histp('contrastcontrol')+' → '+histp('contrastnormalized'),'Малый сдвиг','Сохранить направления'],
        ['6. HOG','Слабое разделение','Полезна ориентация','Гистограммы','A → B, F1 '+histp('A')+' → '+histp('B'),'Различимая структура','Проверить пластичность'],
        ['7. Варианты','Устойчивость выбора','Помогут иные обновления или объём','C–F и B200','D '+histp('D')+', B200 '+histp('B200'),'Нет однозначной замены B','Зафиксировать B'],
        ['8. 5 × 5','Перенос на новые кадры','Влияет объём','10–50 на цифру','B50 F1 '+histp('size50'),'Лучшее среднее при 50','Сравнять объём с MNIST'],
        ['9. Шум','Стабильность','Важна величина возмущения','G и M на B40','F1 '+pct('G30','macro_f1')+' / '+pct('M30','macro_f1'),'Уязвимость выше при G','Итерация завершена']])
def overview(d='SVHN',ks=None):
    a=data[d]['summary']
    return table('Режим|Accuracy|Macro F1|Macro Precision|Macro Recall|min Recall|Верно|Ошибки',
        [[k,*[get(k,z,d) for z in names],a[k]['correct'],a[k]['errors']] for k in ks or K])
def changes(d):
    return table('Режим|Δ Acc, п.п.|Δ F1, п.п.|Отн. Acc, %|Отн. F1, %|Acc осталось, %|F1 осталось, %|R, %',
        [[k,*[get(k,z,d) for z in ['loss_accuracy','loss_macro_f1','rel_accuracy','rel_macro_f1','ret_accuracy','ret_macro_f1','above']]] for k in K])
def activity(d):
    return table('Режим|Смена, %|E на кадр|Ничьи, %|Молчание, %|Строгая победа, %|Доля цели, %',
        [[k,get(k,'changed',d),pm(data[d]['summary'][k]['stats']['excitatory'],1),*[get(k,z,d) for z in ['ties','silent','strict','target_share']]] for k in K])
def both_table():
    return table('Режим|MNIST Acc|SVHN Acc|MNIST F1|SVHN F1|Смена MNIST 2–5|Смена SVHN',
        [[k,*[get(k,z,d) for z in ('accuracy','macro_f1','changed') for d in ('MNIST','SVHN')]] for k in K])
def area_table():
    return table('Набор|Метрика|G, %|M, %',[[d,z,*[pm(data[d]['area'][m][t]) for t in 'GM']] for d in ('MNIST','SVHN') for m,z in zip(names,['Accuracy','Macro F1'])])
def pairs():
    return table('Метрика|σ|С1|С2|С3|С4|С5|Среднее ± SD, п.п.',
        [[label,fmt(int(k)/100),*map(pc,r['values']),pm(r)] for z,label in zip(names,['Accuracy','Macro F1']) for k,r in S['pair'][z].items()])
def mis(i,k):
    b=S['networks'][i][k];cl=b['classes']
    old=S['networks'][i]['C']['cm']
    cells=[(b['cm'][l][j]/b['n'],b['diff'][l][j],str(x)+'→'+str(y),old[l][j])
           for l,x in enumerate(cl) for j,y in enumerate(cl) if l!=j]
    top=max(cells);up=max(cells,key=lambda x:x[1])
    return [k,top[2]+' ('+fmt(top[0])+'%)',up[2]+' ('+fmt(up[1])+')',
        ', '.join(z for a,_,z,b in cells if a and not b) or '—',', '.join(z for a,_,z,b in cells if b and not a) or '—']
def network(i):
    x=S['networks'][i];cl=x['C']['classes']
    tab=table('Режим|Acc ± SD|F1 ± SD|Δ Acc|Δ F1|min Recall|Ответы по позициям|Ничьи|Молчание',
        [[k,*[pc(b['mean'][z])+(' ± '+pc(b['sd'][z]) if b['sd'] else '') for z in names[:2]],
          *[pc(b['mean'][z]) for z in ['loss_accuracy','loss_macro_f1','min_recall']],seq(b['predictions'],str),
          *[round(b['mean'][z]*300*b['n']) for z in ['ties','silent']]] for k,b in x.items()])
    act=table('Режим|Вход|E|I|Средние E по группам|Доля цели, %|Строгие, %|Доминирование, %',
        [[k,*[fmt(v['mean'][z]) for z in ['input','excitatory','inhibitory']],seq(v['mean']['groups'],fmt),
          *[pc(v['mean'][z]) for z in ['target_share','strict','dominance']]] for k,v in x.items()])
    perclass=table('Режим|Цифра|Precision|Recall|F1|Потеря Recall, п.п.|Верно|Ошибки',
        [[k,c,*[pc(v['mean'][z][l]) for z in ('precision','recall','f1','drop_digit')],v['cm'][l][l],100*v['n']-v['cm'][l][l]]
        for k,v in x.items() for l,c in enumerate(cl)])
    text=[]
    for k in ['G30','M30']:
        delta=x[k]['mean']['drop_digit']
        lo=np.argmin(delta);hi=np.argmax(delta)
        text.append(f'{k}. Меньше всего потеряла по полноте цифра {cl[lo]} ({pc(delta[lo])} п.п.), больше всего — {cl[hi]} ({pc(delta[hi])} п.п.).')
    return '\n\n'.join([' '.join(text),tab,act,table('Режим|Чаще всего|Наибольший сдвиг вверх, п.п.|Новые ошибки|Исчезли',[
        mis(i,k) for k in K[1:]]),perclass])
def digits_table():
    rows=[]
    for d in map(str,range(10)):
        for k in K:
            a=S['digits'][k][d]
            sub=a['networks'];wrong=a['wrong']
            top=', '.join(f'{c} ({v})' for c,v in wrong.items() if v==max(wrong.values()))
            rows.append([d,k,','.join(sub),100*len(sub),*[pc(a[z]) for z in ('precision','recall','f1','drop_digit')],
                        a['correct'],a['errors'],top or '—'])
    return table('Цифра|Режим|Сети|Кадры|P|R|F1|ΔR|Верно|Ошибки|Ошибочный ответ (число)',rows)
def tr(k):
    return np.rint(np.array(mean(k,'transition'))*15).astype(int)
def dist(k,z):return fmt(mean(k,z),3)
def paper():
    parts=[]
    def sec(title,text,fig=None):
        parts.append((title,text.strip(),fig))
    perf=data['performance']
    model=read(p.MANIFEST)
    g=H['gray']
    sec('От регистрации к проверенным данным',f"""
**Вопрос исследования.** Какая часть качества и сколько решений сохраняется, если в уже знакомую процедуру тестирования внести шум? Здесь анализируется адаптация входного представления модели Антонова к SVHN с сохранением исходного механизма локального обучения STDP+All-LTD.

**Ответ.** В пяти задачах при σ = 0,30 Macro F1 снизилась с **{pct('C','macro_f1')}%** до **{pct('G30','macro_f1')}%** при гауссовском и **{pct('M30','macro_f1')}%** при мультипликативном шуме. Первое воздействие почти свело среднее преимущество Accuracy над ⅓ к нулю. Во втором случае распознавание частично сохранилось. Результат относится к цепочке целиком.

**Как читать таблицы.** C — чистый контроль. G и M — гауссовский и мультипликативный шум. Цифры в коде задают сотые доли σ. Например, G05 означает σ = 0,05. Accuracy — доля верных ответов. Precision — доля верных среди названных данной цифрой, Recall — доля найденных среди истинных примеров цифры. F1 = 2TP / (2TP + FP + FN), где TP — верные срабатывания, FP — ложные, FN — пропуски. При отсутствии ответов класса Precision принята равной нулю. Macro означает равный вес каждого из трёх классов. Везде показатели качества приведены в процентах, потери — в процентных пунктах (п.п.), если не указано иное.

**Проверки разделены по источнику доказательств.**

| Источник | Проверка | Итог |
|---|---|---|
| Манифест | SHA-256 файла, внутренняя подпись по хешу, зафиксированные файлы кода, пакеты, порядок задач и seed | {proof['manifest']} |
| Содержимое | Непересекающиеся индексы и RGB, метки, последовательность, по 100 на класс | 5 × 300 различных кадров |
| Повторное получение входов | NumPy PCG64, 15 полей, исходные и изменённые RGB, HOG, частоты и четыре искажения на кадр | Все 125 комплектов совпали по SHA-256 |
| Первичные JSON | 5 + 60 + 60, проверка записей, согласование с журналом и задачами | {len(proof['checks'])} без пропусков, лишних и дублей |
| Состояния | Хеши пяти файлов, квитанций и исходных записей, равенство сохранённых отпечатков восстановления, RNG, весов до и после, признак заморозки | 125 совпадений |
| Счётчики | Перегруппировка 30 E, контроль I, первый максимум, ничьи, молчание, матрицы, независимые формулы метрик против зарегистрированного анализатора | 37 500 ответов, расхождений нет |
| История | Чистые записи, кроме секунд выполнения, итоговые состояния и метрики | 1 500 из 1 500 |
| Журнал | Один старт, 125 выдач, {proof['events']['verified_on_disk']} событий verified_on_disk, complete | Без ошибок, повторных запусков и восстановлений с диска после сбоя |

Сверены байты файлов и зафиксированные контрольные суммы. Хеши фиксируют целостность относительно записанного плана, криптографической подписи автора нет. Восстановление очередей, часов и генератора случайных чисел (RNG) известно по отпечаткам и проверкам координатора при исполнении. В ходе анализа состояния не десериализовались. Проверка не воспроизводит нейронную динамику. Технические прогоны исключены.

Среда регистрации — Python 3.13, NumPy {model['code']['packages']['numpy']}, scikit-image {model['code']['packages']['scikit-image']}. Идентификаторы, seed, полные списки индексов и хеши находятся в манифесте. Отдельные три поля сети используются попарно во всех восьми шумовых условиях.
""")
    sec('От MNIST к фотографиям уличных номеров',f"""
{chronology()}

На MNIST цифра обычно яркая на тёмном фоне. В основном воспроизведении для каждого объёма 10–50 заново выбирали тройку, семена и примеры. В контрольном варианте фиксировали тройку, тест и инициализацию внутри серии, обучающие наборы были вложены. Средние из записей 18 и 41 архивного блокнота относятся к 25 опытам в каждом варианте. В шумовой серии свои пять сетей и свой контроль. Центральное сравнение — потеря относительно собственного контроля.

В SVHN метка относится к центральной цифре. Фон, освещение, соседние символы и полярность контраста варьируют. После перевода в серый и уменьшения до 28×28 фон всё ещё порождает события. За стимул получено в среднем **{fmt(g['inputs']['mean'])} входных спайков**. Для масштаба, средний ожидаемый поток по всему MNIST train при p/4 равен {fmt(mnist_expected())} за 350 мс. Это сравнение измеренного и расчётного порядков величин на разных наборах.

В 25 серых сетях средний вес снизился с {fmt(g['before']['mean'],6)} до {fmt(g['after']['mean'],6)}, нулевых связей {histp('gray','zero')}%. Молчание составило {histp('gray','silent')}%, все ничьи {histp('gray','ties')}%. Нулевой вектор тоже даёт ответ первой группы. Слабые входные связи и одинаковые максимумы позволяют одной группе часто выигрывать без избирательного ответа. Связь с высокой фоновой активностью правдоподобна, вклад каждого механизма отдельно не измерялся.

По горизонтали показаны этапы, высота — средняя Macro F1, отрезки — выборочное SD между сетями (25 для серого, по три в разработке, по пять в подтверждении). Зелёным отмечена конфигурация B на двух выборках. Сравнения A–C, B–F и B40–B200 в разработке используют сопоставленные блоки. Переходы между разными наборами описательны.
""",1)
    sec('Что сохранено от исходной модели',f"""
{protocols()}

На иллюстрации взяты первые тестовые кадры первых сетей каждого датасета. Столбцы справа показывают направления локальных перепадов и вектор долей, развёрнутый по блокам. Переход к фотографиям изменил размерность и число пластичных связей. Полной идентичности архитектур нет.

По исходным определениям в src/snn_parallel/antonov.py, src/hog_model.py и src/rgb_model.py каждый вход связан со всеми E. Три группы по 10 E представляют три цифры. E возбуждает свой I с весом 3. I тормозит остальные E с весом 3/30. Мембранные постоянные E и I равны 100 и 10 мс, рефрактерные периоды 5 и 2 мс, сбросы −65 и −45 мВ, порог I −40 мВ. В обучении E получает значение vt перед предъявлением, в оценке порог −52 мВ. Начальные S1 равномерны на [0, 0,05).

**Локальное обучение.** Следы недавних событий затухают с τ = 20 мс. При входном спайке Apre увеличивается на 0,0005, вес меняется на lr1·Apost. При выходном Apost уменьшается на 0,000525, вес меняется на lr2·Apre. После обновления вес ограничен [0, 0,05]. Целевой класс использует (lr1, lr2) = (1, 1), порядок событий определяет знак STDP. Для остальных (1, −1) оба обновления могут только ослабить связь либо оставить её прежней. Так реализовано All-LTD. Обучение использует метку. При оценке оба коэффициента нулевые. Ответ — цифра первой группы с наибольшим суммарным числом E-спайков за стимул.
""",2)

    sec('От общей яркости к направлению границ',f"""
Масштабы 0,5α₀, α₀ и 2α₀ подбирались для проверки бюджета входных событий, α₀ задавалось отношением средних сумм яркости. В трёх сопоставленных блоках получены Macro F1 {seq([hist(k) for k in ['a1','a2','a3']])}%. При лучшем среднем варианте Accuracy {histp('a1','accuracy')}%. В диагностике RGB яркость менялась между кадрами и предсказывала суммарную активность. Индивидуальная нормализация rᵢ = R·pᵢ/Σp оставила внутри пары одинаковый бюджет и снизила среднюю корреляцию яркости с E с {fmt(hist('normalizedcontrol','brightness'),3)} до {fmt(hist('normalizednormalized','brightness'),3)}. Качество осталось около трети. Локальный контраст |p − GaussianFilter(p)| с σ = 2 пикселя по каналам отдельно подчеркнул края, но не кодировал их направление. В новой парной серии Accuracy изменилась с {histp('contrastcontrol','accuracy')} до {histp('contrastnormalized','accuracy')}%. Этот σ фильтра не связан с интенсивностью тестового шума.

**Как читать HOG.** Histogram of Oriented Gradients — гистограмма направленных градиентов. Для внутренней точки берутся gₓ = p(x+1,y) − p(x−1,y) и gᵧ = p(x,y+1) − p(x,y−1). Из RGB используется канал с максимальным локальным модулем √(gₓ²+gᵧ²). Направление atan2(gᵧ,gₓ) по модулю 180° определяет один из девяти интервалов. Сильные границы дают больший вклад. Поэтому гистограммы различают штрихи и их расположение, сохраняя меньше сведений об абсолютной яркости. Линии на рисунке — условное отображение локальных гистограмм.

Кадр 32×32 даёт 4×4 ячейки по 8×8. Перекрывающиеся блоки 2×2 с шагом в ячейку дают 3×3 позиции и **3·3·2·2·9 = 324** компоненты. L2-Hys нормирует блок, ограничивает крупные компоненты на 0,2 и повторяет нормировку. По итогам диагностики выбраны компактные 324 входа вместо 1 764 у ячейки 4×4. Нормировка L1 делит весь вектор на его сумму. На двух правых панелях одна и та же структура в долях и Гц. За 350 мс ожидается 3300·0,35 = 1155 событий, при шаге 0,1 мс вероятность события на входе равна rᵢ·0,0001.

{table('Вариант разработки|Изменение|Accuracy ± SD|Macro F1 ± SD',[[z,v,pm(H[z]['accuracy']),pm(H[z]['macro_f1'])] for z,v in zip(['A','B','C','D','E','F','B200'],['RGB L1','HOG L1, 40 на цифру','B и нормировка суммы S1 к 8,1','B с целевым lr2 = 1,5','B с нецелевыми (0,5, −0,5)','D вместе с E','B с 200 на цифру'])])}

Вариант D дал малое среднее преимущество над B при парном разбросе {pm(stat([a['macro_f1']-b['macro_f1'] for a,b in zip(H['individual']['D'],H['individual']['B'])]))} п.п. У B200 молчание достигло {histp('B200','silent')}%. Выбрана базовая B без правок пластичности и нормализации весов. Это решение по трём блокам разработки.
""",3)
    sec('Подтверждающая серия и выбор B40',f"""
{table('Кадры на цифру|С1–С5, Accuracy|Accuracy ± SD|Macro F1 ± SD',[[n,seq([r['accuracy'] for r in H['individual']['size'+str(n)]]),pm(H['size'+str(n)]['accuracy']),pm(H['size'+str(n)]['macro_f1'])] for n in range(10,51,10)])}

Цветная линия связывает разные обучения одной серии с общими тестовыми кадрами и вложенными обучающими наборами. Серый показывает среднее ± выборочное SD между пятью сериями. По 25 файлам средняя Accuracy {pc(H['allclean']['mean'])}%. При всех объёмах качество уже заметно выше ⅓, кривые отдельных серий расходятся.

**Почему B40.** Объём обсуждался раньше. Окончательный выбор закреплён после анализа 25 чистых сетей и до шумовых проходов. B50 показала более высокие средние Accuracy и Macro F1. B40 давала содержательное распознавание при тех же 40 кадрах на цифру, что на MNIST. Единый объём исключил разный размер обучения как источник различий между пятью шумовыми сетями. Взяты все пять B40 без отбора по точности и дообучения. Шум сравнивался с тем же выученным состоянием. Выбор ограничивает перенос выводов на другие объёмы. Шумоустойчивость B50 неизвестна.
""",34)
    sec('Гауссовское возмущение до HOG',f"""
Для каждого RGB-компонента p ∈ [0,255] вычисляется x = p/127,5 − 1. При z ∼ N(0,1) применяется **y = clip(x + σz, −1, 1)**. Возврат p′ = 127,5(y+1) сохраняет вещественные значения без округления. До ограничения стандартное отклонение равно 127,5σ уровня RGB. Ограничение оставляет допустимую яркость и меняет распределение около границ. Чистый массив проходит без преобразования.

Показан кадр SVHN train № {model['sources']['s1-40']['run']['test_indices'][0]}, первый по порядку С1, повтор 1. Сверху идут исходник и четыре искажения одного поля. В середине усиливаются линии в фоне. Нижняя карта показывает долю компоненты HOG после L1 минус чистую долю, в 9 строках по 36 компонент. Красный означает приток, синий убыль. Шкалы одинаковы на двух рисунках. Это иллюстрация действия преобразования на один кадр.
""",4)
    sec('Мультипликативное возмущение и парный дизайн',f"""
Используется **y = clip(x(1 + σz), −1, 1)**. Перед ограничением p′ − p = (p − 127,5)σz, поэтому средние тона меняются мало, а тёмные и светлые сильнее. При одинаковом σ масштаб сдвига зависит от |p − 127,5| и не превосходит гауссовский для данного компонента до клиппинга. На том же кадре видны более слабая перестройка фона и меньшие изменения карты. Это различие в дозе воздействия нужно учитывать при сравнении.

{table('Сеть|Группы|Seed|Чистый тест|Шумовые предъявления',[[i,digits(b['run']['classes']),b['run']['seed'],len(b['run']['test_indices']),24*len(b['run']['test_indices'])] for i,b in model['sources'].items()])}

Подтверждающий тест внутри SVHN train составлен из 1 400 резервных кадров и 100 дополнительных для цифры 2. Совпадений между сетями нет. Пять новых чистых и 2 × 4 × 3 × 5 шумовых проходов дают 37 500 предъявлений одних и тех же 1 500 кадров. Обучение велось только на чистых изображениях. Для сети и номера повтора одно поле PCG64 на весь массив 300×32×32×3 общее для восьми воздействий. RNG поля отделён от RNG динамики. Перед проходом восстанавливаются веса, динамика, очереди, часы и RNG. Между изображениями сброса нет. Поэтому ответ может зависеть от предыдущих стимулов.
""",5)
    sec('Качество классификации и межсетевая вариативность',f"""
Сначала метрики рассчитаны для каждого прохода. Три значения усреднены внутри обученной сети, затем взяты среднее и выборочное SD пяти сетевых оценок с делителем 4. Один чистый проход образует контроль. SD на графиках описывает различия сетей и классов, не задаёт доверительный интервал. Зависимые поля и кадры не увеличивают число обученных сетей. При 100 положительных примерах каждого класса Accuracy точно совпадает с Macro Recall. Минимальный Recall выбран в каждом проходе до усреднения.

{overview()}

Пунктир ⅓ на панели Accuracy — ориентир равномерного угадывания. Macro F1 не имеет универсальной базы ⅓. Слева направо обе средние убывают на всех шагах обоих шумов. При σ = 0,05 потери Macro F1 равны {pct('G05','loss_macro_f1')} и {pct('M05','loss_macro_f1')} п.п. Сближение Accuracy при сильном G с ⅓ сопровождается резким падением худшей полноты. Наибольшая потеря у G30. В M30 сохраняется заметная часть классификации, с сильной зависимостью от сети.

**Распределения по сетям.** Каждая строка представляет условие, в ячейках медиана [минимум…максимум]. Числители в таблице выше суммируют 1 500 либо 4 500 решений.

{table('Режим|Accuracy|Macro F1|Macro P|Macro R|min R',[[k,*[pc(b['stats'][z]['median'])+' ['+pc(b['stats'][z]['low'])+'…'+pc(b['stats'][z]['high'])+']' for z in names]] for k,b in S['summary'].items()])}
""",6)
    for t,kk in [('C',['C']),('G',K[1:5]),('M',K[5:])]:
        sec(legend[t]+' · результаты отдельных условий',overview('SVHN',kk)+'\n\n'+table('Режим|Сеть|Верно|Ошибки|Macro P|Macro R|Macro F1|SD F1 полей|min Recall',[[k,i,b['correct'],b['errors'],*[pc(b['mean'][z]) for z in ('macro_precision','macro_recall','macro_f1')],pc(b['sd']['macro_f1']) if b['sd'] else '—',pc(b['mean']['min_recall'])] for k in kk for i,u in S['networks'].items() for b in [u[k]]]))
    sec('Парные потери и различие G и M',f"""
Потеря Δ = контроль − шум. Положительные значения показывают ухудшение, отрицательные — улучшение. На рисунке сравнивайте высоту над нулём для одного σ. В таблице относительная потеря равна 100Δ / контроль. Сначала берутся индивидуальные отношения, затем их среднее и SD.

{changes('SVHN')}

**Насколько потеря G превышает M.** Внутри сети ΔG − ΔM = M − G в п.п., поля совпадают. Разрыв максимален при σ = 0,10 для обеих метрик. При σ = 0,30 он уменьшается, поскольку качество при M продолжает падать. Это не восстановление при G.

{pairs()}
""",7)
    sec('Исследовательские меры сохранения',f"""
Сохранение метрики — 100 M(σ)/M(0). Для Accuracy дополнительно R = 100 (A(σ)−⅓)/(A(0)−⅓). Левая панель учитывает полную точность, правая выделяет превышение над уровнем угадывания. При G30 сохранено {pct('G30','ret_accuracy')}% исходной Accuracy, но только {pct('G30','above')}% исходного превышения над ⅓. Для M30 это {pct('M30','ret_accuracy')}% и {pct('M30','above')}%. Индивидуальные отношения не ограничивались диапазоном от 0 до 100%. При малом знаменателе R нестабилен. Его нельзя переносить на Macro F1 автоматически. Расхождение с отношением двух групповых средних закономерно.

{table('Сеть|Условие|Сохранено Acc, %|Сохранено F1, %|R, %|SD Accuracy, п.п.|SD F1, п.п.',
    [[i,k,*[pc(v['mean'][z]) for z in ['ret_accuracy','ret_macro_f1','above']],*[pc(v['sd'][z]) for z in names[:2]]] for i,series in S['networks'].items() for k,v in series.items() if k!='C'])}
""",8)
    sec('Исследовательская площадь на интервале от 0 до 0,30',f"""
Для каждой сети и типа шума взята сумма трапеций Σ(σᵢ₊₁−σᵢ)(Mᵢ₊₁+Mᵢ)/2, делённая на 0,30. Интервалы 0,10 имеют вдвое больший вес, чем 0,05. Это среднее по равномерной шкале интенсивности при линейной интерполяции между наблюдениями.

{area_table()}

На SVHN оранжевые столбцы выше синих для обеих метрик. На MNIST они близки. Высота зависит и от исходной классификации. Это описание сетки, без экстраполяции к более сильному шуму.
""",9)
    sec('Пять сетей при общем плане',f"""
Верхние панели — G, нижние — M. Каждая линия следует одной обученной сети. С2 лидирует в контроле. При G30 по Accuracy лидирует С4, по Macro F1 — С2. При M30 С2 лидирует по обеим метрикам. С1 начинается с более низкой Accuracy и теряет меньше остальных. С3 почти перестаёт разделять классы. На M05 у С1 растут обе метрики, при G05 у неё слегка растёт F1, Accuracy немного снижается. Поэтому монотонность средних не описывает каждую сеть.

{table('Сеть|Цифры|Контроль|G05|G10|G20|G30|M05|M10|M20|M30',[[i,digits(v['C']['classes']),*[seq([net(i,k),net(i,k,'macro_f1')]) for k in K]] for i,v in S['networks'].items()])}

В каждой ячейке Accuracy / Macro F1. Одинаковый цвет связывает серию с соответствующим объёмом на рис. 34.
""",10)
    cr=lambda k:fmt(corr([net(i,'C') for i in S['networks']],[net(i,k,'loss_accuracy') for i in S['networks']]),3)
    sec('Итоговый уровень и величина потери',f"""
Верхняя карта показывает уровень, нижняя показывает потери с нулём в центре шкалы. Худшие потери F1 при G30 и M30 у С3. Наибольшие потери Accuracy при G30 у С2 и при M30 у С3. Малую потерю С1 нужно читать вместе с её исходной Accuracy {pc(net(1,'C'))}%. Описательная корреляция Пирсона между исходной Accuracy и её потерей равна {cr('G30')} при G30 и {cr('M30')} при M30. Исходный уровень входит в оба числа. При n = 5 и сжатии итоговых оценок около ⅓ это не доказывает особую уязвимость лучших сетей.

**Далее приведены 45 матриц и 40 изменений.** Строки соответствуют истинным цифрам, столбцы — ответам. В каждой ячейке указаны абсолютное число и процент строки. Контроль имеет 100 ответов на строку, шум — 300 на те же 100 кадров. Шкалы 0–100% и ±100 п.п. Разность для матриц равна шум минус контроль, поэтому положительное изменение вне диагонали означает рост ошибки. В таблицах Δ качества имеет обратный знак. Поклассовые P и F1 усреднялись по проходам и могут отличаться от расчёта по объединённой матрице.
""",11)
    for i,desc in enumerate(['Пятёрка часта уже в контроле. При G30 особенно снижается полнота четвёрки. Рост полноты тройки не компенсирует эту потерю.',
        'При сильном G наиболее заметен уход шестёрок в соседние ответы. При M семёрка сохраняет больше верных ответов.',
        f'При G30 ответ «2» дан {S["networks"]["3"]["G30"]["predictions"][2]} раз из 900. Одновременно исчезают верные единицы. Распознавание двух остальных классов почти утрачено.',
        'Уже в контроле восьмёрку часто принимают за единицу. С усилением шума растёт также путаница восьмёрки с пятёркой.',
        'Растёт частота ответа «3». Цена видна на строках нуля и девятки. Улучшение полноты тройки здесь не означает лучшего разделения классов.'],1):
        sec('Сеть С'+str(i)+' · '+digits(S['networks'][str(i)]['C']['classes']),desc+'\n\nРазброс в первой таблице — SD между тремя полями данной сети, в контроле не определён. Ответы и спайки перечислены в порядке групп. Изменения появления и исчезновения относятся к нулевой ячейке матрицы.\n\n'+network(str(i)),11+i)
    def dr(d):return seq([S['digits'][k][str(d)]['recall'] for k in ['C','G30','M30']])
    sec('Полнота и ошибки отдельных цифр',f"""
Читайте строки по горизонтали. На правой карте красный означает убыль полноты. В порядке C / G30 / M30 полнота нуля равна {dr(0)}%, шестёрки {dr(6)}%, восьмёрки {dr(8)}%. Восьмёрка уже слаба в чистом контроле С4 и остаётся уязвимой. Самую большую потерю при обоих максимальных воздействиях показывает ноль. Пятёрка относительно устойчива при M ({dr(5)}%). Рост у тройки и двойки требует проверки Precision. У двойки при G30 Precision всего {pc(S['digits']['G30']['2']['precision'])}% при полной Recall.

У каждой цифры один или два контекста. По 100 исходных кадров на сеть и равные веса сетей после усреднения полей. Конкуренты указаны в заголовках сетей выше. Частая ошибка определяется по суммарным количествам. Смена классов-конкурентов и весов смешана со свойствами цифр. Объединение не создаёт десятиклассовую задачу.

{digits_table()}
""",17)

    sec('От изображения к конкретному ответу',f"""
Для каждого из четырёх исходов выбран первый подходящий пример G30, повтор 1, в порядке С1–С5 и исходного теста. Для устойчивого успеха дополнительно потребовался верный ответ во всех трёх повторах. Правило отбора задано для иллюстрации после эксперимента. Высота столбца справа — число E-спайков соответствующей группы. Даже при похожем суммарном числе событий может смениться максимум.

{table('Исход|Проход|Индекс train|Истина|Ответ C → G|Порядок|Спайки C|Спайки G',[[label,b['id'],model['sources'][b['id'][:5]]['run']['test_indices'][b['pos']],b['truth'],str(b['old'])+' → '+str(b['new']),digits(b['classes']),digits(b['before']),digits(b['after'])] for tag,label in zip(['stable','loss','fix','switch'],['Успех','Потеря','Исправление','Другая ошибка']) for b in [S['examples'][tag]]])}

Эти случаи показывают механизмы учёта. Частоты исходов определяются всеми предсказаниями.
""",18)
    sec('Какие решения изменились',f"""
На диаграмме суммарные доли 4 500 пар в каждом условии. Это состав всех зарегистрированных ответов. Межсетевой разброс доли смены приведён в таблице. Зелёная нижняя часть — верно оба раза, красная — потеря. Отдельно выделены исправления и две разновидности неудачи. Последняя категория важна, поскольку смена одной ошибки на другую не отражается в Accuracy.

{table('Режим|Верно оба|Потери|Исправления|Ошибка оба|Та же ошибка|Иная ошибка|Без смены, %|Смена, %',[[k,*a[:3],sum(a[3:]),*a[3:],pc(1-mean(k,'changed')),get(k,'changed')] for k in K[1:] for a in [tr(k)]])}

Тождество ΔAccuracy = (потери − исправления) / N проверено в каждом проходе. Например, для M05 ({tr('M05')[1]} − {tr('M05')[2]}) / 4500 даёт потерю {pct('M05','loss_accuracy')} п.п., хотя изменилось {pct('M05','changed')}% ответов. В этом смысле стабильный средний показатель может скрывать разные ошибки.
""",19)
    sec('Условные вероятности и три реализации',f"""
{table('Режим|Сохранено верных, %|Потеряно верных, %|Исправлено ошибок, %|Верно 3/3, %|Разные ответы, %|Совпали 3/3 из 1500',
    [[k,*[get(k,z) for z in ['retain_correct','lost','fixed','consistent','unstable']],round(5*mean(k,'unanimous'))] for k in K[1:]])}

В каждой сети первые две доли имеют знаменатель 3 × число исходно правильных, третья — 3 × число исходных ошибок. Сверху графики показывают потерю и исправление, снизу — доли среди 300 уникальных кадров сети. В контроле одна реализация и тривиальное совпадение с собой. Средние условных вероятностей дают одинаковый вес сетям. В G30 ответ меняется относительно контроля чаще, чем в M30, однако между полями нестабильность составляет {pct('G30','unstable')}% и {pct('M30','unstable')}%. Устойчивый неверный ответ тоже даёт совпадение трёх повторов.
""",20)
    sec('Спайки за время предъявления',f"""
{table('Режим|Вход|Возбуждающие E|Тормозные I|Ничьи, число|Молчание, число',
    [[k,*[pm(b['stats'][z],1) for z in ['input','excitatory','inhibitory']],b['ties'],b['silent']] for k,b in S['summary'].items()])}

Оси панелей различны. Вход колеблется около ожидаемых 1155 событий, абсолютный рост E и I значительно больше. При G30 E меняется с {fmt(mean('C','excitatory'))} до {fmt(mean('G30','excitatory'))}, I с {fmt(mean('C','inhibitory'))} до {fmt(mean('G30','inhibitory'))}. Одновременное падение F1 исключает объяснение сильной потери простым отсутствием событий. Анализ касается окна стимула без паузы.
""",21)
    sec('Избирательность, ничьи и позиция ответа',f"""
{activity('SVHN')}

{table('Режим|Макс. доля ответа, %|Отрыв, спайки|Ответ №1, %|№1 из ничьих, %|№1 без ничьих, %',
    [[k,get(k,'dominance'),pm(b['stats']['gap'],1),*[pct(k,z) for z in ['first','first_tie','first_unique']]] for k,b in S['summary'].items()])}

Доля цели — сумма спайков группы истинной цифры, делённая на сумму E за проход. Строгая победа требует превышения обеих остальных групп. При G30 доля цели приблизилась к трети, строгие победы снизились до {pct('G30','strict')}%, хотя отрыв лидера вырос. Победитель чаще принадлежит одной группе и реже соответствует изображению. Молчания нет. Доля всех предъявлений, в которых первая группа выиграла за счёт ничьей, изменилась с {pct('C','first_tie')} до {pct('G30','first_tie')}%. Позиционное правило влияет на ответы, но не объясняет почти постоянный выбор третьей группы в С3.

{table('Режим|Отрыв C при смене / без|Перераспределение при смене / без|Одинаковая сумма E|Из них сменили ответ',
    [[k,seq([mean(k,z) for z in ['gap_change','gap_same']],fmt),seq([mean(k,z) for z in ['tv_change','tv_same']],pc)+'%',round(15*mean(k,'equal_E')),round(15*mean(k,'equal_E_change'))] for k in K[1:]])}

Перераспределение — половина суммы модулей разностей долей трёх групп, усреднённая внутри каждой подгруппы прохода и затем по сетям. На кадрах со сменой ответа средний исходный отрыв меньше, чем на кадрах с тем же ответом. Даже при точно одинаковой сумме E часть ответов изменилась. Числа справа относятся к парам предъявлений. Наличие связи не устанавливает причинность.
""",22)
    sec('Ожидаемый прямой вход',f"""
{table('Режим|Вход Acc|Спайки Acc|Вход F1|Спайки F1',[[k,*[get(k,z) for z in ['direct_acc','accuracy','direct_f1','macro_f1']]] for k in K])}

Слева диагностическое решение по наибольшей средней взвешенной сумме 0,35·Σ wᵢrᵢ по десяти нейронам группы, справа фактический ответ. Уже до динамического ответа прямой вход теряет различимость. При G30 его Accuracy немного выше спайковой, но F1 ниже. Совпадения рангов по одной метрике недостаточно. Прямой вход служит диагностикой, все основные выводы основаны на зарегистрированном спайковом решении.
""",23)
    sec('Реальный размер возмущения',f"""
{table('Режим|RMSE|MAE|Клиппинг, %|HOG L1|L1 при смене|L1 без смены|L1 при потере|L1 при сохранении верного',
     [[k,fmt(mean(k,'rgb_rmse')),fmt(mean(k,'rgb_mae')),pct(k,'clip_fraction'),dist(k,'hog_l1'),*[dist(k,z) if k!='C' else '—' for z in ['hog_change','hog_same','hog_loss','hog_keep']]] for k in K])}

RMSE — корень среднего квадрата сдвига RGB на кадре, MAE — среднее абсолютное изменение. Усреднялись уже покадровые значения на шкале 0–255. Клиппинг — доля компонент за границами до ограничения. Все четыре панели показывают, что одинаковая σ не выравнивает реальную дозу. Сравните HOG L1 для G10 и M30 ({dist('G10','hog_l1')} и {dist('M30','hog_l1')}). Даже близкие средние расстояния не делают условия идентичными.
""",24)
    sec('Перераспределение входных частот',f"""
{table('Режим|Пик, Гц|SD частот, Гц|Сдвиг ориентаций L1|Сдвиг блоков L1|Расстояние частот, Гц',
    [[k,*[dist(k,z) for z in ['peak_hz','freq_sd','orient_l1','block_l1']],fmt(3300*mean(k,'hog_l1'))] for k in K])}

Пик и SD здесь вычислены по 324 координатам каждого кадра, затем усреднены. Полосы обозначают межсетевое SD. На нижних панелях показаны расстояния между распределениями после суммирования по всем индексам, кроме ориентации или позиции блока. Перекрытия сохранены. Сумма 3300 Гц фиксирована, а сумма абсолютных изменений равна 3300·L1. Пики сглаживаются, суммарные доли ориентаций сдвигаются сильнее долей блоков. Это согласуется с появлением границ в фоне, но само по себе не измеряет полезность каждого признака.
""",25)
    sec('Связь HOG с качеством и сменой решения',f"""
Левый график связывает сетевые средние расстояния и потери. Точки одного цвета принадлежат одной сети. Справа сравниваются условные средние L1 при сохранении и смене ответа. Выше диагонали искажение больше для изменившихся ответов. Цвета те же, что на рис. 10. Условия зависимы.

{table('Сеть|r(L1, ΔF1) G / M|r(E, F1) G / M|L1 смена > без смены, из 8',
    [[i,*[seq([corr([b[k]['mean'][x] for k in subset(t)],[b[k]['mean'][z] for k in subset(t)]) for t in 'GM'],lambda a:fmt(a,3)) for x,z in [('hog_l1','loss_macro_f1'),('excitatory','macro_f1')]],sum(b[k]['mean']['hog_change']>b[k]['mean']['hog_same'] for k in K[1:])] for i,b in S['networks'].items()])}

Каждый r Пирсона описывает пять точек одной кривой с контролем. По мере роста σ искажение и потеря обычно нарастают совместно. При G30 среднее L1 на сменившихся ответах {dist('G30','hog_change')}, на неизменных {dist('G30','hog_same')}. Различие невелико по сравнению с общим сдвигом. Общий фактор σ, разные исходные кадры, отрыв групп и предыстория не позволяют приписать потерю одному HOG.
""",26)
    sec('Разброс между реализациями шума',f"""
Цветом показано выборочное SD трёх метрик прохода одной сети при фиксированной σ. Насыщенная ячейка означает зависимость от конкретного поля. В чистом контроле внутрисетевое SD не определено.

{table('Условие|SD Acc между сетями|Среднее SD Acc полей|SD F1 между сетями|Среднее SD F1 полей',
    [[k,*[pc(v) for z in names[:2] for v in [S['summary'][k]['stats'][z]['sd'],np.mean([b[k]['sd'][z] for b in S['networks'].values()])]]] for k in K[1:]])}

В G30 межсетевой разброс Accuracy сжимается, но низкая вариативность около трети не равна надёжности. SD трёх реализаций само оценивается неточно.
""",27)
    sec('Сравнительный анализ шумоустойчивости спайковой нейронной сети с локальным обучением STDP+All-LTD на датасетах MNIST и SVHN',f"""
{protocols()}

{both_table()}

Единица анализа — одна сеть. На каждом наборе по пять сетей, без соответствия по номерам между наборами. В MNIST на 1 500 тестовых позиций приходится {len(set(i for r in read(D.parent/'mnist-antonov-noise-expanded-manifest.json')['runs'] for i in r['test_indices']))} разных индексов. Часть тестовых кадров повторяется между сетями. В SVHN все 1 500 различны. На рис. 28–32 сплошные линии с кругами обозначают SVHN, пунктир с квадратами — MNIST. Общая σ сравнивает параметры генератора. Реальные возмущения отличаются. Для MNIST из 125 матриц заново рассчитана Macro F1, включая первую сеть. Первая сеть была известна до расширения набора. Её индивидуальных предсказаний нет.

При G05 средняя Accuracy MNIST растёт до {pct('G05','accuracy','MNIST')}%, а SVHN падает до {pct('G05')}%. Исходные точки {pct('C','accuracy','MNIST')} и {pct('C')}% взяты именно из шумовых серий. Воспроизведение MNIST ({pc(H['18']['mean'])}%), все 25 чистых SVHN ({pc(H['allclean']['mean'])}%) и B50 ({histp('size50','accuracy')}%) относятся к другим совокупностям.
""",28)
    sec('Мультипликативный шум в двух задачах',f"""
{overview('MNIST')}

При M05 на MNIST повышаются обе метрики. На SVHN средняя F1 уже снижается. При M30 на MNIST почти сохраняется Accuracy, а Macro F1 падает на {pct('M30','loss_macro_f1','MNIST')} п.п. Показатели учитывают дисбаланс ответов по-разному. При центрированном M тёмный фон MNIST также подвержен сильному возмущению, так как он далёк от 127,5.
""",29)
    sec('Потери MNIST и сопоставление масштаба',f"""
{changes('MNIST')}

Ноль означает уровень собственного чистого контроля. На MNIST слабый шум приводит к отрицательным потерям. На G20 и M20 знак изменения Accuracy и F1 расходится. На SVHN потери растут существенно сильнее. При одинаковом числе кадров сохраняются различия исходного качества, частот, классов, числа синапсов и способа выделения теста. Междатасетный парный тест не применялся.
""",30)
    sec('Насколько сохраняется превышение над угадыванием',f"""
На G30 среднее индивидуальное R равно {pct('G30','above','MNIST')}% для MNIST и {pct('G30','above')}% для SVHN. На M30 — {pct('M30','above','MNIST')}% и {pct('M30','above')}%. Таким образом, главный контраст сохраняется и после учёта разных начальных уровней. Сравнение не разделяет вклад датасета и обработки. Сводные площади приведены на рис. 9.
""",31)
    sec('Поведение ответов и спайков MNIST',f"""
{activity('MNIST')}

Смена, E, строгие победы и доля цели для MNIST доступны по четырём сетям, ничьи и молчание — по пяти. Для SVHN все панели используют пять сетей. Частота смены считается относительно чистого ответа на том же кадре. При G30 доля изменившихся на MNIST {pct('G30','changed','MNIST')}%, на SVHN {pct('G30','changed')}%. На MNIST рост E сопровождает выход из молчания, на SVHN молчания нет уже в контроле. Это существенное различие механизмов, совместимых с наблюдениями.
""",32)
    sec('Почему слабый шум на MNIST заслуживает оговорки',f"""
Обратите внимание на одновременное уменьшение молчания с {pct('C','silent','MNIST')} до {pct('G05','silent','MNIST')}% и повышение Accuracy до {pct('G05','accuracy','MNIST')}% при G05. Пиксельное кодирование без фиксации суммы частот позволяет фону дополнительно возбуждать сеть. Это рабочая гипотеза о части прироста. Совместное изменение не доказывает полезность шума как общего правила. В частности, стабильная средняя Accuracy сочетается с изменением отдельных решений.
""",35)
    sec('Вычислительная стоимость',f"""
Координатор PID {proof['status']['pid']}, {proof['status']['workers']} процессов. Зафиксировано **{fmt(perf['elapsed_s'],3)} с** ({duration(perf['elapsed_s'])}), {fmt(perf['elapsed_s']/3600)} ч в пределах прогноза 2,5–3,3 ч. Один непрерывный сеанс. Производительность {fmt(perf['throughput'],3)} предъявления/с, в среднем по календарному времени {fmt(perf['elapsed_s']/125)} с на проход и {fmt(1/perf['throughput'],3)} с на предъявление.

Сумма длительностей задач {fmt(perf['worker_s'])} с, собственно тестов {fmt(perf['test_s'])} с. Средняя длительность задачи {fmt(perf['mean_pass'])} с, теста {fmt(perf['test_s']/125)} с, оценка кадра внутри теста {fmt(perf['mean_frame'],3)} с. Это перекрывающиеся интервалы, без измерения времени последовательного запуска ускорение не установлено.

По {perf['samples_count']} замерам, включая {perf['partial_count']} частичных, среднее с весом длительности интервала и пик дерева процессов {fmt(perf['mean_cpu_pct'])} / {fmt(perf['peak_cpu_pct'])}% от {perf['logical']} логических процессоров. Система {fmt(perf['mean_system_cpu_pct'])} / {fmt(perf['system_cpu_pct']['peak'])}%. Суммарный RSS до {fmt(perf['peak_rss_mib'])} МиБ, доступно минимум {fmt(perf['min_available_mib'])} МиБ. Общие страницы могут учитываться несколько раз. Для {perf['temperature']['readings']} разных временных меток ACPI THM0 диапазон {fmt(perf['temp_min'])}–{fmt(perf['temperature']['peak_celsius'])} °C, среднее {fmt(perf['temp_mean'])}, последнее {fmt(perf['temperature']['celsius'])}. Температура ядер недоступна. Краткие пики между измерениями могли быть пропущены.
""")
    sec('Итоговые выводы для диссертации',f"""
**Измерено.** При увеличении σ от нуля до 0,30 в пяти трёхклассовых задачах SVHN средняя потеря Macro F1 составила {get('G30','loss_macro_f1')} п.п. при G и {get('M30','loss_macro_f1')} п.п. при M. Средняя Accuracy оказалась на {pc(mean('G30')-1/3)} и {pc(mean('M30')-1/3)} п.п. выше ⅓. Слабый шум не дал общего улучшения на SVHN, хотя отдельные показатели С1 росли. На MNIST наблюдались и небольшой прирост при слабом шуме, и малая конечная потеря Accuracy.

**Интерпретация.** При максимальном G остаются отдельные различия по классам, но практически исчезает средний запас точности. При M распознавание частично сохраняется, особенно у С2 и С4. Большая доля ответов меняется даже при умеренном падении средней. Снижение избирательности при росте E существенно для описания эффекта. При σ = 0,30 потеря Macro F1 положительна у всех пяти сетей для обоих шумов. Это согласованность направления в наблюдаемой выборке. Карта ответов С3 предостерегает от оценки по полноте одной цифры.

**Рабочая гипотеза.** Гауссовское возмущение сильнее искажает направления границ и распределение частот. Фиксированный бюджет ограничивает сумму, но не сохраняет пространственную структуру. Высокая чувствительность к шуму могла формироваться как до нейронной динамики, так и при конкуренции групп. Независимые вклады выделить нельзя.

**Границы.** Пять сетей, разные задачи по три цифры, три поля, связанный порядок изображений, повторное использование внутреннего теста, выбор B40 после чистых оценок и единственная сетка σ. Средние описывают реализованные выборки. Нет оснований объявлять доказанным универсальное преимущество спайковой обработки, переносить результат на другие задачи, приписывать его только HOG или правилу STDP+All-LTD. Отсутствие наблюдаемого среднего улучшения не исключает эффект в других условиях.

**Возможное продолжение.** Разделить вклад величины RGB-искажения и перераспределения признаков могли бы сопоставимые по искажению условия и новые независимые тройки. Это направления проверки гипотез, без согласованного нового запуска. Текущая итерация STDP+All-LTD завершена.
""",33)
    return parts

def mnist_expected():
    return np.fromfile(ROOT/'data/MNIST/raw/train-images-idx3-ubyte',np.uint8,offset=16).sum()/60000/4*.35
def duration(s):
    v=round(s)
    return f'{v//3600:02}:{v//60%60:02}:{v%60:02}'


def talk():
    g='G30';m='M30';z='macro_f1'
    a=mean('C')
    def trio(u):return seq([mean(k,u) for k in ['C',g,m]])
    def recalls(d):return seq([S['digits'][k][str(d)]['recall'] for k in ['C',g,m]])
    return [
    ('Цель текущего исследования',33,
    f'По пять обученных сетей, по 125 проходов на каждом наборе. В каждой из двух панелей серый столбец задаёт собственный уровень до искажения. Крайняя правая группа столбцов показывает смену решения относительно исходного. Accuracy в контроле составляет {pct("C","accuracy","MNIST")}% на MNIST и {pc(a)}% на SVHN.',
    'Я исследовал, какую часть распознавания сохраняет одна и та же обученная сеть, если меняется только её тестовый вход. Для этого я отдельно проверил общую долю верных ответов и судьбу ответа на каждое изображение.'),
    ('Исходная модель Антонова и механизм STDP+All-LTD',2,
    'Слева на рисунке 784 интенсивности MNIST, каждая задаёт частоту пуассоновского входа. За ним 30 возбуждающих и 30 тормозных нейронов. Каждую цифру представляет десятка возбуждающих нейронов. Справа показан будущий вариант входа.',
    'Правильную группу задаёт метка. В ней близкие по времени события могут усиливать или ослаблять связь. В остальных группах действует только ослабление. На тесте веса зафиксированы. Я подсчитываю спайки каждой десятки за 350 мс и выбираю первую группу с максимальной суммой.'),
    ('Воспроизведение исходного эксперимента на MNIST',2,
    f'На тёмном фоне яркий штрих порождает больше входных событий. При 10–50 кадрах на цифру средняя Accuracy в 25 основных опытах составила {pc(H["18"]["mean"])}%, в 25 контрольных — {pc(H["41"]["mean"])}%. Справа на рисунке видна сложность переноса этой схемы на фотографию.',
    'В основной серии вместе с объёмом менялись и примеры, и классы. В контрольной серии я фиксировал тройку, тест и начальный seed, а обучающие наборы были вложены. Эти пятьдесят измерений показывают исходную работоспособность. Для шума потребовался собственный контроль.'),
    ('Результаты исследования MNIST с искусственным шумом',35,
    f'Верхние кривые показывают среднее качество. На σ = 0,05 Accuracy достигла {pct("G05","accuracy","MNIST")}% и {pct("M05","accuracy","MNIST")}%. На σ = 0,30 потери равны {pct(g,"loss_accuracy","MNIST")} и {pct(m,"loss_accuracy","MNIST")} п.п. Снизу показаны молчание пяти сетей и смена ответов четырёх.',
    'Слабый шум сопровождался выходом части изображений из молчания. Это может объяснить некоторое улучшение. Однако даже почти прежняя точность при сильном воздействии допускает замену правильных и ошибочных ответов.'),
    ('Первоначальный перенос модели на SVHN',1,
    f'Первый столбец показывает Macro F1 серого входа {histp("gray")}%. Accuracy составила {histp("gray","accuracy")}% на 7 500 решениях. Мы сохранили 784 входа и преобразовали цветную фотографию в 28×28 яркостей.',
    'На фотографии фон может быть ярче самой цифры. Соседние знаки тоже дают спайки. В исходной кодировке такой перенос дал среднюю Accuracy около случайного ориентира трёх классов.'),
    ('Почему первоначальная конфигурация SVHN показала низкое качество',2,
    f'Посмотрите на фон первых двух кадров. В сером опыте он входит в сумму частот. После обучения средний вес снизился с {fmt(hist("gray","before"),6)} до {fmt(hist("gray","after"),6)}. Полное молчание составило {histp("gray","silent")}%, ничьи {histp("gray","ties")}%.',
    'Слабые связи сопровождались множеством нулевых ответов. При трёх нулях правило первого максимума выбирает первую цифру. Это даёт систематическое смещение. Определить отдельный вклад фона и ослабления весов из этого опыта нельзя.'),
    ('Последовательность адаптации входного представления',1,
    f'После RGB и изменения масштаба лучший средний F1 — {histp("a1")}%. Индивидуальная нормировка снизила корреляцию яркости с активностью с {fmt(hist("normalizedcontrol","brightness"),3)} до {fmt(hist("normalizednormalized","brightness"),3)}. После локального контраста F1 достиг {histp("contrastnormalized")}%. Сравнивать строго попарно можно только варианты на одних блоках.',
    'Сначала я пытался уравнять поток событий. Зависимость от яркости удалось ослабить, но устойчивого разделения цифр не появилось. Поэтому следующим вопросом стало сохранение направлений границ.'),
    ('Почему выбраны HOG-признаки',3,
    f'Слева направо фотография, локальные направления штрихов, нормированные доли и частоты. Девять блоков по 36 компонент дают 324 входа. В трёх общих блоках разработки Macro F1 изменилась с {histp("A")}% у RGB L1 до {histp("B")}% у HOG L1.',
    'Одинаковая сумма событий ещё не говорит, где расположен штрих. Гистограммы описывают силу и направление границ в разных частях кадра. Размер ячейки восемь пикселей дал компактное представление.'),
    ('Какие компоненты сохранены и какие изменены',2,
    'Пиксельный вход 784 × 30 заменён на 324 × 30. Число обучаемых связей уменьшилось с 23 520 до 9 720. На правой карте показана доля каждого признака в общей частоте 3 300 Гц.',
    'Я адаптировал входное представление с сохранением локального обучения STDP+All-LTD. Размер входного слоя изменился. Остались параметры нейронов, торможение, время стимула и правило решения. Варианты C–F не вошли в окончательную B.'),
    ('Подтверждающая серия SVHN без шума на 25 сетях',34,
    f'По оси X от 10 до 50 изображений на цифру. Одна цветная линия связывает пять разных обучений серии. Средняя Accuracy выросла с {histp("size10","accuracy")} до {histp("size50","accuracy")}%. Средняя по всей сетке {pc(H["allclean"]["mean"])}%.',
    'На новых данных среднее качество растёт с объёмом в исследованной сетке. Видно, что отдельные серии ведут себя по-разному. Поэтому я сохраняю весь разброс, включая менее удачные сети.'),
    ('Научное обоснование выбора B40',34,
    f'Сравните две правые точки. Macro F1 при 40 кадрах равна {histp("size40")}%, при 50 — {histp("size50")}%. В разработке увеличение с 40 до 200 дало другой результат, с {histp("B")} до {histp("B200")}%. Это другие три блока.',
    'Сорок кадров обсуждались ранее. Я зафиксировал выбор после чистой серии, до шумовых проходов. Пятьдесят дали лучшее чистое среднее. Сорок позволяют сохранить объём MNIST и использовать все пять готовых сетей без отбора и дообучения.'),
    ('Протокол финального шумового исследования SVHN',4,
    'Верхний ряд — один зарегистрированный RGB-кадр, ниже представление HOG и изменения его долей. Пять чистых, 60 гауссовских и 60 мультипликативных проходов дали 37 500 предъявлений на 1 500 изображениях. В каждой сети три поля, одинаковые для сопоставляемых условий.',
    'Шум добавлялся перед выделением границ. Перед каждым проходом восстанавливались обученное состояние и генератор случайных чисел. Я усреднял три поля внутри сети, затем пять сетей. Полосы на кривых показывают выборочный разброс между сетями.'),
    ('Результаты воздействия гауссовского шума',6,
    f'Читайте синие линии. При σ = 0,05 Macro F1 уже {pct("G05",z)}%, при 0,30 — {get(g,z)}%. Accuracy снижается до {get(g)}%, всего на {pc(mean(g)-1/3)} п.п. выше ⅓. Ориентир относится только к Accuracy.',
    'Наиболее сильное ухудшение я наблюдал при максимальном гауссовском шуме. По средней Accuracy осталось мало сверх уровня угадывания. Дополнительно падает полнота самых трудных классов.'),
    ('Результаты воздействия мультипликативного шума',5,
    f'Сопоставьте фон и линии границ. Одинаковая σ даёт меньший сдвиг у средних тонов. При M05 Macro F1 составляет {pct("M05",z)}%, при M30 — {get(m,z)}%. Конечная Accuracy {get(m)}%.',
    'Множитель действует на отклонение от середины шкалы. Поэтому в этих кадрах воздействие оказалось слабее. Даже при максимальной интенсивности часть различимости остаётся, хотя потери уже существенны.'),
    ('Сравнение двух видов шума',7,
    f'По вертикали потеря относительно своего контроля. При σ = 0,30 разность потерь G минус M равна {pm(S["pair"][z]["30"])} п.п. по F1. Наибольший разрыв на σ = 0,10, {pm(S["pair"][z]["10"])} п.п.',
    'Синяя линия выше оранжевой на всех четырёх ненулевых уровнях. Это разница при равном параметре генератора. Реальная величина искажения изображения при этом различна.'),
    ('Различия между пятью обученными сетями',10,
    f'С2 начинала с {pc(net(2,"C"))}% Accuracy и сохранила {pc(net(2,m))}% при M30. С1 начала с {pc(net(1,"C"))}% и потеряла лишь {pc(net(1,m,"loss_accuracy"))} п.п. С3 при G30 имеет F1 {pc(net(3,g,z))}%.',
    'Минимальная потеря и лучшее конечное качество относятся к разным сетям. В частности, первая сеть при слабом мультипликативном шуме даже улучшилась. По одной тройке вывод об общей устойчивости оказался бы ненадёжным.'),
    ('Устойчивость отдельных цифр',17,
    f'Полнота в порядке контроль, G30, M30 у нуля {recalls(0)}%, у восьмёрки {recalls(8)}%. Справа красный показывает потерю. У двойки {recalls(2)}%, однако С3 выбрала её {S["networks"]["3"][g]["predictions"][2]} раз из 900 при G30.',
    'Ноль сильнее всего потерял в полноте. Восьмёрка слаба изначально. У двойки почти идеальная полнота вызвана частым выбором одного ответа. Поэтому я смотрю на всю матрицу и учитываю конкурентов.'),
    ('Изменение индивидуальных предсказаний',19,
    f'При G30 потеряно {tr(g)[1]} и исправлено {tr(g)[2]} ответов из 4 500. Сменилось {pct(g,"changed")}%, при M30 — {pct(m,"changed")}%. Верхняя часть столбца учитывает переход от одной ошибки к другой.',
    'Потери и исправления действуют в разные стороны. Их разность даёт изменение точности, но для отдельного изображения важна сама смена ответа. Поэтому я сопоставлял одни и те же кадры.'),
    ('Изменение спайковой активности',22,
    f'Средние числа E за стимул для контроля, G30 и M30 равны {seq([mean(k,"excitatory") for k in ["C",g,m]],fmt)}. Доля спайков цели {trio("target_share")}%. Снизу виден спад строгих побед при росте отрыва лидера в G.',
    'При постоянном бюджете входа сеть стала активнее. Однако дополнительная активность всё чаще доставалась неверной группе. Молчания в этой серии нет.'),
    ('Изменение HOG-признаков при воздействии шума',24,
    f'Верхние панели измеряют реальные сдвиги RGB. RMSE при G30 и M30 равны {fmt(mean(g,"rgb_rmse"))} и {fmt(mean(m,"rgb_rmse"))}. Справа внизу расстояния L1 составляют {dist(g,"hog_l1")} и {dist(m,"hog_l1")}.',
    'Фиксированная сумма частот сохраняет бюджет, а структура сигнала меняется. Более сильное изменение признаков сопровождается большей потерей качества. Отдельный защитный эффект HOG здесь не измерен.'),
    ('Сравнительный анализ шумоустойчивости MNIST и SVHN',30,
    f'Пунктир с квадратами показывает MNIST. При максимальном G потеря Accuracy равна {pct(g,"loss_accuracy","MNIST")} п.п. против {pct(g,"loss_accuracy")} п.п. на SVHN. Для M это {pct(m,"loss_accuracy","MNIST")} и {pct(m,"loss_accuracy")} п.п.',
    'В опытах на рукописных цифрах обе кривые около нуля, а на фотографиях потери велики. Сравнение описывает две реально испытанные системы. Оно не изолирует различие наборов данных или входного преобразования.'),
    ('Ограничения проведённого исследования',27,
    f'Каждая ячейка — SD по трём полям одной сети. При M20 SD F1 у С1 равно {pc(S["networks"]["1"]["M20"]["sd"][z])} п.п. У нас только пять обученных сетей на набор и разные тройки цифр.',
    'Много предъявлений повышает детализацию описания, но не превращается в тысячи независимых обучений. Те же кадры и поля использованы повторно. Результат ограничен этой сеткой шума и правилами формирования выборок.'),
    ('Научная значимость для магистерской диссертации',31,
    f'Справа показано сохранение превышения над ⅓. При G30 на SVHN осталось {pct(g,"above")}%, на MNIST {pct(g,"above","MNIST")}%. Для F1 используется только отношение к собственному контролю.',
    'Для темы диссертации важно отличать сохранение доли правильных ответов от сохранения способности разделять классы. Сопоставление трёх шкал вместе с индивидуальными решениями показывает, когда малая потеря действительно содержательна.'),
    ('Общий итоговый научный вывод',33,
    f'На каждой панели слева направо даны Accuracy, Macro F1 и смена ответа. На SVHN Macro F1 составила {trio(z)}% в порядке контроль, G30, M30. На MNIST смена решения при G30 составила {pct(g,"changed","MNIST")}% по четырём сетям, при близкой к контролю средней Accuracy.',
    'В завершённой итерации я установил, что сохранение качества зависит от входных данных и характера возмущения. На MNIST среднее качество сохранялось заметно лучше. На SVHN усиливались спайки, но снижалась избирательность. Вывод относится ко всей цепочке обработки и к исследованным трёхклассовым задачам.')]


TITLE='Итоговые научные выводы. Исследование шумоустойчивости спайковых нейронных сетей с локальным обучением STDP+All-LTD на датасетах MNIST и SVHN'
INTRO='''# SVHN HOG-SNN B40 · шумоустойчивость и итоги STDP+All-LTD

18.12.2026 · Научная серия и текущая итерация завершены. [Протокол](protocol.md) · [Манифест](manifest.json) · [Техническая проверка](technical.md) · [125 записей аналитики](analysis.json) · [Расширенные показатели](extended.json) · [Сверка](verification.json) · [Первичные ответы](../../checkpoints/svhn-hog-noise-5net-v1/passes/) · [Статус](../../checkpoints/svhn-hog-noise-5net-v1/status.json)

[Основной блокнот и доклад](../../notebooks/Antonov_Model_STDP-ALL_LTD_SVHN_HOG_Noise.ipynb#noise-talk) · [Код анализа](reproduce.py) · [Таблицы и рисунки](render.py)
'''
REFS=r'''## Источники и воспроизведение

- [Воспроизведение MNIST](../mnist-antonov-clean-analysis.md), [план MNIST с шумом](../mnist-antonov-noise-expanded-manifest.json), [протокол](../mnist-antonov-noise-expanded-protocol.md), [предыдущий отчёт](../mnist-antonov-noise-expanded-analysis.md).
- [Серый вход](../svhn-antonov-clean-analysis.md), [цвет](../svhn-rgb-v1/validation.md), [диагностика](../svhn-rgb-v1/diagnostics.md), [нормализация](../svhn-rgb-normalized-v1/analysis.md), [контраст](../svhn-rgb-contrast-v1/analysis.md), [выбор признаков](../svhn-feature-diagnostics-v1/analysis.md).
- [Варианты входа](../svhn-hog-adapted-v1/analysis.md), [пластичность](../svhn-hog-plasticity-v1/analysis.md), [объём](../svhn-hog-training-size-v1/analysis.md), [чистая серия](../svhn-hog-clean-5x5-v1/analysis.md), [сохранённые сети](../../checkpoints/svhn-hog-clean-5x5-v1/).
- [Зарегистрированный анализатор](../../src/analyze_svhn_hog_noise.py), [формирование входа](../../src/hog_noise_plan.py), [координатор](../../src/run_svhn_hog_noise.py), [журнал](../../checkpoints/svhn-hog-noise-5net-v1/events.jsonl).

В PowerShell из корня проекта первая команда создаёт новый набор результатов. Вторая строит рисунки и отчёт в этом же новом каталоге. Блокнот и первичные файлы при таком запуске не меняются. Третья команда сверяет все выходные файлы с опубликованными. Потребуются локальная среда проекта, исходные данные, состояния и JSON. Все первичные файлы читаются без запуска модели.

~~~powershell
$dst = Join-Path $env:TEMP ([guid]::NewGuid().ToString())
& .\.venv313\Scripts\python.exe -B -X utf8 results\svhn-hog-noise-5net-v1\reproduce.py --out $dst
& .\.venv313\Scripts\python.exe -B -X utf8 results\svhn-hog-noise-5net-v1\render.py --out $dst
& .\.venv313\Scripts\python.exe -B -X utf8 results\svhn-hog-noise-5net-v1\render.py --compare $dst
~~~

Расширенные данные организованы по набору, сети, условию и проходу. Секция summary хранит распределения сетевых средних. В полях mean и sd внутри networks находятся среднее по проходам и SD полей. Доли записаны без умножения на 100. Значения diff в матрицах уже в п.п. Секция history сверяет исторические матрицы и две записи MNIST. Историческая корреляция яркости взята из сохранённой диагностики нормировки. Для чистого контроля совпадение повторов тривиально, внутрисетевое SD не вычисляется. Таблицы округлены только для вывода.
'''.replace('~~~',chr(96)*3)
CODE="""# Самостоятельная пассивная проверка первичных матриц. Без восстановления модели.
from pathlib import Path
import json
from statistics import mean, stdev
root = Path.cwd()
if root.name == 'notebooks':
    root = root.parent
series = 'svhn-hog-noise-5net-v1'
folder = root / 'results' / series
plan_data = json.loads((folder/'manifest.json').read_text('utf8'))
by_condition = {}
for task in plan_data['tasks']:
    path = root / 'checkpoints' / series / 'passes' / (task['id'] + '.json')
    rec = json.loads(path.read_text('utf8'))
    assert rec['task'] == task and rec['manifest'] == plan_data['record_sha256']
    cm = rec['metrics']['cm']
    f1 = mean(2 * cm[i][i] / (sum(cm[i]) + sum(row[i] for row in cm)) for i in range(3))
    acc = sum(cm[i][i] for i in range(3)) / 300
    key = (task['kind'], task['sigma'])
    by_condition.setdefault(key, {}).setdefault(task['network'], []).append((acc, f1))
print('Условие                σ      Accuracy ± SD     Macro F1 ± SD, %')
for (kind, sigma), nets in sorted(by_condition.items()):
    assert len(nets) == 5 and all(len(v) == (3 if sigma else 1) for v in nets.values())
    label = dict(clean='Контроль', gaussian='Гауссовский', multiplicative='Мультипликативный')[kind]
    line = f'{label:20} {sigma:5.2f}'
    for j in (0, 1):
        values = [100 * mean(p[j] for p in v) for v in nets.values()]
        line += f'     {mean(values):5.2f} ± {stdev(values):5.2f}'
    print(line.replace('.', ','))
"""
def markdown(id,text,img=None):
    cell=dict(cell_type='markdown',metadata={},id=id,source=text.splitlines(True))
    if img:
        name=imgs[img][1]
        cell['attachments']={name.name:{'image/png':base64.b64encode(name.read_bytes()).decode()}}
    return cell
def embedded(n,local=False):
    if not n:return ''
    title,file=imgs[n]
    dest=('attachment:' if local else 'figures/')+file.name
    return f'![Рисунок {n}. {title}]({dest})\n\n*Рисунок {n}. {title}.*\n\n'
def anchor(id):return '<a id="'+id+'" name="'+id+'"></a>\n\n'
def report(parts):
    chapters=[]
    toc=[]
    for i,(title,txt,img) in enumerate(parts,1):
        toc.append(f'{i}. [{title}](#study-{i})')
        chapters.append(anchor(f'study-{i}')+f'## {i}. {title}\n\n'+embedded(img)+txt+'\n\n[К оглавлению](#contents)')
    return INTRO+'\n'+anchor('contents')+'## Содержание\n\n'+'\n'.join(toc)+'\n\n'+'\n\n'.join(chapters)+'\n\n'+REFS
def notebook(parts):
    import contextlib,os
    assert F.resolve()==D
    nb=read(NB);old=nb['cells']
    assert len(old)>=14 and old[12]['cell_type']=='markdown' and old[13]['cell_type']=='code'
    if len(old)>14:assert old[14]['id']=='noise-index'
    cells=old[:14]
    talks=talk()
    assert len(talks)==24
    first=16
    start=first+len(parts)
    token='**Подготовлено к ручному запуску.**'
    if token in ''.join(cells[0]['source']):
        cells[0]['source']=(''.join(cells[0]['source']).replace(token,'**Серия завершена. Первые 14 ячеек документируют подготовку. Повторный запуск не требуется.**')+
          f'\n\n[Итоговый доклад · ячейка {start}](#noise-talk) · [Оглавление анализа · ячейка 14](#noise-index)').splitlines(True)
    cells[12]['source']='## Научные результаты получены\n\nНиже сохранён первоначальный код просмотра. Все итоги доступны без выполнения ячеек. [Анализ](#noise-index) · [Доклад](#noise-talk)'.splitlines(True)
    toc='\n'.join(f'{i+1}. [{t}](#study-{i+1}) · ячейка {first+i}' for i,(t,_,_) in enumerate(parts))
    pref='../results/'+D.name+'/'
    cells.append(markdown('noise-index',anchor('noise-index')+'# Итоговый пассивный анализ · 18.12.2026\n\n'+
        f'[К докладу · ячейка {start}](#noise-talk) · [Отчёт]({pref}analysis.md) · [Полный расчёт]({pref}reproduce.py) · [Графики]({pref}render.py)\n\n'+
        'Нумерация с нуля. Для поиска в VS Code доступны точные заголовки через Ctrl+F или «Структура». В ячейке 15 сохранён независимый расчёт из первичных матриц. Выполнять ячейки для просмотра не требуется.\n\n'+toc))
    buf=io.StringIO()
    assert Path.cwd().resolve()==ROOT
    with contextlib.redirect_stdout(buf):exec(compile(CODE,'проверка_матриц','exec'),{})
    for k in K:assert pct(k,'macro_f1') in buf.getvalue() and pct(k) in buf.getvalue()
    cells.append(dict(id='noise-check',cell_type='code',metadata={},source=CODE.splitlines(True),execution_count=1,
        outputs=[dict(output_type='stream',name='stdout',text=buf.getvalue().splitlines(True))]))
    locate={}
    for i,(title,txt,img) in enumerate(parts,1):
        extra=''
        if img:
            locate[img]=(i,first+i-1,title)
            extra=' · '.join(f'[К пункту {j} доклада](#talk-{j})' for j,(_,n,_,_) in enumerate(talks,1) if n==img)
        back='[К анализу](#noise-index) · [К докладу](#noise-talk)'
        cells.append(markdown(f'study-{i}',anchor(f'study-{i}')+f'## {i}. {title}\n\n'+embedded(img,True)+back+'  '+extra+'\n\n'+txt+'\n\n'+back,img))
    toc='\n'.join(f'{i}. [{title}](#talk-{i}) · ячейка {start+i}' for i,(title,*_) in enumerate(talks,1))
    cells.append(markdown('noise-talk',anchor('noise-talk')+'# '+TITLE+'\n\n'+
        f'**Сценарий показа · ячейки {start}–{start+24} с нуля.** Каждый рисунок встроен в раздел. При необходимости найдите точное название через Ctrl+F или «Структура». [Вернуться к анализу](#noise-index)\n\n'+
        'Accuracy — доля правильных решений. Полнота (Recall) учитывает все истинные примеры класса, точность класса (Precision) — все ответы с его меткой. Macro F1 усредняет гармоническое среднее этих двух показателей по трём цифрам. C — контроль, G — гауссовский шум, M — мультипликативный. Число после буквы — сотые доли σ. SD — выборочное стандартное отклонение между сетями, кроме отдельно отмеченных графиков. Номера рисунков сохранены из анализа.\n\n'+toc))
    for j,(title,n,desc,speech) in enumerate(talks,1):
        index,pos,original=locate[n]
        add=''
        if j==3:add=table('Протокол|Сетей|Средняя Accuracy',[[name,H[t]['n'],pc(H[t]['mean'])+'%'] for name,t in zip(['Основной','Контрольный'],['18','41'])])+'\n\n'
        if j in (13,14):add=overview('SVHN',subset('G' if j==13 else 'M'))+'\n\n'
        if j==18:add='[Четыре примера со спайками](#study-'+str(locate[18][0])+')\n\n'
        if j==17:add='[Матрица С3](#study-'+str(locate[14][0])+') · [Матрица С4](#study-'+str(locate[15][0])+')\n\n'
        if j==21:add=both_table()+'\n\n'
        if j==16:add='[Все матрицы, начиная с С1](#study-'+str(locate[12][0])+')\n\n'
        cells.append(markdown(f'talk-{j}',anchor(f'talk-{j}')+f'## {j}. {title}\n\n'+embedded(n,True)+add+
            '**Как читать рисунок.** '+desc+'\n\n> **Для выступления.** '+speech+
            f'\n\n[Источник · {index}. {original} · ячейка {pos}](#study-{index})\n\n[К оглавлению доклада](#noise-talk)'+
            (f' · [Далее](#talk-{j+1})' if j<24 else ' · [К анализу](#noise-index)'),n))
    assert len(cells)==start+25
    nb['cells']=cells
    check(nb)
    tmp=NB.with_suffix('.ipynb.new')
    save(tmp,nb)
    assert read(tmp)==nb
    os.replace(tmp,NB)
    print('Доклад',start,start+24,'Всего',len(cells))
def check(nb):
    cells=nb['cells']
    ids=set();targets=[]
    assert len({c['id'] for c in cells})==len(cells)
    for i,c in enumerate(cells):
        text=''.join(c['source'])
        if c['cell_type']=='code':
            compile(text,'cell','exec')
            continue
        for anchor_id in re.findall('<a id="([^"]+)"',text):
            assert anchor_id not in ids
            ids.add(anchor_id)
        targets+=re.findall(r'\]\(#([^)]+)\)',text)
        if i>=14:
            assert not re.search('surrogate|суррогат|ALIF|SLIF',text,re.I)
            for name in re.findall(r'attachment:([^)]+)',text):
                data=base64.b64decode(c['attachments'][name]['image/png'],validate=True)
                Image.open(io.BytesIO(data)).verify()
                assert data==(F/'figures'/name).read_bytes()
    assert not set(targets)-ids
    print(len(ids),'якорей,',len(targets),'переходов')
def compare_folder(dst):
    paths=['analysis.json','verification.json','extended.json','analysis.md']+[f'figures/fig-{i:02}.png' for i in range(1,36)]
    diffs=[n for n in paths if sha(D/n)!=sha(dst/n)]
    assert not diffs,diffs
    print(len(paths),'файлов совпали по SHA-256')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path)
    parser.add_argument('--compare',type=Path)
    parser.add_argument('--notebook',action='store_true')
    opt=parser.parse_args()
    if opt.compare:
        compare_folder(opt.compare)
    else:
        info(opt.out or D)
        plots()
        text=paper()
        assert set(imgs)=={z for _,_,z in text if z}
        (F/'analysis.md').write_text(report(text),encoding='utf8',newline='\n')
        if opt.notebook:notebook(text)
    assert 'brian2' not in sys.modules

