"""Только чтение первичных данных. Сохранение отчёта только в свободные пути."""
from pathlib import Path
import sys, json, hashlib, argparse
from collections import Counter
import numpy as np
if not __debug__: raise RuntimeError("Нужны активные проверки")
D=Path(__file__).resolve().parent
ROOT=D.parents[1]
sys.path.insert(0,str(ROOT/'src'))
import hog_noise_plan as p
import analyze_svhn_hog_noise as base
from run_svhn_hog_noise import audit
C=p.SCIENCE
SHA='c79b36e1d749fee301cb3af653d06432798f4e4ed73ba2b11868c16932ba0cb6'
read=p.read_json
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
def save(f,data):
    with f.open('x',encoding='utf8',newline='\n') as out:
        json.dump(data,out,ensure_ascii=False,allow_nan=False,sort_keys=True,default=lambda v:v.tolist())
        out.write('\n')

def scores(cm):
    n=np.asarray(cm)
    assert n.shape==(3,3) and np.all(n.sum(1)==100)
    t=n.diagonal()
    a=n.sum(0)
    pr=t/np.maximum(a,1)
    re=t/100
    f=2*t/(a+100)
    return dict(accuracy=t.sum()/300,macro_f1=f.mean(),macro_precision=pr.mean(),macro_recall=re.mean(),
                min_recall=re.min(),precision=pr,recall=re,f1=f)

def verify():
    assert sha(p.MANIFEST)==SHA
    plan,images=p.prepare()
    st=read(C/'status.json')
    assert st['phase']=='complete' and st['total']==st['completed']==125 and not any(st[k] for k in ('error','active','remaining'))
    log=[json.loads(line) for line in (C/'events.jsonl').read_bytes().splitlines()]
    assert {e['session'] for e in log}=={st['session']}
    events=Counter(e['event'] for e in log)
    assert events==dict(start=1,submitted=125,verified_on_disk=125,complete=1)
    assert log[0]['authorization']==SHA and log[-1]['elapsed_s']==st['resources']['elapsed_s']
    ids=[t['id'] for t in plan['tasks']]
    assert ids==log[0]['queue'] and len(set(ids))==125
    for event in ('submitted','verified_on_disk'):
        assert Counter(e['pass_id'] for e in log if e['event']==event)==Counter(ids)
    assert not any(e.get('recovered') for e in log)
    data,ok=audit(C,plan,keep=True)
    assert ok==set(ids)==set(data)
    kinds=Counter(t['kind'] for t in plan['tasks'])
    assert kinds==dict(clean=5,gaussian=60,multiplicative=60)
    fields={}
    refs={}
    for k,item in plan['sources'].items():
        path=ROOT/item['source']
        assert sha(path)==item['checkpoint']
        h=read(path.parent.parent/'test/result.json')
        p.verify_signed(h)
        r=data[k+'-clean']
        assert h['metrics']==r['metrics'] and h['final']==r['final']
        assert all(dict(a,seconds=0)==dict(b,seconds=0) for a,b in zip(h['test'],r['test'],strict=True))
        for f in plan['fields'][k]:
            z=np.random.default_rng(f['seed']).standard_normal(images[k].shape)
            assert hashlib.sha256(z.tobytes()).hexdigest()==f['sha256']
            fields[k,f['repeat']]=z
        refs[k]=p.hog_features(images[k])
    assert len(fields)==15
    results={}
    for t in plan['tasks']:
        k=t['network']
        r=data[t['id']]
        item=plan['sources'][k]
        run=item['run']
        ix=run['classes']
        assert r['restored']==item['trained'] and r['final']['weights_sha256']==r['restored']['weights_sha256'] and r['frozen']
        mat=np.zeros((3,3),int)
        rows=r['test']
        assert len(rows)==300
        for row,i,y in zip(rows,run['test_indices'],run['test_labels'],strict=True):
            s=row['stimulus']
            g=np.array(s['e_counts']).reshape(3,10).sum(1)
            assert g.tolist()==s['groups'] and g.sum()==s['excitatory'] and sum(s['i_counts'])==s['inhibitory']
            assert (i,y,ix[g.argmax()])==(row['index'],row['truth'],row['predicted'])
            assert row['tie']==((g==g.max()).sum()>1) and row['silent']==(g.max()==0)
            mat[ix.index(y),g.argmax()]+=1
        assert mat.tolist()==r['metrics']['cm']
        m=scores(mat)
        assert abs(m['accuracy']-r['metrics']['accuracy'])<1e-12
        rates,hashes,d=p.encode_condition(images[k],fields.get((k,t['repeat'])),t['kind'],t['sigma'],refs[k])
        assert hashes==t['input'] and np.array_equal(d,r['distortion'])
        # Доли частот по ориентациям и пространственным блокам. Перекрытия сохраняются.
        def projections(a):
            grid=a.reshape(300,9,4,9)
            return [grid.sum((1,2)),grid.sum((2,3))]
        b=projections(p.hog.diag.l1(refs[k]))
        q=projections(rates/3300.)
        extra=dict(peak_hz=rates.max(1).mean(),freq_sd=rates.std(1).mean(),orientation=q[0].mean(0),block=q[1].mean(0),
                   orient_l1=np.abs(b[0]-q[0]).sum(1).mean(),block_l1=np.abs(b[1]-q[1]).sum(1).mean())
        results[t['id']]=dict(file_sha256=sha(C/'passes'/(t['id']+'.json')),scores=m,features=extra)
    assert 'brian2' not in sys.modules
    return dict(status=st,events=events,counts=kinds,manifest=SHA,checks=results)

if __name__=='__main__' and '--audit' in sys.argv:
    z=verify()
    print(z['events'],z['counts'])
    save(D/'verification.json',z)
    sys.exit()

def stat(a):
    x=np.array(a)
    return dict(mean=x.mean(0),sd=x.std(0,ddof=1) if len(a)>1 else None,
                median=np.median(x,0),low=x.min(0),high=x.max(0),n=len(a))
def corr(x,y):
    return np.corrcoef(x,y)[0,1] if np.ptp(x) and np.ptp(y) else None

def history():
    import ast
    from collections import defaultdict
    out={}
    a=read(next((ROOT/'notebooks').glob('*IMPORTED*')))['cells']
    for i in [18,41]:
        r=ast.literal_eval(ast.parse(''.join(a[i]['source'])).body[0].value)
        assert len(r)==25
        out[str(i)]=stat([x['accuracy'] for x in r])
    files=defaultdict(list)
    clean=read(D.parent/'svhn-hog-clean-5x5-v1/analysis.json')['results']
    for path in sorted(C.parent.glob('svhn-*/*/test/result.json')):
        dataset=path.parents[2].name
        name=path.parents[1].name
        group=name.split('-')[-1]
        if dataset.startswith('svhn-antonov'):group='gray'
        if dataset.startswith('svhn-hog-clean'):
            group='size'+group
        if dataset.startswith('svhn-rgb-') and not group.startswith('a'):
            group=dataset.split('-')[2]+group
        r=read(path)
        p.verify_signed(r)
        m=r['metrics']
        s=scores(m['cm'])
        assert abs(s['accuracy']-m['accuracy'])<1e-12
        z=dict(id=name,accuracy=s['accuracy'],macro_f1=s['macro_f1'],silent=m['silent']/300,ties=m['ties']/300,
               inputs=np.mean([v['stimulus']['input'] for v in r['test']]))
        if group.startswith('size'):
            old=next(x for x in clean if x['id']==name)
            for k in ('accuracy','macro_f1'):assert abs(z[k]-old[k])<1e-12
        if group=='gray':
            with np.load(path.parents[1]/'train/weights.npz') as w:
                z.update(before=w['before'].mean(),after=w['after'].mean(),zero=(w['after']==0).mean())
        if group.startswith('normalized'):
            prior=read(D.parent/dataset/'analysis.json')['runs']
            z['brightness']=next(x['val_brightness_E'] for x in prior if x['id']==name)
        files[group].append(z)
    assert sum(len(v) for k,v in files.items() if k.startswith('size'))==25
    for g,v in files.items():
        out[g]={k:stat([x[k] for x in v]) for k in v[0] if k!='id'}
    out['allclean']=stat([x['accuracy'] for g,v in files.items() if g.startswith('size') for x in v])
    out['individual']=files
    return out

names=['accuracy','macro_f1','macro_precision','macro_recall','min_recall']
conditions=['C']+[k+str(s).zfill(2) for k in 'GM' for s in (5,10,20,30)]
def key(kind,sigma):
    return 'C' if not sigma else kind[0].upper()+f'{round(100*sigma):02}'
def single(m,extra=None):
    v=scores(m['cm'])
    assert abs(v['accuracy']-m['accuracy'])<1e-12 and abs(v['accuracy']-v['macro_recall'])<1e-12
    if extra:
        for k in v: np.testing.assert_allclose(v[k],extra[k],atol=1e-13)
    return {k:v[k] for k in names+['precision','recall','f1']}
def compare(a,b):return abs(a-b)<1e-10
def load_all(raw,proof):
    from snn_parallel.contracts import load_manifest,inspect_series
    mp=load_manifest(ROOT)
    rows,_,_=inspect_series(ROOT,mp,passive=True)
    assert len(rows)==125
    db={d:{str(i):{k:[] for k in conditions} for i in range(1,6)} for d in ('SVHN','MNIST')}
    for r in raw['results']:
        f=C/'passes'/(r['id']+'.json')
        chk=proof['checks'][r['id']]
        assert sha(f)==chk['file_sha256']
        rec=read(f)
        k=key(r['kind'],r['sigma'])
        i=r['network'][1]
        m=r['metrics']
        v=single(m,chk['scores'])
        for a,b in chk['scores'].items():np.testing.assert_allclose(m[a],b,atol=1e-13)
        v.update(chk['features'])
        v.update({t:m[t] for t in ['strict','ties','silent','dominance','target_share','input','excitatory','inhibitory',
                                    'rgb_rmse','rgb_mae','clip_fraction','hog_l1','direct_f1']})
        t=rec['test']
        cl=r['classes']
        y=np.array([cl.index(x['truth']) for x in t])
        g=np.array([x['stimulus']['groups'] for x in t])
        d=np.array([x['drive'] for x in t]).argmax(1)
        direct=scores(np.bincount(y*3+d,minlength=9).reshape(3,3))
        assert compare(v['direct_f1'],direct['macro_f1'])
        v['direct_acc']=direct['accuracy']
        db['SVHN'][i][k].append((cl,v,np.array(m['cm']),y,g,np.array(rec['distortion'])[:,3],r['id']))
    for r in rows.values():
        n=r['run_id']
        cl=r['classes']
        k=key(r['noise_type'],r['sigma'])
        m=r['metrics']
        v=single(m)
        v.update(ties=m['ties_pct']/100,silent=m['silence_pct']/100)
        y=g=None
        if n>1:
            t=read(C.parent/(mp['series_id']+f'-run-{n:02}')/r['condition_id']/'images.json')['per_image']
            assert [x['test_index'] for x in t]==mp['runs'][n-1]['test_indices']
            y=np.array([cl.index(x['true_digit']) for x in t])
            g=np.array([x['group_spike_counts'] for x in t])
            assert [cl[a] for a in g.argmax(1)]==[x['predicted_digit'] for x in t]
        db['MNIST'][str(n)][k].append((cl,v,np.array(m['cm']),y,g,None,r['condition_id']))
    return db

def condition(rows,control,examples):
    cl,_,cm,truth,prev,_,_=control
    nr=len(rows)
    assert all(r[0]==cl for r in rows)
    counts=sum(r[2] for r in rows)
    assert nr in (1,3)
    vlist=[]
    for _,v,mat,y,g,h,ident in rows:
        if g is not None:
            assert np.array_equal(y,truth)
            pr=g.argmax(1)
            assert np.array_equal(np.bincount(3*y+pr,minlength=9).reshape(3,3),mat)
            s=np.sort(g,axis=1)
            tie=s[:,2]==s[:,1]
            assert compare(v['ties'],tie.mean()) and compare(v['silent'],(s[:,2]==0).mean())
            old=prev.argmax(1)
            a=old==y
            b=pr==y
            ch=old!=pr
            flags=[a&b,a&~b,~a&b,~a&~b&~ch,~a&~b&ch]
            target=g[np.arange(300),y]
            v.update(excitatory=g.sum()/300,groups=g.mean(0),gap=(s[:,2]-s[:,1]).mean(),
                     strict=((target==s[:,2])&~tie).mean(),target_share=target.sum()/g.sum(),
                     dominance=mat.sum(0).max()/300,first_tie=((pr==0)&tie).mean(),
                     first_unique=((pr==0)&~tie).mean(),first=(pr==0).mean(),
                     transition=np.array([z.sum() for z in flags]),changed=ch.mean(),
                     retain_correct=b[a].mean(),lost=(~b[a]).mean(),fixed=b[~a].mean())
            assert compare((flags[1].sum()-flags[2].sum())/300,(cm.trace()-mat.trace())/300)
            if h is not None:
                if '-gaussian-30-r1' in ident:
                    for mask,tag in zip(flags,['stable','loss','fix','same','switch']):
                        if tag=='stable':mask=mask&np.all([r[4].argmax(1)==y for r in rows],0)
                        if mask.any() and tag not in examples:
                            i=int(np.flatnonzero(mask)[0])
                            examples[tag]=dict(id=ident,pos=i,truth=cl[y[i]],old=cl[old[i]],new=cl[pr[i]],
                                               before=prev[i],after=g[i],classes=cl)
                if nr>1:
                    tv=np.abs(g/np.maximum(g.sum(1,keepdims=True),1)-prev/np.maximum(prev.sum(1,keepdims=True),1)).sum(1)/2
                    gap=np.sort(prev,axis=1)[:,2]-np.sort(prev,axis=1)[:,1]
                    v.update(hog_change=h[ch].mean(),hog_same=h[~ch].mean(),hog_loss=h[a&~b].mean(),hog_keep=h[a&b].mean(),
                             gap_change=gap[ch].mean(),gap_same=gap[~ch].mean(),tv_change=tv[ch].mean(),tv_same=tv[~ch].mean(),
                             equal_E=(g.sum(1)==prev.sum(1)).sum(),equal_E_change=((g.sum(1)==prev.sum(1))&ch).sum())
        vlist.append(v)
    means={k:np.mean([v[k] for v in vlist],axis=0) for k in vlist[0]}
    sd={k:np.std([v[k] for v in vlist],axis=0,ddof=1) for k in vlist[0]} if nr>1 else {}
    for k in names:
        a=control[1][k]
        means['loss_'+k]=a-means[k]
        if a>0:means['rel_'+k]=1-means[k]/a
        if k in names[:2]:means['ret_'+k]=means[k]/a
    means['above']=(means['accuracy']-1/3)/(control[1]['accuracy']-1/3)
    means['drop_digit']=np.diag(cm)/100-means['recall']
    if prev is not None:
        pred=np.stack([r[4].argmax(1) for r in rows])
        means.update(unanimous=(np.ptp(pred,axis=0)==0).sum(),unstable=(np.ptp(pred,axis=0)!=0).mean(),
                     consistent=(pred==truth).all(0).mean())
    return dict(classes=cl,cm=counts,diff=counts/nr-cm,correct=counts.trace(),errors=counts.sum()-counts.trace(),
                predictions=counts.sum(0),n=nr,mean=means,sd=sd,passes=[dict(id=r[-1],metrics=r[1]) for r in rows])


def aggregate(db):
    networks={}
    examples={}
    for i,series in db.items():
        assert [len(series[k]) for k in conditions]==[1]+[3]*8
        networks[i]={k:condition(series[k],series['C'][0],examples) for k in conditions}
    summary={}
    digits={}
    for k in conditions:
        net=[v[k] for v in networks.values()]
        a=[x['mean'] for x in net]
        stats={t:stat([x[t] for x in a if t in x]) for t in sorted(set.union(*(set(x) for x in a)))}
        summary[k]=dict(stats=stats,correct=sum(x['correct'] for x in net),errors=sum(x['errors'] for x in net),
                        ties=round(sum(x['mean']['ties']*x['n']*300 for x in net)),
                        silent=round(sum(x['mean']['silent']*x['n']*300 for x in net)))
        digits[k]={}
        for d in range(10):
            sub={};wrong=Counter()
            for i,z in networks.items():
                x=z[k];cl=x['classes']
                if d not in cl:continue
                l=cl.index(d)
                row=x['cm'][l]
                sub[i]={t:x['mean'][t][l] for t in ['recall','precision','f1','drop_digit']}
                sub[i].update(correct=row[l],classes=cl,errors=row.sum()-row[l])
                wrong.update({c:int(row[j]) for j,c in enumerate(cl) if c!=d and row[j]})
            if sub:
                digits[k][str(d)]={**{t:np.mean([x[t] for x in sub.values()]) for t in ['recall','precision','f1','drop_digit']},
                     'networks':sub,'wrong':dict(wrong),'correct':sum(x['correct'] for x in sub.values()),
                     'errors':sum(x['errors'] for x in sub.values())}
    pair={};area={}
    for m in names[:2]:
        pair[m]={}
        for s in ('05','10','20','30'):
            v=[x['M'+s]['mean'][m]-x['G'+s]['mean'][m] for x in networks.values()]
            pair[m][s]=dict(values=v,**stat(v))
        area[m]={}
        for t in 'GM':
            v=[np.trapezoid([x[k]['mean'][m] for k in conditions if k[0] in ('C',t)],x=[0,.05,.1,.2,.3])/.3 for x in networks.values()]
            area[m][t]=dict(values=v,**stat(v))
    return dict(networks=networks,summary=summary,digits=digits,pair=pair,area=area,examples=examples)

def performance(raw,proof):
    r=read(next(C.glob('resources-*.json')))
    a=r['samples'];z=r['summary']
    assert z['elapsed_s']==proof['status']['resources']['elapsed_s']
    th={x['temperature']['utc']:x['temperature']['celsius'] for x in a if x['temperature']['status']=='ok'}
    assert len(th)==z['temperature']['readings'] and max(th.values())==z['temperature']['peak_celsius']
    for k in ('tree_cpu_normalized_pct','system_cpu_pct'):
        v=[x for x in a if x[k]!=None and x['cpu_interval_seconds']]
        mean=np.average([x[k] for x in v],weights=[x['cpu_interval_seconds'] for x in v])
        assert abs(mean-z['mean_cpu_pct' if k.startswith('tree') else 'mean_system_cpu_pct'])<.001
        z[k]=dict(mean=mean,peak=max(x[k] for x in v))
    assert round(max(x['tree_rss_bytes'] for x in a)/2**20,2)==z['peak_rss_mib']
    total=sum(x['worker_seconds'] for x in raw['results'])
    test=sum(x['elapsed_s'] for x in raw['results'])
    z.update(worker_s=total,test_s=test,mean_pass=total/125,mean_frame=test/37500,throughput=37500/z['elapsed_s'],
             logical=a[0]['logical_cpus'],temp_min=min(th.values()),temp_mean=np.mean(list(th.values())))
    return z

def compute(raw,proof):
    db=load_all(raw,proof)
    out={k:aggregate(v) for k,v in db.items()}
    for a in raw['summary']:
        g=out['SVHN']['summary'][key(a['kind'],a['sigma'])]['stats']
        for k,r in a['between'].items():
            b=g[dict(delta_accuracy='loss_accuracy',delta_f1='loss_macro_f1').get(k,k)]
            assert compare(b['mean'],r['mean']) and compare(b['sd'],r['sd'])
    out.update(history=history(),performance=performance(raw,proof),manifest=SHA)
    assert 'brian2' not in sys.modules
    return out

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--reuse-verification',action='store_true')
    args=parser.parse_args()
    folder=args.out.resolve()
    folder.mkdir(exist_ok=True,parents=True)
    proof=read(D/'verification.json') if args.reuse_verification else verify()
    raw=base.analyze()
    out=compute(raw,proof)
    if not args.reuse_verification:save(folder/'verification.json',proof)
    save(folder/'analysis.json',raw)
    save(folder/'extended.json',out)
    print('Проверено',len(raw['results']),'проходов')

