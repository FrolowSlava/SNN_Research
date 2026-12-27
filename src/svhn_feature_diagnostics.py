"""Входные признаки и линейная диагностика SVHN. Только train."""
import os
import platform
import random
import sys
from importlib.metadata import version
from time import perf_counter

import numpy as np
from scipy.ndimage import gaussian_filter, sobel
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from contrast_plan import reserve, ROOT, RESULTS as CONTRAST, TECH
from snn_parallel.contracts import sha, read_json, require, signed, verify_signed
from snn_parallel.storage import atomic_json

RESULTS = ROOT / "results/svhn-feature-diagnostics-v1"
MANIFEST = RESULTS / "manifest.json"
ANALYSIS = RESULTS / "analysis.json"
SIZES = (40, 200, 500)
SEEDS = (12549, 22549, 32549)
CLASS_SEED = 20261219
MODES = ("RGB","RGB L1","Контраст","ON/OFF","Sobel","HOG 8×8","HOG 4×4")
DIMS = (3072,3072,3072,6144,3072,324,1764)
CLASSIFIER = dict(C=1., solver="lbfgs", max_iter=2000, tol=1e-4)
HOG_TARGET = os.path.join(os.environ["LOCALAPPDATA"],"SNN_Research","feature-diagnostics-v1-deps")
if HOG_TARGET not in sys.path:
    sys.path.append(HOG_TARGET)
from skimage.feature import hog


def l1(a):
    s=a.sum(axis=1,keepdims=True)
    return np.divide(a,s,out=np.zeros_like(a),where=s>0)


def hog_one(image,cell,visualize=False):
    return hog(image,orientations=9,pixels_per_cell=(cell,cell),cells_per_block=(2,2),
               block_norm="L2-Hys",visualize=visualize,transform_sqrt=False,
               feature_vector=True,channel_axis=-1)


def feature(rgb,mode):
    if mode.startswith("HOG"):
        cell=8 if mode==MODES[-2] else 4
        return np.stack([hog_one(x,cell) for x in rgb])
    p=rgb.astype(float)
    if mode in ("Контраст","ON/OFF"):
        d=p-gaussian_filter(p,sigma=2,axes=(1,2),mode="reflect",truncate=4)
        d=np.where(np.ptp(p,axis=(1,2),keepdims=True)==0,0.,d)
        if mode=="ON/OFF":
            return np.concatenate([np.maximum(d,0).reshape(len(p),-1),
                                   np.maximum(-d,0).reshape(len(p),-1)],axis=1)
        p=abs(d)
    if mode=="Sobel":
        # scipy.ndimage.sobel сглаживает остальные оси, поэтому каждый канал и кадр отдельно.
        p=np.stack([np.stack([np.hypot(sobel(x[...,c],axis=0,mode="reflect"),
                                       sobel(x[...,c],axis=1,mode="reflect")) for c in range(3)],axis=-1) for x in p])
    a=p.reshape(len(p),-1)
    return l1(a) if mode=="RGB L1" else a


def register():
    x,y,a,b,hist=reserve()
    blocked=set()
    files=dict(hist["files"])
    for path in (CONTRAST/"manifest.json",TECH/"pilot.json"):
        prior=read_json(path)
        verify_signed(prior)
        files[path.relative_to(ROOT).as_posix()]=sha(path.read_bytes())
        blocked.update(i for r in prior["runs"] for p in ("train","test") for i in r[p+"_indices"])
    blocked_hashes={sha(x[i].tobytes()) for i in blocked}
    cand=np.array([i for i in np.r_[a,b] if i not in blocked and sha(x[i].tobytes()) not in blocked_hashes],dtype="<i8")
    cl=random.Random(CLASS_SEED).sample(range(10),9)
    blocks=[]
    seen=set()
    for block,seed in enumerate(SEEDS):
        digits=cl[3*block:3*block+3]
        rng=np.random.default_rng(seed)
        draw=np.stack([rng.permutation(cand[y[cand]==d])[:1200] for d in digits])
        tr,va,hold=np.split(draw,[500,700],axis=1)
        def selection(a):
            idx=np.ascontiguousarray(a.T.ravel(),dtype="<i8") # По одной цифре на цикл.
            hs={sha(im.tobytes()) for im in x[idx]}
            require(len(hs)==len(idx) and not seen.intersection(hs),"Повтор RGB")
            seen.update(hs)
            return dict(indices=idx.tolist(),labels=y[idx].tolist(),
                        hashes=dict(indices=sha(idx.tobytes()),rgb=sha(x[idx].tobytes()),labels=sha(y[idx].tobytes())))
        blocks.append(dict(block=block+1,seed=seed,classes=digits,
                           train=selection(tr),validation=selection(va),confirmation=selection(hold)))
    require(len(seen)==10800,"Мощность плана")
    require(len(set(cand))==len(cand),"Повтор индекса в пуле")
    return signed(dict(series="svhn-feature-diagnostics-v1",date="2026-12-17",
        train_source=hist["train"],previous_registration_hashes=files,eligible=len(cand),
        seed_for_classes=CLASS_SEED,train_sizes=list(SIZES),validation_per_class=200,confirmation_per_class=500,
        representations=dict(zip(MODES,DIMS)),feature_order="NHWC C, ON HWC then OFF HWC, HOG blocks Y X cells Y X orientation",
        hog=dict(orientations=9,cells_per_block=[2,2],pixels_per_cell=[8,4],block_norm="L2-Hys",
                 channel_axis=-1,transform_sqrt=False,feature_vector=True),
        primary="Средняя Macro F1 после L1 по строкам для сопоставимого спайкового бюджета",
        classifier=CLASSIFIER,standardizer="fitted on train prefix only",linear_modes=["native","l1"],
        imported_versions={k:version(k) for k in ("numpy","scipy","scikit-learn","scikit-image","threadpoolctl")},
        code_sha256=sha((ROOT/"src/svhn_feature_diagnostics.py").read_bytes()),
        order="префиксы 3×n и те же 600 кадров оценки в блоке",blocks=blocks))


def quality(y,pred,classes):
    p,r,f,_=precision_recall_fscore_support(y,pred,labels=classes,zero_division=0)
    return dict(accuracy=float(accuracy_score(y,pred)),macro_f1=float(f.mean()),
                macro_precision=float(p.mean()),macro_recall=float(r.mean()),min_recall=float(r.min()),
                recall=r.tolist(),cm=confusion_matrix(y,pred,labels=classes).tolist())


def feature_stats(a,y):
    # Доля межклассовой энергии в полном разбросе признаков.
    norm=l1(a)
    mu=norm.mean(0)
    means=np.stack([norm[y==k].mean(0) for k in sorted(set(y))])
    within=np.sqrt(np.mean([((norm[y==k]-q)**2).sum(1).mean() for k,q in zip(sorted(set(y)),means)]))
    between=np.sqrt(((means-mu)**2).sum(1).mean())
    return dict(dimension=a.shape[1],zeros=int((a.sum(1)==0).sum()),
                zero_fraction=float((a==0).mean()),min=float(a.min()),max=float(a.max()),
                quantiles=np.quantile(a,[.01,.5,.95,.99]).tolist(),
                within=float(within),between=float(between),eta2=float(between**2/(within**2+between**2)),
                max_rate_hz_3300=float(3300*norm.max()))


def analyze(plan):
    from svhn_data import load_split
    verify_signed(plan)
    require(plan["code_sha256"]==sha((ROOT/"src/svhn_feature_diagnostics.py").read_bytes()),"Код изменился")
    x,y=load_split("train")
    rows=[]
    inputs=[]
    start=perf_counter()
    for block in plan["blocks"]:
        tr,va=(block[k] for k in ("train","validation"))
        def checked(record):
            idx=np.array(record["indices"],dtype="<i8")
            images,labels=x[idx],y[idx]
            require(record["hashes"]==dict(indices=sha(idx.tobytes()),rgb=sha(images.tobytes()),
                                           labels=sha(labels.tobytes())),"Контрольная сумма")
            require(labels.tolist()==record["labels"],"Метки")
            return images,labels
        xt,yt=checked(tr)
        xv,yv=checked(va)
        for mode,dim in zip(MODES,DIMS):
            clock=perf_counter()
            a,b=feature(xt,mode),feature(xv,mode)
            elapsed=perf_counter()-clock
            require(a.shape==(1500,dim) and b.shape==(600,dim) and
                    all(np.isfinite(v).all() and v.min()>=0 for v in (a,b)),"Признаки")
            inputs.append(dict(block=block["block"],mode=mode,extraction_s=elapsed,
                               stats=feature_stats(np.r_[a,b],np.r_[yt,yv])))
            an,bn=(a,b) if mode=="RGB L1" else (l1(a),l1(b))
            for n in SIZES:
                for scale in ("native","l1"):
                    k=3*n
                    if scale=="l1" and mode=="RGB L1":
                        rows.append(dict(rows[-1],scale=scale,fit_s=0.,predict_s=0.,reused=True))
                        continue
                    xx,vv=(a,b) if scale=="native" else (an,bn)
                    clf=make_pipeline(StandardScaler(),LogisticRegression(**CLASSIFIER))
                    with threadpool_limits(limits=1):
                        t=perf_counter()
                        clf.fit(xx[:k],yt[:k])
                        fit_s=perf_counter()-t
                        t=perf_counter()
                        p=clf.predict(vv)
                        pred_s=perf_counter()-t
                    require(clf[-1].n_iter_.max()<CLASSIFIER["max_iter"],"Несходимость")
                    rows.append(dict(block=block["block"],classes=block["classes"],mode=mode,size=n,scale=scale,
                                     fit_s=fit_s,predict_s=pred_s,iterations=int(clf[-1].n_iter_.max()),**quality(yv,p,block["classes"])))
    grouped=[]
    for mode in MODES:
        for n in SIZES:
            for scale in ("native","l1"):
                take=[r for r in rows if (r["mode"],r["size"],r["scale"])==(mode,n,scale)]
                stats={k:dict(mean=float(np.mean([r[k] for r in take])),sd=float(np.std([r[k] for r in take],ddof=1)))
                       for k in ("accuracy","macro_f1","macro_precision","macro_recall","min_recall","fit_s","predict_s")}
                grouped.append(dict(mode=mode,size=n,scale=scale,**stats))
    require("brian2" not in sys.modules and len(rows)==126,"Граница анализа")
    return dict(registration=sha(MANIFEST.read_bytes()),rows=rows,groups=grouped,inputs=inputs,
                seconds=perf_counter()-start,platform=platform.platform())


if __name__=="__main__":
    if sys.argv[1:]==["--register"]:
        require(not MANIFEST.exists(),"Регистрация уже существует")
        atomic_json(MANIFEST,register())
        print(sha(MANIFEST.read_bytes()))
    elif sys.argv[1:]==["--analyze"]:
        require(not ANALYSIS.exists() and (RESULTS/"protocol.md").is_file(),"Проверьте регистрацию и протокол")
        result=analyze(read_json(MANIFEST))
        atomic_json(ANALYSIS,result)
        print(result["seconds"])
    else:
        raise SystemExit("Используйте --register или --analyze")
