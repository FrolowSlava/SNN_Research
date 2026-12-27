"""Аудит резерва до формирования пар. Никаких обращений к test или симулятору."""
import numpy as np
from normalized_plan import reserve, RESULTS, atomic_json, sha, require

def compare(x,y,ids):
    # Равновесная яркость каналов. Контраст — пространственное SD по пикселям.
    light=[]; contrast=[]
    for group in np.array_split(x,80):
        a=group.mean(axis=3)
        light.extend(a.mean((1,2)))
        contrast.extend(a.std((1,2)))
    report={}
    for name,v in (("brightness",np.array(light)),("contrast",np.array(contrast))):
        def stats(t):
            return dict(n=len(t),mean=float(t.mean()),sd=float(t.std(ddof=1)),
                        quantiles=np.quantile(t,[.05,.25,.5,.75,.95]).tolist())
        def pair(a,b):
            grid=np.unique(np.r_[a,b])
            gap=np.max(abs(np.searchsorted(np.sort(a),grid,"right")/len(a)-
                           np.searchsorted(np.sort(b),grid,"right")/len(b)))
            return dict(train=stats(a),pool=stats(b),shift_sd=float((b.mean()-a.mean())/a.std(ddof=1)),
                        cdf_gap=float(gap))
        grouped=[pair(v[y==d],v[ids[y[ids]==d]]) for d in range(10)]
        weighted=sum(r["pool"]["mean"]*r["train"]["n"]/len(y) for r in grouped)
        report[name]=dict(overall=pair(v,v[ids]),digits=grouped,reweighted_mean=weighted)
    tc=np.bincount(y); pc=np.bincount(y[ids],minlength=10)
    report.update(train_counts=tc.tolist(),pool_counts=pc.tolist(),
                  class_tv=float(.5*abs(tc/len(y)-pc/len(ids)).sum()),
                  pool_sha256=sha(np.asarray(ids,dtype="<i8").tobytes()))
    return report

if __name__=="__main__":
    x,y,ids,hist=reserve()
    report=compare(x,y,ids)
    require(report["pool_counts"]==hist["available"],"Состав резерва")
    atomic_json(RESULTS/"pool.json",report)
