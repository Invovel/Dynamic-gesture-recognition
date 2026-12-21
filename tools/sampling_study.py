"""SHREC-17 skeleton-only paired comparisons. Run from project root with NumPy."""
from pathlib import Path
import csv
import hashlib
import pickletools
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "References/DD-Net/data/SHREC"
OUT = ROOT / "build/sampling"
HASH = {"train":"e7fbc94eeeec9a210a19e34eee38f50fa82c013b12cc373f9ea4a88ba58eb82c",
        "test":"c0b10e831bf3ba0f9d227bfc0839a37ed3b0193902cb2e555fe3924eacbabd73"}
# Zero-based DD-Net indices. Thumb base is an anatomical proxy for CMC.
SETS = {
    "old14":[0,3,4,5,6,7,9,10,11,13,14,17,18,21],
    "new14":[0,2,3,5,6,7,9,10,11,13,14,15,18,19],
    "new13":[0,3,5,6,7,9,10,11,13,14,15,18,19],
    "lite11":[0,3,5,6,7,9,10,11,13,14,18],
}

def sparse(n):
    """Start, every fifth sample and the last available observation."""
    return sorted({0, *range(4, n, 5), n-1})


def load(split):
    # Extract literal arrays only. Never execute pickle instructions.
    data = (DATA / (split+".pkl")).read_bytes()
    if hashlib.sha256(data).hexdigest() != HASH[split]:
        raise ValueError("Unexpected DD-Net data version")
    poses, labels, section = [], [], "pose"
    for op, arg, _ in pickletools.genops(data):
        if op.name == "BINUNICODE" and arg.endswith("label"):
            section = arg
        if op.name == "BINBYTES" and section == "pose":
            poses.append(np.frombuffer(arg, "<f4").reshape(-1,22,3))
        if op.name == "SHORT_BINBYTES" and section == "coarse_label" and len(arg)==2:
            labels.append(int.from_bytes(arg, "little"))
    assert len(poses)==len(labels)=={"train":1960,"test":840}[split]
    return poses, np.array(labels)


def keyframes(p):
    # Causal proxy: rapid change of palm velocity since last transmission.
    center = p[:,[0,6,10,14,18]].mean(axis=1)
    sent = [0]
    for i in range(1,len(p)):
        gap = i - sent[-1]
        if gap >= 5 or (gap >= 2 and i >= 3 and np.linalg.norm(
                center[i]-center[i-1]-(center[i-1]-center[i-3])/2) > .005):
            sent.append(i)
    if sent[-1] != len(p)-1:
        sent.append(len(p)-1)
    return sent


def encode(p, ids, sampling):
    take = sparse(len(p)) if sampling == "skip" else keyframes(p) if sampling == "event" else np.arange(len(p))
    q = p[take]
    palm = q[:,[0,6,10,14,18]].mean(axis=1)
    shape = q[:,ids,:2] - palm[:,None,:2]
    # Equalize static pose weight across point counts. Only palm uses depth.
    f = np.column_stack([palm-palm[0], shape.reshape(len(q),-1)/np.sqrt(len(ids))])
    t = np.linspace(0,len(p)-1,20)
    right = np.clip(np.searchsorted(take,t),1,len(take)-1)
    a,b = np.asarray(take)[right-1], np.asarray(take)[right]
    z = (t-a) / (b-a)
    # Reconstruct only inside the observed prefix, for comparison at its end.
    return (f[right-1]*(1-z[:,None])+f[right]*z[:,None]).ravel(),len(take)


def predict(train, y, test):
    # Same deterministic 5-nearest-template baseline in every condition.
    norms = (train*train).sum(axis=1)
    dist = norms + (test*test).sum(axis=1)[:,None] - 2*(test@train.T)
    ix = np.argpartition(dist,4,axis=1)[:,:5]
    weight = 1/np.sqrt(1e-10+np.maximum(0,np.take_along_axis(dist,ix,axis=1)))
    return np.array([np.bincount(lbl, weights=w).argmax() for lbl,w in zip(y[ix],weight)])


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    tr, y = load("train")
    te, truth = load("test")
    print("lengths <20:",sum(len(p)<20 for p in tr),sum(len(p)<20 for p in te))
    rows,by_id=[],[]
    def run(name, samples, train_y, eval_y, test_ids, layout, method):
        features,counts=zip(*(encode(p,SETS[layout],method) for p in samples))
        train,test=np.split(np.array(features),[len(train_y)])
        pred=predict(train,train_y,test)
        correct=int((pred==eval_y).sum())
        mean=np.mean(counts[len(train_y):])
        rows.append([name,layout,method,len(eval_y),correct,round(100*correct/len(eval_y),2),round(mean,2)])
        print(*rows[-1])
        by_id.extend([name,layout,method,int(i),int(t),int(r)] for i,t,r in zip(test_ids,eval_y,pred))
    ti=np.array([len(p)>=20 for p in tr])
    vi=np.array([len(p)>=20 for p in te])
    prefix=[p[:20] for p in tr+te if len(p)>=20]
    for layout in SETS:
        for method in ["all","skip","event"]:
            run("first20",prefix,y[ti],truth[vi],np.flatnonzero(vi),layout,method)
        for method in ["all","skip"]:
            run("complete",tr+te,y,truth,np.arange(len(te)),layout,method)
    # Percentages use known clip ends and are offline diagnostic values only.
    for pct in [10,20,30,50,70]:
        obs=[p[:max(2,int(np.ceil(len(p)*pct/100)))] for p in tr+te]
        run(str(pct)+"%",obs,y,truth,np.arange(len(te)),"new14","all")
    for lo,hi,group in [(30,45,"30-45"),(20,9999,"20+")]:
        for window in ["first20","complete"]:
            for method in ["all","skip"]:
                ids=[i for i,p in enumerate(te) if lo<=len(p)<=hi]
                keys=set(ids)
                good=sum(t==r for w,l,m,i,t,r in by_id
                         if w==window and l=="new14" and m==method and i in keys)
                lengths=[20 if window=="first20" else len(te[i]) for i in ids]
                sent=np.mean([n if method=="all" else len(sparse(n)) for n in lengths])
                rows.append([group+"/"+window,"new14",method,len(ids),good,
                             round(100*good/len(ids),2),round(sent,2)])
                print(*rows[-1])
    for name,header,values in [
            ("comparison","window,points,sampling,n,correct,accuracy_pct,mean_sent",rows),
            ("predictions","window,points,sampling,test_id,true,predicted",by_id)]:
        with (OUT/(name+".csv")).open("w",newline="") as stream:
            w=csv.writer(stream)
            w.writerow(header.split(","))
            w.writerows(values)


if __name__=="__main__":
    main()
