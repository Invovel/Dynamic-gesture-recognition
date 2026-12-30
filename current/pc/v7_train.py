"""Train a pose-aware preview monitor. V6 is read-only and the landmark head is frozen."""
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from pc.v6_reference import CLIPS, POSES, OUT

DEST = OUT.parent/'edge_v7'


def preview(x):
    x = F.avg_pool2d(x.float()[:, None]/255, 2)
    bg = F.avg_pool2d(x, 5, 1, 2, count_include_pad=False)
    return torch.cat([(x-.5)*2, ((x-bg)*5).clamp(-1, 1)], 1)


def earlier():
    import cv2 as cv
    import sqlite3
    path = DEST/'aux_06_09.npz'
    if path.exists():
        with np.load(path) as z:
            return z['x'], z['y']
    db = sqlite3.connect((OUT.parent/'hold_study/hold.sqlite').as_uri()+'?mode=ro',uri=True)
    x, y = [], []
    for k in range(6,10):
        labels = {}
        for a,b,pose,axis in db.execute(
            'select start_frame,end_frame,pose,axis from poses where clip=? and span_ms>=300',
            (f'D{k:02d}',)):
            if pose == 'fist':
                label = 'closed'
            elif pose in ('pair','triple') and axis in ('上','下'):
                label = 'raised' if axis=='上' else 'lowered'
            elif pose=='open' and axis=='上':
                label = 'open'
            else:
                continue
            for i in range(a+4,b-3,4):
                labels[i] = POSES.index(label)
        assert labels and 1 in labels.values()
        cap = cv.VideoCapture(str(OUT.parent/'recordings/raw'/f'P01_S04_L_stream_{k:04d}.mp4'))
        for i in range(max(labels)+1):
            if not cap.grab():
                raise ValueError((k,i))
            if i in labels:
                ok, im = cap.retrieve()
                if not ok:
                    raise ValueError((k,i))
                gray = cv.resize(cv.cvtColor(im,cv.COLOR_BGR2GRAY),(112,72),interpolation=cv.INTER_AREA)
                x.append(cv.flip(gray,1)[:,8:96].copy())
                y.append(labels[i])
        cap.release()
    db.close()
    np.savez(path,x=x,y=y)
    return np.array(x),np.array(y)


def samples():
    with np.load(OUT/'fold_0.npz') as d:
        clips, y = d['clip'], d['poses']
    # Read manual span indices only, never the fitted outputs of the full-data model.
    x = np.concatenate([np.load(OUT/f'D{k}_input.npy') for k in CLIPS])
    assert np.array_equal(clips, np.repeat(CLIPS, [len(np.load(OUT/f'D{k}_input.npy')) for k in CLIPS]))
    # Old clips are auxiliary only. Ambiguous up/down examples have no direction label.
    with np.load(OUT/'extra.npz') as z:
        mask = z['y'] > 0
        aux = z['imgs'][mask]
        labels = z['y'][mask]-1
    old, old_y = earlier()
    labels = np.r_[labels,old_y]
    return (preview(torch.from_numpy(np.concatenate([x,aux,old]))),
            torch.tensor(np.r_[y,labels],dtype=torch.long),
            torch.tensor(np.r_[clips,np.zeros(len(labels),int)]))


def model():
    layers = []
    c = 2
    for n, stride in [(12,2),(24,2),(32,1),(48,2)]:
        layers.extend([nn.Conv2d(c,n,3,stride,1,bias=False),nn.BatchNorm2d(n),nn.ReLU()])
        c = n
    return nn.Sequential(*layers,nn.AvgPool2d(2),nn.Flatten(),nn.Linear(288,48),nn.ReLU(),
                         nn.Linear(48,len(POSES)))


def augment(x):
    b = len(x)
    transform = torch.eye(2,3).repeat(b,1,1)
    scale = .84 + torch.rand(b)*.34
    transform[:,0,0] = transform[:,1,1] = scale
    transform[:,:,2] = torch.rand(b,2)*.30-.15
    grid = F.affine_grid(transform,x.size(),align_corners=False)
    x = F.grid_sample(x,grid,padding_mode='border',align_corners=False)
    x *= .75+.55*torch.rand(b,1,1,1)
    x[:,0] += .36*torch.rand(b,1,1)-.18
    return x


def train(marker=False):
    torch.set_num_threads(4)
    DEST.mkdir(exist_ok=True)
    x,y,clip = samples()
    if marker:
        from pc.v6_marker import model as marker_model
        # Include transition and unlabelled negatives except at hand-labelled boundaries.
        from pc.v6_reference import SPANS
        y = torch.where(y<0,0,torch.where(y<2,y+1,0))
        for k in CLIPS:
            offset = int(torch.where(clip==k)[0][0])
            end = int(torch.where(clip==k)[0][-1])+1
            for pose in ('open','closed'):
                for a,b in SPANS[k].get(pose,()):
                    y[max(offset,offset+a-2):offset+a] = -1
                    y[offset+b+1:min(end,offset+b+3)] = -1
        with np.load(OUT/'extra.npz') as d:
            neg = preview(torch.from_numpy(d['imgs'][d['y']==0]))
            x = torch.cat([x,neg])
            zeros = torch.zeros(len(neg),dtype=torch.long)
            y,clip = torch.cat([y,zeros]),torch.cat([clip,zeros])
    for test in (*CLIPS,0):
        torch.manual_seed(172)
        net = marker_model() if marker else model()
        idx = torch.where((y>=0)&((clip!=test) if test else (clip>=0)))[0]
        counts = torch.bincount(y[idx],minlength=3 if marker else len(POSES))
        weights = (counts.float().clamp_min(15)/100)**(-.6)
        opt = torch.optim.AdamW(net.parameters(),lr=.003)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,32,eta_min=.0001)
        for epoch in range(32):
            for group in idx[torch.randperm(len(idx))].split(96):
                loss = F.cross_entropy(net(augment(x[group])),y[group],weight=weights)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sched.step()
        net.eval()
        mask = clip==test if test else clip>0
        with torch.no_grad():
            scores = torch.cat([net(block).softmax(1) for block in x[mask].split(96)])
        valid = y[mask]>=0
        print(test, counts.tolist(), float((scores.argmax(1)[valid]==y[mask][valid]).float().mean()),flush=True)
        tag = 'signal' if marker else 'gate'
        np.savez(DEST/f'{tag}_{test}.npz',scores=scores.numpy(),counts=counts.numpy(),clip=clip[mask].numpy())
        torch.save(net.state_dict(),DEST/f'{tag}_{test}.pt')


if __name__=='__main__':
    train()
