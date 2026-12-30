"""Offline stream replay. Reference windows are read only by grading."""
import numpy as np
from pc.v6_reference import CLIPS, OUT, POSES, SPANS
from pc.palm_trigger import fit_bank, pack
from pc.palm_v7 import Capture, Review, thumbnail, motion, combine, stop_packet

DEST = OUT.parent/'edge_v7'


def load(k):
    assert k in CLIPS
    def scores(path):
        with np.load(path) as z:
            return z['scores'][z['clip']==k]
    with np.load(OUT/f'fold_{k}.npz') as z:
        bank = fit_bank(z,k)
        xy = z['xy'][z['clip']==k]
        pose = z['scores'][z['clip']==k]
    basic = scores(OUT/f'marker_{k}.npz')
    enhanced = scores(OUT/f'enhanced_{k}.npz')
    coarse = scores(DEST/f'gate_{k}.npz')
    op = .6*enhanced[:,1]+.4*basic[:,1]
    frames = np.load(OUT/f'D{k}_input.npy')
    t = np.load(OUT/f'D{k}_time.npy')
    assert all(len(z)==len(t) for z in (frames,xy,pose,op,coarse))
    return bank,xy,pose,coarse,op,basic[:,2],frames,t


def run(stream, fixed=None, auxiliary=True, trace=None):
    bank,xy,pose,coarse,op,cl,frames,t = stream
    gate,board = Capture(fixed),Review(bank)
    prev = None
    starts,events,cancels,keys = [],[],[],[]
    win = None
    for i,ms in enumerate(t):
        gray = thumbnail(frames[i])
        delta = motion(prev,gray)
        mode = gate.push(i,round(ms),op[i],cl[i],delta)
        prev = gray
        packet = None
        answer = ''
        if mode in ('stop','cancel'):
            packet = stop_packet(i,ms)
            board.push(packet,round(ms))
            if win is not None:
                win['exit'] = mode
            if mode=='cancel':
                cancels.append(i)
            win = None
        elif mode=='wake':
            if win is not None:
                win['exit'] = 'reopen'
            win = dict(first=gate.first,confirm=i,second=None)
            starts.append(win)
            keys.append(i)
            packet = pack(i,ms,xy[i],pose[i],op[i],0,1)
            board.push(packet,round(ms))
        elif mode=='verify':
            win.update(second=i,depart=gate.departure)
            keys.append(i)
            s = combine(pose[i],coarse[i]) if auxiliary and sum(pose[i,5:7])>=.5 else pose[i]
            packet = pack(i,ms,xy[i],s,op[i],0,2)
            answer = board.push(packet,round(ms))
            win['answer'] = answer
            win['top'] = POSES[s.argmax()]
            win['score'] = round(float(s.max()),3)
            if answer:
                events.append((i,answer))
            win = None
        if trace is not None:
            trace.append((i,ms,op[i],cl[i],delta,mode,packet,answer))
    return starts,events,cancels,keys,t


def targets(k):
    references = []
    for label in ('raised','lowered','right','left','back','thumb','middle'):
        for a,b in SPANS[k].get(label,[]):
            if k==18 and a==197 or k==21 and a==411:
                continue
            references.append((197 if k==18 and a==219 else a,b,label))
    return sorted(references)
