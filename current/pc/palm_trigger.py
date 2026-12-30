"""Causal XIAO capture and StackChan review prototypes. No commands are executed."""
import struct
import numpy as np
from pc.v6_reference import POSES

class Palm:
    """Keep the first frame in a three-frame ring during start confirmation."""
    def __init__(self,hits=3):
        if hits not in (2,3):raise ValueError('use two or three samples')
        self.hits=hits
        self.last=-1
        self.clear()
    def clear(self):
        self.live=False
        self.rise=0
        self.low=0
        self.first=None
        self.sent=False
        self.off=0
    def push(self,i,t,palm,fist):
        if t<=self.last:return ''
        if self.last>=0 and t-self.last>=120:self.clear()
        self.last=t
        if fist>=.65:
            self.clear()
            return 'cancel'
        self.rise=self.rise+1 if palm>=.70 else 0
        self.low=self.low+1 if palm<.35 else 0
        if not self.live and self.rise==self.hits:
            self.first=i-self.hits+1
            self.live=True
            self.sent=False
            return 'wake'
        if not self.live:return ''
        if i==self.first+2 and self.hits==2:return 'third'
        if i<self.first+4:return ''
        if not self.sent and palm<.35:
            self.sent=True
            return 'verify'
        if self.low>=4:
            self.live=False
        return ''

# The payload extends the 14+1 frame in frame.hpp with marker scores,
# single-frame appearance scores and the phase. Little endian, no padding.
SIZE=84+3+len(POSES)
def pack(i,t,xy,score,op,cl,phase):
    pts=np.rint(np.clip(xy,0,1)*65535).astype(int)
    center=(pts[[0,4,7,10,12]].sum(0)+2)//5
    b=bytearray(struct.pack('<BII',2,i,round(t)))
    for x,y in [*pts,center]:
        b.extend(struct.pack('<HHB',x,y,255))
    b.extend(bytes([phase,round(float(op)*255),round(float(cl)*255)]))
    b.extend(np.rint(score*255).astype('uint8').tobytes())
    assert len(b)==SIZE
    return bytes(b)

def decode(packet):
    if len(packet)!=SIZE or packet[0]!=2:raise ValueError('invalid packet')
    seq,t=struct.unpack_from('<II',packet,1)
    pts=np.array([struct.unpack_from('<HHB',packet,9+5*i) for i in range(15)])
    if not pts[:,2].all() or not np.array_equal((pts[[0,4,7,10,12],:2].sum(0)+2)//5,pts[14,:2]):
        raise ValueError('invalid palm')
    return seq,t,pts[:14,:2]/65535,np.frombuffer(packet[87:],np.uint8)/255,packet[84],packet[85]/255,packet[86]/255

def features(xy):
    pts=xy*[800,450]
    wrist=pts[:,0:1]
    scale=np.maximum(24,np.maximum(np.linalg.norm(pts[:,0]-pts[:,7],axis=1),np.linalg.norm(pts[:,4]-pts[:,12],axis=1)))
    return ((pts[:,[3,4,6,7,9,11,12,13]]-wrist)/scale[:,None,None]).reshape(len(xy),-1)

def fit_bank(fold,exclude):
    mask=fold['clip']!=exclude
    y=fold['poses'][mask]
    x=features(fold['xy'][mask])
    return {p:np.median(x[y==j],0).tolist() for j,p in enumerate(POSES) if (y==j).any()}

class Review:
    """One pass per fresh open palm, never map confirmation hints to keyboard events."""
    def __init__(self,bank,gated=True,single=False):
        self.gated=gated
        self.single=single
        self.origin=None
        self.bank=bank
        self.armed=not gated
        self.last=-1;self.seq=-1;self.pending=''
        self.last_action='';self.ignore_until=-1
    def stop(self):
        self.armed=not self.gated
        self.pending=''
        self.last_action=''
    def push(self,packet):
        i,t,p,s,phase,op,cl=decode(packet)
        if t<=self.last or i<=self.seq:return ''
        self.last=t;self.seq=i
        if cl>=.65 or phase==3:
            self.stop()
            return 'cancel'
        if phase==4:
            return 'buffered'
        if phase==1:
            self.armed=True
            self.origin=features(p[None])[0]
            self.pending=''
            self.last_action=''
            return 'armed'
        if not self.armed or phase!=2:return ''
        # Stack-side prototype agreement fitted on other recordings.
        x=features(p[None])[0]
        costs=np.array([np.linalg.norm(x-self.bank[v]) if v in self.bank else 1e6 for v in POSES])
        best=int(np.argmax(s))
        label=POSES[best]
        if label=='closed' and s[best]>.60:
            self.stop()
            return 'cancel'
        if label in ('open','transition','tilt','closed') or s[best]<.50 or costs[best]>costs.min()+.60:
            self.pending=''
            return ''
        if self.single and (self.origin is None or np.linalg.norm(x-self.origin)<.5):
            return ''
        if not self.single and (self.pending!=label or t-self.proposed>100):
            self.pending=label
            self.proposed=t
            return ''
        if self.last_action==label and t<self.ignore_until:
            self.ignore_until=t+250
            return ''
        self.armed=not self.gated
        self.last_action=label
        self.ignore_until=t+250
        return label

def meets_deadlines(second_ms,completed_ms,ack_ms):
    """Common capture clock, through positive host input acknowledgement."""
    if ack_ms is None or ack_ms<second_ms:return False
    return ack_ms<=min(second_ms+40,completed_ms+40)
