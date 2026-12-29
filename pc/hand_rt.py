"""Inference for the pinned Hand5 CSPNeXt-m/RTMCC checkpoint using torch ops."""
import torch
from torch.nn import functional as F
from pc.batch_hands import *
from functools import lru_cache
torch.set_num_threads(3)
torch.set_num_interop_threads(1)

def weights():
    safe=[(np._core.multiarray._reconstruct,'numpy.core.multiarray._reconstruct'),np.ndarray,np.dtype]
    safe += [type(np.dtype(t)) for t in ['int32','int64','float32','float64','bool','uint8']]
    with torch.serialization.safe_globals(safe):
        d=torch.load(model_path('rtmpose'),map_location='cpu',weights_only=True)['state_dict']
    # Fuse inference batch normalization.
    for key in list(d):
        if key.endswith('.bn.weight'):
            p=key[:-10]
            scale=d[key]/(d[p+'.bn.running_var']+1e-5).sqrt()
            d[p+'.w']=(d[p+'.conv.weight']*scale[:,None,None,None]).contiguous(memory_format=torch.channels_last)
            d[p+'.b']=d[p+'.bn.bias']-scale*d[p+'.bn.running_mean']
    return d

d=weights()
def conv(x,p,stride=1,groups=1):
    w=d[p+'.w']
    return F.silu(F.conv2d(x,w,d[p+'.b'],stride,w.shape[-1]//2,groups=groups))

def norm(x,key):
    return x*d[key]/(x.square().mean(-1,keepdim=True).sqrt().clamp(min=1e-5))

def net(x):
    for i in range(3):
        x=conv(x,'backbone.stem.'+str(i),2 if i==0 else 1)
    for k,n in enumerate((2,4,4,2),1):
        p='backbone.stage'+str(k)
        x=conv(x,p+'.0',2)
        if k==4:
            x=conv(x,p+'.1.conv1')
            x=conv(torch.cat([x]+[F.max_pool2d(x,j,1,j//2) for j in (5,9,13)],1),p+'.1.conv2')
        p+='.2' if k==4 else '.1'
        y=conv(x,p+'.main_conv')
        for j in range(n):
            b=p+'.blocks.'+str(j)
            z=conv(y,b+'.conv1')
            z=conv(z,b+'.conv2.depthwise_conv',groups=z.shape[1])
            z=conv(z,b+'.conv2.pointwise_conv')
            y=z if k==4 else y+z
        x=torch.cat((y,conv(x,p+'.short_conv')),1)
        att=F.conv2d(x.mean((2,3),keepdim=True),d[p+'.attention.fc.weight'],d[p+'.attention.fc.bias'])
        x=conv(x*F.hardsigmoid(att),p+'.final_conv')
    x=F.conv2d(x,d['head.final_layer.weight'],d['head.final_layer.bias'],padding=3).flatten(2)
    x=F.linear(norm(x,'head.mlp.0.g'),d['head.mlp.1.weight'])
    uv=F.silu(F.linear(norm(x,'head.gau.ln.g'),d['head.gau.uv.weight']))
    u,v,base=uv.split([512,512,128],-1)
    q,k=(base.unsqueeze(-2)*d['head.gau.gamma']+d['head.gau.beta']).unbind(-2)
    att=F.relu((q@k.transpose(1,2))/(128**.5)).square()
    x=x*d['head.gau.res_scale.scale']+F.linear(u*(att@v),d['head.gau.o.weight'])
    return [F.linear(x,d['head.cls_'+axis+'.weight']) for axis in 'xy']

@lru_cache(maxsize=1)
def boxes(name):
    path=OUT/'mediapipe'/(name+'.json')
    if not path.exists(): raise RuntimeError('Run MediaPipe first: '+name)
    return json.loads(path.read_text())['frames']

@torch.inference_mode()
def predict(img,name,idx):
    crops=[];squares=[]
    for hand in boxes(name)[idx][2]:
        xy=np.array(hand['pts'])[:,:2]
        low,high=xy.min(0),xy.max(0)
        size=max(48,(high-low).max()*1.38)
        origin=(low+high-size)/2
        mat=np.float32([[1,0,-origin[0]],[0,1,-origin[1]]])*256/size
        crops.append(cv.warpAffine(img,mat,(256,256)))
        squares.append((origin,size))
    if not crops:return []
    rgb=np.stack(crops)[:,:,:,::-1].astype('float32')
    rgb-=np.float32([123.675,116.28,103.53])
    rgb/=np.float32([58.395,57.12,57.375])
    a,b=net(torch.from_numpy(rgb).permute(0,3,1,2))
    xy=torch.stack([a.argmax(-1),b.argmax(-1)],-1).numpy()/512
    score=torch.minimum(a.amax(-1),b.amax(-1)).numpy()
    return [dict(roi='mediapipe',pts=np.column_stack((xy[i]*size+origin,score[i])).round(3).tolist())
            for i,(origin,size) in enumerate(squares)]

if __name__=='__main__':
    run('rtmpose',predict)
