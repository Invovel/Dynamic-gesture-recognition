"""Shared ROI prediction for INT8 parameter packs."""
import torch
import torch.nn.functional as F
import numpy as np

def predict(images,model):
    with np.load(model/'student_int8.npz') as f:params={k:torch.tensor(f[k]).float() for k in f.files}
    output=[]
    for x in torch.tensor(images[:,None],dtype=torch.float32).split(96):
        bg=F.avg_pool2d(x,7,1,3,count_include_pad=False)
        x=((x-(bg+.5).floor())*2).clamp(-128,127)
        for i in range(6):
            w,b,s=[params[k+str(i)] for k in 'wbs']
            x=F.conv2d(x,w,b,2,1)*s[None,:,None,None] if i<4 else F.linear(x.flatten(1),w,b)*s
            if i<5:x=x.clamp(0,127).add(.5).floor()
        output.append(x)
    return torch.cat(output).numpy()
