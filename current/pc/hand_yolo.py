"""Hand-only Pose26 checkpoint. Evaluate raw, unannotated frames."""
import torch
from pc.batch_hands import *
os.environ['YOLO_CONFIG_DIR']=str(ROOT/'build/yolo_settings')
Path(os.environ['YOLO_CONFIG_DIR']).mkdir(parents=True, exist_ok=True)
os.environ['YOLO_OFFLINE']='true'

import ultralytics.nn.modules.block as b
import ultralytics.nn.modules as m
from ultralytics.nn.modules.block import RealNVP
from ultralytics.nn.tasks import PoseModel
from torch import nn
torch.set_num_threads(3)
torch.set_num_interop_threads(1)
allowed=[PoseModel,RealNVP,m.Conv,m.C2PSA,m.SPPF,m.Pose26,m.Attention,m.Bottleneck,b.PSABlock,
         b.C3k,m.DWConv,b.C3k2,m.Concat,nn.Tanh,nn.Linear,nn.ModuleList,nn.BatchNorm2d,nn.Upsample,
         nn.MaxPool2d,nn.Sequential,nn.Identity,nn.Conv2d,nn.SiLU]
with torch.serialization.safe_globals(allowed):
    model=torch.load(model_path('yolo'),map_location='cpu',weights_only=True)['model'].float().eval()
print(model.names, model.model[-1].kpt_shape, flush=True)
model.fuse(verbose=False)
model=model.to(memory_format=torch.channels_last)

@torch.inference_mode()
def predict(img,name,idx):
    h,w=img.shape[:2]
    # 384 x 224 with symmetric vertical letterbox
    x=cv.resize(img,(384,216))
    x=cv.copyMakeBorder(x,4,4,0,0,cv.BORDER_CONSTANT,value=(114,114,114))
    t=torch.from_numpy(cv.cvtColor(x,cv.COLOR_BGR2RGB)).permute(2,0,1).unsqueeze(0).float()/255.
    out=model(t)[0][0]
    if out.shape[0]==68:
        rows=out.T.contiguous().numpy()
        rows=rows[rows[:,4]>=.2]
        if not len(rows):return []
        boxes=rows[:,:4].copy()
        boxes[:,:2]-=boxes[:,2:]/2
        ids=cv.dnn.NMSBoxes(boxes.tolist(),rows[:,4].tolist(),.2,.45)
        rows=rows[np.asarray(ids,dtype=int).flatten()]
    else:
        assert out.shape[1]==69, out.shape
        rows=out.numpy()
    result=[]
    for row in rows[:4]:
        if row[4]<.2:continue
        pts=row[-63:].reshape(21,3).copy()
        pts[:,1]-=4
        pts[:,:2]*=w/384
        result.append(dict(score=round(float(row[4]),4),pts=pts.round(3).tolist()))
    return result

def reversed_input(img,name,idx):
    rows=predict(cv.flip(img,1),name,idx)
    for hand in rows:
        for pt in hand['pts']:
            pt[0]=img.shape[1]-1-pt[0]
    return rows

if __name__=='__main__':
    if '--flip' in sys.argv:
        from pc.distill import key
        ids={'A09','A10','A11','A13','B0010','B0011','B0019','B0023','B0024',
             'B0026','B0027','B0028','B0029','B0030'}
        names={p.stem for p in RAW.glob('P01_S0[12]_*.mp4') if key(p.stem) in ids}
        run('yolo',reversed_input,names,'_flip')
    else:
        run('yolo',predict)
