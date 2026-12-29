"""Export headers and parity fixtures for the portable ESP32-S3 kernels."""
import sys,json,csv,struct
import numpy as np
from pathlib import Path
from pc.whitelist import OUT as WH
OUT=WH.parent/'edge_v1'
def emit(name,arr):
    kind={'int8':'int8_t','int32':'int32_t','float32':'float'}[str(arr.dtype)]
    vs=[format(float(v),'.9e')+'f' if kind=='float' else str(int(v)) for v in arr.flat]
    return 'static constexpr '+kind+' '+name+'[]={\n'+',\n'.join(','.join(vs[i:i+32]) for i in range(0,len(vs),32))+'};\n'
def pack(version):
    assert version=='triad', 'Review fixtures use the triad model'
    dest=OUT/'include'
    dest.mkdir(exist_ok=True)
    with np.load(OUT/version/'student_int8.npz') as f:
        content=''.join(emit(k,f[k]) for k in f.files)
    (dest/'student_weights.hpp').write_text('#pragma once\n#include <cstdint>\nnamespace student_weights {\n'+content+'}\n',encoding='ascii')
    db=json.loads((OUT/'review.json').read_text(encoding='utf8'))
    assert len(db['features'])==6 and db['weights']==[1,1,1,1,1,.8]
    matrix=np.array([[r['code'],*r['v']] for r in db['prototypes']],np.int8)
    (dest/'review_weights.hpp').write_text('#pragma once\n#include <cstdint>\nnamespace review_weights {\n'+emit('entries',matrix)+'}\n',encoding='ascii')
    with np.load(OUT/'images.npz') as d,np.load(OUT/version/'predictions.npz') as p:
        ids=np.where(np.char.startswith(d['clip'],'D'))[0][::10]
        with (OUT/'parity.bin').open('wb') as f:
            for i in ids:
                f.write(d['images'][i].tobytes())
                f.write(p['quant'][i].astype('<f4').tobytes())
    # Pre-segmented S04 coordinates for host-side verification of the robot kernel.
    with np.load(OUT/'images.npz') as d,np.load(OUT/version/'predictions.npz') as p:
        clip,ts=d['clip'],d['ms']
        coords=p['quant'][:,:28].reshape(-1,14,2)/4+.5
        ok=(p['quant'][:,-1]>=0)
        with (OUT/'replay.csv').open(encoding='utf-8-sig') as f, (OUT/'review_test.bin').open('wb') as t:
            for x in csv.DictReader(f):
                mask=(clip==x['clip'])&(ts>=int(x['start_ms'])-80)&(ts<int(x['end_ms'])+80)
                left=x['role']=='L'
                rev=x['v1']=='反向待核'
                cls=db['labels'].index(x['tiny_label'])+1 if left and not rev and x['tiny_label'] else 0
                t.write(struct.pack('<BBBB',int(mask.sum()),left,rev,cls))
                for i in np.where(mask)[0]:
                    t.write(struct.pack('<I',int(round(ts[i]))))
                    for a,b in coords[i]:
                        good=bool(ok[i] and 0<=a<=1 and 0<=b<=1)
                        t.write(struct.pack('<HHB',int(a*65535+.5) if good else 0,int(b*65535+.5) if good else 0,good))
    (OUT/'selected.txt').write_text(version,encoding='ascii')
    print(version,'dictionary',matrix.nbytes,'bytes',len(ids),'images')
if __name__=='__main__':pack(sys.argv[1])
