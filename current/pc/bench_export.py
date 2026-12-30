"""Export local V9 weights for the isolated USB performance test only."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

from pc.v9_direction import ROOT, Model
from pc.v9_turn import TurnModel
from pc.v9_early import FOLDER

def export(dest):
    def vector(name, values):
        a = np.asarray(values, np.float32)
        if not np.isfinite(a).all():
            raise ValueError(name)
        out.write('constexpr float '+name+'[]={'+','.join(f'{x:.9e}f' for x in a.flat)+'};\n')

    folder = ROOT/'Models/v9'
    with dest.open('w',encoding='ascii') as out:
        out.write('#pragma once\nnamespace weights {\n')
        for key in ('direction','axis'):
            m = Model(folder/(key+'.npz'))
            assert m.w.shape == (40,24) and m.v.shape == (24,5 if key=='direction' else 4)
            for name in ('w','b','v','a'):
                vector(key+name,getattr(m,name))
        turn = TurnModel.load(folder/'turn-screen.npz')
        for name in ('scale','detect','orient'):
            vector(name,getattr(turn,name))
        forest = ET.parse(FOLDER/'prefix.xml').getroot()[0]
        assert int(forest.findtext('var_count'))==41
        assert list(map(int,forest.findtext('class_labels').split()))==list(range(7))
        roots = []
        nodes = []
        for tree in forest.find('trees'):
            roots.append(len(nodes))
            src=iter(tree.find('nodes'))
            def walk(depth):
                n=next(src)
                assert int(n.findtext('depth'))==depth
                i=len(nodes)
                nodes.append(None)
                split=n.find('splits/_')
                if split is None:
                    nodes[i]=(0.,0,255,int(n.findtext('norm_class_idx')))
                else:
                    walk(depth+1)
                    nodes[i]=(float(split.findtext('le')),len(nodes),int(split.findtext('var')),0)
                    walk(depth+1)
            walk(0)
            assert next(src,None) is None
        assert len(nodes)<65536 and len(roots)==100
        out.write('struct Node{float split;unsigned short right;unsigned char var,label;};\n')
        out.write('constexpr unsigned short roots[]={'+','.join(map(str,roots))+'};\n')
        out.write('constexpr Node trees[]={\n')
        for val,right,var,label in nodes:
            out.write(f'{{{val:.9e}f,{right},{var},{label}}},\n')
        out.write('};\n}\n')

if __name__=='__main__':
    (ROOT/'build').mkdir(exist_ok=True)
    export(ROOT/'build/bench_weights.hpp')
