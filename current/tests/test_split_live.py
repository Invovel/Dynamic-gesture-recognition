"""Wire and image parity without a physical serial device."""
import unittest
import struct
from io import BytesIO
import numpy as np

from pc.split_live import unpack, DETAIL, step
from pc.bench_usb import HEADER,read_frame
from pc.split_probe import reduced

class SplitTest(unittest.TestCase):
    def test_light_wire(self):
        meta=180 | 0x30000 | (2<<20) | (1<<24)
        header=HEADER.pack(b'GS9!',ord('P'),0x3660,3,10000,12000,135000,meta,
                           20,84,3600*128+(180<<20),3600*3+(36<<20))
        r,data=read_frame(BytesIO(header+self.packet(14)),None,split=True)
        self.assertEqual((r['ae_level'],r['background'],r['nonmirror']),(-1,2,1))
        self.assertEqual((r['gray'],r['edge'],r['bright_pct'],r['dark_pct']),(128,3,5,1))
        unpack(r,data,'P')

    def test_local_proposal(self):
        r={'frame':3,'rotation':180,'nonmirror':1,'alternate':1}
        payload=self.packet(0)+DETAIL.pack(-1,-.4,1,1,154,108)+bytes(12288)
        self.assertIsNotNone(unpack(r,payload,'L')[-1])
        self.assertEqual(r['inside'],0)
        self.assertLess(r['local'],0)

    def test_guided_transitions(self):
        self.assertEqual(step(0),(2,'V',5))
        self.assertEqual(step(17),(4,'V',12))
        self.assertEqual(step(41),(6,'P',16))
        self.assertEqual(step(63),(7,'L',0))

    def packet(self,n):
        return struct.pack('<BII',1,3,10)+b''.join(
            struct.pack('<HHB',22000,34500,i<n or i==14) for i in range(15))

    def test_center_excluded(self):
        r={'frame':3,'rotation':180,'nonmirror':1}
        unpack(r,self.packet(9),'P')
        self.assertEqual((r['inside'],r['palm']),(9,1))
        unpack(r,self.packet(10),'P')
        self.assertEqual(r['inside'],10)

    def test_nonmirrored_crop(self):
        r={'frame':3,'rotation':180,'nonmirror':1}
        raw=np.random.default_rng(341).integers(256,size=(240,320),dtype=np.uint8)
        crop=np.rot90(raw[30:210],2)
        payload=self.packet(14)+DETAIL.pack(.5,.25,32,40,154,108)
        payload+=reduced(crop,'box').tobytes()+reduced(crop[40:148,32:186],'box').tobytes()+raw.tobytes()
        images=unpack(r,payload,'V')
        self.assertEqual(r['match'],1)
        self.assertTrue(np.array_equal(images[2],np.rot90(raw,2)))
        self.assertTrue(np.array_equal(images[2][30:210],crop))
        with self.assertRaises(ValueError):unpack({'frame':3,'rotation':180,'nonmirror':0},payload,'V')
        with self.assertRaises(ValueError):unpack({'frame':3,'rotation':0},payload,'V')
        payload=payload[:100]+bytes([payload[100]^1])+payload[101:]
        unpack(r,payload,'V')
        self.assertEqual(r['match'],0)

    def test_reject_not_stale(self):
        r={'frame':3,'rotation':180,'nonmirror':1}
        payload=self.packet(0)+DETAIL.pack(-1,0,0,0,0,0)+bytes(6144)
        images=unpack(r,payload,'L')
        self.assertIsNone(images[-1])
        self.assertEqual(r['local'],'')
        with self.assertRaises(ValueError):unpack(r,payload+b'1','L')
        with self.assertRaises(ValueError):unpack(r,payload,'P')
        with self.assertRaises(ValueError):unpack({'frame':4,'rotation':180,'nonmirror':1},payload,'L')
