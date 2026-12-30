"""Runtime checks plus consistency tests against the local S01–S04 build."""
import sqlite3
import unittest
import numpy as np
from pc.whitelist import OUT,match,match_descriptor,load_model,describe
from pc.gesture_catalog import posture
from pc.stream import motion

class Runtime(unittest.TestCase):
    def test_reject(self):
        points=np.full((5,2,15,2),np.nan)
        for role in ['L','R','B']:
            self.assertFalse(match(points,range(5),role)['accepted'])
        self.assertFalse(match(points[:1],[0])['accepted'])
        with self.assertRaises(ValueError):describe(points,[1,2,3,4,4])

    def test_mirror(self):
        hand=np.array([[250,300],[270,290],[290,275],[310,260],[330,250],
          [280,230],[280,210],[280,190],[280,170],[250,225],[250,200],[250,180],
          [250,150],[225,230],[225,210],[225,200],[225,190],[210,242],[210,225],[210,210],[210,200]],float)
        base=posture(hand)[-1]
        for dx,label in [(-60,'整掌向左'),(60,'整掌向右')]:
            self.assertEqual(motion(base,posture(hand+[dx,0])[-1],None,None),label)

@unittest.skipUnless((OUT/'gestures.sqlite').exists(),'local recordings unavailable')
class Database(unittest.TestCase):
    def setUp(self):
        self.db=sqlite3.connect((OUT/'gestures.sqlite').resolve().as_uri()+'?mode=ro',uri=True)
        self.addCleanup(self.db.close)
    def one(self,stmt):
        return self.db.execute(stmt).fetchone()
    def test_classification(self):
        self.assertEqual(self.one('pragma integrity_check'),('ok',))
        self.assertEqual(self.one("select count(*),sum(direct),count(distinct clip) from classified_frames where family<>'' and action<>''"),(27312,9126,59))
        self.assertEqual(self.one("select count(*),count(distinct category),sum(best_samples>0) from action_catalog where category=canonical"),(657,29,657))
        self.assertEqual(self.one("select count(*) from (select source from signatures where level='相位' group by source having count(distinct engine)=3)"),(657,))
        self.assertEqual(self.one('select count(*),sum(n),sum(overlaps) from action_links'),(123,599,28))
        self.assertEqual(self.one("select count(*) from detectors d left join classified_frames f on d.clip=f.clip and d.frame=f.frame where f.direct is not 1"),(0,))
        self.assertEqual(self.one("select count(*) from source_intervals where category=''"),(0,))
        self.assertEqual(self.one('select count(*),sum(profiled),sum(windows) from families'),(11,46,48))
    def test_no_leakage(self):
        self.assertEqual(self.one("select count(*),count(distinct clip) from crosscheck"),(145,30))
        self.assertEqual(self.one("select count(*) from crosscheck c join examples e on c.neighbor=e.sample where e.clip=c.clip"),(0,))
        self.assertEqual(self.one("select count(*) from crosscheck c join playback p using(clip)"),(0,))
        self.assertEqual(self.one("select count(*),sum(joint='反向待核') from playback"),(262,43))
    def test_matching(self):
        model=load_model()
        labels={x[0] for x in self.db.execute('select label from allowlist')}
        self.assertEqual(set(model['enabled']),labels)
        for proto in model['templates']:
            d=dict(path=proto['paths'][0],role=proto['role'],thumb='未定')
            res=match_descriptor(d,model)
            self.assertEqual(res['accepted'],proto['label'] in labels)
            if res['accepted']:
                self.assertEqual(res['label'],proto['label'])
                prev=model['reverse'][res['label']]
                self.assertFalse(match_descriptor(d,model,prev,350)['accepted'])
                self.assertTrue(match_descriptor(d,model,prev,1300)['accepted'])
                self.assertFalse(match_descriptor(d,model,proposal=prev)['accepted'])
if __name__=='__main__':unittest.main()
