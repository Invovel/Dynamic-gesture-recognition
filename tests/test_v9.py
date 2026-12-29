import unittest
import numpy as np
from pc.v8_flow import START,FIRST,VERIFY,EXTRA,STOP,CANCEL,profile,features,fist,IDS,hints
from pc.v9_direction import LABELS,MODEL,Model,describe,flip_features
from pc.v9_motion import MotionCamera,MotionReceiver
from pc.v9_trajectory import Evidence,Sample,measure,starting_bias,four_fingers_down,finger_pose,gesture_id
from pc.preview_events import Display,event_record


class EmptyBank:
    def prefetch(self,f):pass
    def distances(self,f):return {}


def turn(p):
    q=p.copy()
    q[:,0]=2*q[14,0]-q[:,0]
    return q


def closed():
    p=open_hand()
    for base,tip in ((4,3),(4,6),(7,9),(10,11),(12,13)):
        p[tip]=p[base]
    p[13]=p[6]
    p[6,:2]=p[4,:2]+[-.03,0]
    p[13,:2]=p[12,:2]+[.03,0]
    assert fist(features(p))
    return p


def open_hand():
    p=np.zeros((15,3))
    p[:14,:2]=np.array([[250,290],[290,255],[315,238],[349,219],
        [280,200],[300,151],[325,100],[250,194],[250,150],[250,90],
        [220,202],[191,105],[200,212],[142,120]])/[640,360]
    p[14]=p[[0,4,7,10,12]].mean(0)
    p[:,:2]=.65*(p[:,:2]-[.39,.53])+[.39,.54]
    return p


def landmarks(p):
    """Expand the old 14-joint synthetic fixtures, never used by the camera."""
    if p is None or len(p)==21:
        return p
    raw=np.zeros((21,3))
    raw[list(IDS)]=p[:14]
    for i,j in ((0,2),(6,8),(10,12),(13,16),(17,20)):
        raw[i:j+1]=np.linspace(raw[i],raw[j],j-i+1)
    return raw


@unittest.skipUnless(MODEL.exists(),'train V9 first')
class TestV9(unittest.TestCase):
    def test_arc_bridge_needs_both_ends_and_uses_measured_middle(self):
        from pc.v9_burst import Shot
        for sign,label in ((1,'cw'),(-1,'ccw')):
            rx=self.path_receiver()
            rx.c['bridge_turns']=True
            rx.evidence=Evidence()
            rx.sweep=''
            rx.prefix=()
            rx.lift=None
            rx.origin=open_hand()
            rx.first_labels=()
            for endpoints in [(0,5),(0,),(5,),()]:
                shots=[]
                for j,t in enumerate(np.linspace(0,2*np.pi,6)):
                    p=open_hand()
                    if j in endpoints:
                        p[[11,13]]=p[[10,12]]
                    p[:,:2]+=[sign*np.sin(t)*32/640,-np.cos(t)*32/360]
                    shots.append(Shot(j,j*33,p,Evidence(),()))
                rx.prefix_group=shots[:3]
                rx.review_group=shots[3:]
                rx.action_poses=np.stack([s.pose for s in shots[3:]])
                rx.reviewed_pose='whole'
                rx.arc_reference=''
                decision=rx.review_motion(VERIFY,'',False)
                if len(endpoints)==2:
                    self.assertEqual(decision,label)
                    self.assertEqual(rx.reviewed_pose,'three')
                    self.assertEqual(len(rx.turn_frames),4)
                else:
                    self.assertNotIn(decision,('cw','ccw'))

    def test_position_timer_ignores_posture_jitter_not_travel(self):
        from pc.v9_burst import BurstCamera
        camera=BurstCamera(profile())
        p=open_hand()
        camera.begin(0,p,features(p))
        camera.evidence=Evidence()
        def observe(ms,dx):
            q=p+[dx,0,0]
            return Sample.observe(ms,q,features(q))
        start=observe(0,0)
        self.assertFalse(camera.position_settled(start,33))
        still=observe(510,.004)
        still.f['spread']+=.5
        self.assertGreater(camera.displacement(start,still),.25)
        self.assertTrue(camera.position_settled(still,33))
        camera.recovered=500
        self.assertFalse(camera.position_settled(still,33))
        camera.recovered=None
        for motion in (Evidence(flip_sign=1),Evidence(arc=1,sweep=1)):
            camera.evidence=motion
            self.assertFalse(camera.position_settled(still,33))
        camera.evidence=Evidence()
        camera.begin(600,p,features(p))
        for i in range(20):
            self.assertFalse(camera.position_settled(observe(600+33*i,.004*i),33))

    def path_receiver(self):
        from pc.v9_burst import BurstReceiver
        from pc.v9_compare import lane_profile
        rx=BurstReceiver(lane_profile('assist'),EmptyBank())
        rx.reviewed_pose='three'
        rx.bias=0.
        rx.arc_reference=''
        rx.evidence=Evidence(tip_x=.39)
        rx.review_axis='right'
        rx.review_scores={}
        rx.path_match=dict(accepted=True,label='双指向右')
        return rx

    def test_path_unknown_recovery_only_creates_preview(self):
        from pc.v8_flow import Result
        from pc.v9_input import UplinkPreview
        rx=self.path_receiver()
        result=rx.review_paths(VERIFY,Result('unknown'),200,190)
        self.assertEqual((result.status,result.decision,result.prediction),('preview','right',''))
        guard=UplinkPreview()
        guard.check(1,START,Result('armed'),0,None)
        guard.check(1,FIRST,Result('first'),30,None)
        self.assertEqual(guard.check(1,VERIFY,result,200,250),('unverified',None))

    def test_manual_path_match_needs_separation_and_motion(self):
        from pc.v8_flow import Result
        from pc.v9_reference import pose_trace, reference_match, reference_radii
        rx=self.path_receiver()
        rx.path_match={}
        rx.reviewed_pose='four'
        poses=np.stack([open_hand()+[0,y,0] for y in (0,-.04,-.08)])
        times=[0,50,100]
        ref=dict(pose='whole',label='raised',source='a',id='a',**pose_trace(poses,times))
        other=dict(ref,id='b',source='b',label='left')
        refs=[ref,other]
        def match():
            return reference_match(poses,times,'four',refs,radii=reference_radii(refs))
        self.assertFalse(match()['accepted'])
        other['path']=(np.array(ref['path'])+1).tolist()
        rx.manual_match=match()
        self.assertTrue(rx.manual_match['accepted'])
        rx.review_axis='other'
        rx.nearest='raised'
        self.assertFalse(rx.review_paths(VERIFY,Result('unknown'),200,190).decision)
        rx.evidence=Evidence(dy=-.47)
        self.assertEqual(rx.review_paths(VERIFY,Result('unknown'),200,190).proposal,'raised')
        rx.evidence=Evidence(dy=-.47,arc=.8,sweep=2)
        self.assertFalse(rx.review_paths(VERIFY,Result('unknown'),200,190).decision)

    def test_path_conflict_requests_one_extra_in_original_set(self):
        from pc.v8_flow import Result
        rx=self.path_receiver()
        rx.evidence=Evidence(tip_x=.39,dy=-.4)
        rx.review_axis='raised'
        result=rx.review_paths(VERIFY,Result('unknown'),200,190)
        self.assertEqual(result.status,'fallback')
        self.assertEqual(rx.remaining,('right','raised'))
        self.assertEqual(rx.review_paths(EXTRA,Result('unknown'),250,240).status,'unknown')
        rx.review_axis='left'
        rx.path_match=dict(accepted=True,label='双指向左')
        rx.evidence=Evidence(dx=-.6)
        self.assertFalse(rx.review_paths(EXTRA,Result('unknown'),270,260).decision)

    def test_path_never_overrides_rejection_or_disabled_action(self):
        from pc.v8_flow import Result
        rx=self.path_receiver()
        for state in ('cancel','expired','conflict','fallback','outside'):
            self.assertEqual(rx.review_paths(VERIFY,Result(state),200,190).status,state)
        rx.c['gestures']['right']['enabled']=False
        self.assertFalse(rx.review_paths(VERIFY,Result('unknown'),200,190).decision)

    def burst(self,poses):
        from pc.v9_burst import BurstCamera,BurstReceiver
        c=profile()
        a,b=BurstCamera(c),BurstReceiver(c,EmptyBank())
        rows=[]
        for i,p in enumerate(poses):
            before=a.state
            packet=a.push(i,i*33,1,landmarks(p))
            if packet:
                r=b.push(packet,i*33+12)
                rows.append(event_record(i,i*33,1,a.points,before,a,b,packet,r))
        return rows

    def test_rapid_onset_uses_real_disjoint_triplets(self):
        p=open_hand()
        lift=p+[0,-.11,0]
        events=self.burst([p]*7+[lift]*16)
        first,second=[e for e in events if e['packet'] in ('FIRST','VERIFY')]
        self.assertEqual(first['sample_reason'],'onset')
        self.assertEqual(first['sample_frames'],[5,6,7])
        frames=first['sample_frames']+second['sample_frames']
        self.assertEqual(len(set(frames)),6)
        self.assertEqual(frames,sorted(frames))
        self.assertFalse(first['decision'])
        # Retain the session, but discard the open-palm buffer on a gap.
        events=self.burst([p]*6+[None]+[lift]*16)
        first=next(e for e in events if e['packet']=='FIRST')
        self.assertGreater(min(first['sample_frames']),6)

    def test_sweep_needs_both_fingers_in_two_observations(self):
        from pc.v9_stroke import lateral_stroke,broad_left
        p=open_hand()
        for dx,label in ((.19,'right'),(-.19,'left')):
            q=p.copy()
            q[[6,9],:2]+=[dx,.09]
            self.assertEqual(lateral_stroke(p,q,q),label)
            self.assertFalse(lateral_stroke(p,p,q))
            q[9]=p[9]
            self.assertFalse(lateral_stroke(p,q,q))
        q=p.copy()
        q[[6,9],0]-=.10
        self.assertFalse(broad_left(p,q,q))
        q[:,0]-=.17
        self.assertTrue(broad_left(p,q,q))

    def test_thumb_requires_extension_and_folded_fingers(self):
        from pc.v9_stroke import raised_thumb
        q=turn(closed())
        self.assertFalse(raised_thumb(q))
        q[1:4,:2]=q[4,:2]+[[.02,.08],[.04,-.03],[.06,-.15]]
        self.assertTrue(raised_thumb(q))
        q[9]=turn(open_hand())[9]
        self.assertFalse(raised_thumb(q))

    def test_turn_requires_upright_spread_before_crossing_only(self):
        p=open_hand()
        four=p.copy()
        four[3]=four[4]
        horizontal=p.copy()
        xy=(p[:,:2]-p[14,:2])*[640,360]
        horizontal[:,:2]=p[14,:2]+xy[:,::-1]*[-1,1]/[640,360]
        for start in (four,horizontal):
            events=self.burst([p]*3+[start]*5+[turn(start)]*22)
            self.assertFalse(any(r['flip'] or r['decision']=='palm_to_back' for r in events))
        events=self.burst([p]*3+[turn(four)]*22)
        self.assertEqual([r['decision'] for r in events if r['decision']],['palm_to_back'])

    def test_thumb_next_to_index_and_occluded_endpoint(self):
        p=open_hand()
        q=p.copy()
        q[[11,13]]=q[[10,12]]
        q[3]=q[4]+[.013,-.025,0]
        q[1]=q[3]-[.025,0,0]
        q[2]=(q[3]+q[1])/2
        self.assertLess(features(q)['thumb'],.65)
        for label,(dx,dy) in zip(LABELS,[(1,0),(-1,0),(0,-1),(0,1)]):
            seq=[p]*3+[q+np.array([dx,dy,0])*min(63,i*7)/[640,360,640] for i in range(20)]
            seq[14][3]=seq[14][4]
            row=next(r for r in self.burst(seq) if r['packet']=='VERIFY')
            self.assertEqual(row['frame_pose'],'two')
            self.assertEqual(row['gesture_id'],'three_'+label)

    def test_lift_uses_middle_and_peak_before_return(self):
        p=open_hand()
        seq=[p]*3
        for dy in [10,20,30,42,54,63,60,57,51,45,39,32,28,25,20,15]:
            q=p.copy()
            q[:,:2]=p[14,:2]+(p[:,:2]-p[14,:2])*(1+dy/300)-[0,dy/360]
            seq.append(q)
        row=next(r for r in self.burst(seq) if r['packet']=='VERIFY')
        self.assertEqual(row['decision'],'raised')
        self.assertEqual(row['model_frames'],sorted(set(row['model_frames'])))
        self.assertLess(row['model_frames'][-1],row['frame'])
        self.assertEqual(len(row['sample_areas']),3)

    def test_circles_across_changes_in_palm_normal(self):
        p=open_hand()
        for pose,tips in [('two',[6,9]),('three',[3,6,9])]:
            for sign,label in ((1,'cw'),(-1,'ccw')):
                seq=[p]*3
                for t in np.linspace(0,2*np.pi,37):
                    q=p.copy()
                    q[4,2]=.14*np.sin(t)
                    q[[11,13]]=q[[10,12]]
                    if pose=='two':
                        q[3]=q[4]
                    else:
                        q[3,2]=-.08
                    q[tips,:2]+=[sign*np.sin(t)*22/640,-np.cos(t)*22/360]
                    seq.append(q)
                rows=self.burst(seq)
                self.assertEqual([r['gesture_id'] for r in rows if r['decision']],[pose+'_'+label])

    def test_slow_arc_compares_three_displacements_in_original_budget(self):
        p=open_hand()
        for pose,tips in [('two',[6,9]),('three',[3,6,9])]:
            for sign,label in ((1,'cw'),(-1,'ccw')):
                seq=[p]*3
                for t in np.linspace(0,2*np.pi,57):
                    q=p.copy()
                    q[[11,13]]=q[[10,12]]
                    if pose=='two':
                        q[3]=q[4]
                    else:
                        q[3,2]=-.08
                    q[tips,:2]+=[sign*np.sin(t)*22/640,-np.cos(t)*22/360]
                    seq.append(q)
                rows=self.burst(seq)
                self.assertEqual([r['packet'] for r in rows],['START','FIRST','VERIFY','EXTRA'])
                first,check=rows[1:3]
                self.assertEqual(len(set(check['turn_frames'])),4)
                self.assertEqual(check['gesture_id'],pose+'_'+label)
                self.assertLessEqual(check['ms']-first['sample_ms'][0],510)
                self.assertFalse(rows[3]['reserve_used'])

    def test_projected_turn_requires_all_tips_and_retains_winding(self):
        from pc.v9_trajectory import projected_turn
        for n in (2,3):
            for sign,label in ((1,'cw'),(-1,'ccw')):
                t=np.linspace(0,1.6*np.pi,12)
                track=np.stack([90*np.cos(t),sign*55*np.sin(t)],axis=1)
                tips=np.repeat(track[:,None],n,axis=1)
                turn,indices=projected_turn(tips,70)
                self.assertEqual(turn,label)
                self.assertEqual(len(set(indices)),4)
                tips[:,0]=tips[0,0]
                self.assertEqual(projected_turn(tips,70)[0],'')

    def test_position_review_rejects_pause_straight_line_and_reversal(self):
        from pc.v9_trajectory import position_turn
        e=Evidence(arc=.7,sweep=1.4,radius=.5)
        for track in ([[0,0],[1,0],[1,0],[1,1]],
                      [[0,0],[1,0],[2,0],[3,0]],
                      [[0,0],[1,0],[1,1],[2,1]]):
            tips=np.repeat(np.array(track)[:,None,:],2,axis=1)
            self.assertEqual(position_turn(tips,e),'')

    def test_reflection_and_zoom(self):
        rng=np.random.default_rng(7)
        p=rng.normal(size=(10,3,9,2))
        x=describe(p)
        np.testing.assert_allclose(x,describe(p*1.6+[50,55]),atol=1e-5)
        for axis,perm in [(0,[1,0,2,3,4]),(1,[0,1,3,2,4])]:
            y=p.copy()
            y[...,axis]*=-1
            np.testing.assert_allclose(flip_features(x,axis),describe(y),atol=1e-5)
            for path in [MODEL,MODEL.with_name('axis.npz')]:
                model=Model(path)
                np.testing.assert_allclose(model.scores(x)[:,perm],model.scores(describe(y)),atol=1e-5)

    def stream(self,poses,c=None,side=1):
        c=c or profile()
        a,b=MotionCamera(c),MotionReceiver(c,EmptyBank())
        events=[]
        for i,p in enumerate(poses):
            before=a.state
            data=a.push(i,i*33,side,landmarks(p))
            if not data:continue
            r=b.push(data,i*33+15)
            if data[1]==VERIFY:a.request(r.status=='fallback')
            events.append((data,event_record(i,i*33,side,a.points,before,a,b,data,r)))
        return events

    def simulate(self,step,mode,activate=True,cancel=False,disable=None,back=False):
        c=profile()
        if disable:c['gestures'][disable]['enabled']=False
        p=open_hand()
        poses=[]
        for i in range(29):
            q=turn(p) if back and i>=3 else p.copy()
            if mode!='whole' and i>=3:
                for base in ([7,10,12] if mode=='one' else [10,12]):
                    q[{7:9,10:11,12:13}[base],:2]=q[base,:2]+[0,.04]
            q[:,:2]+=np.array(step)*min(75,max(0,i-12)*7)/[640,360]
            poses.append(closed() if cancel and i>=15 else q)
        return [r['decision'] for _,r in self.stream(poses,c,1 if activate else -1) if r['decision']]

    def test_centered_translation(self):
        for name,step in zip(LABELS,[[1,0],[-1,0],[0,-1],[0,1]]):
            for mode in ['one','two','whole']:
                for back in [False,True]:
                    with self.subTest(name=name,mode=mode,back=back):
                        self.assertEqual(self.simulate(step,mode,back=back),[name])

    def test_left_diagonal_has_more_room_than_right(self):
        p=open_hand()
        self.assertGreater(starting_bias(p),0)
        for tilt in (-.8,.8):
            for sign,expected in [(-1,['left']),(1,[])]:
                poses=[p]*3+[p+[sign*k/640,tilt*k/360,0] for k in range(5,61,5)]
                rows=self.stream(poses)
                self.assertEqual([r['decision'] for _,r in rows if r['decision']],expected)

    def test_short_diagonal_candidates_travel_in_first_packet(self):
        p=open_hand()
        for y,label in [(27,'lowered'),(-27,'raised'),(0,'')]:
            with self.subTest(y=y):
                q=p+[-22/640,y/360,0]
                events=self.stream([p]*3+[q]*12)
                self.assertEqual([d[1] for d,_ in events],[START,FIRST,VERIFY])
                first=events[1]
                offered=hints(first[0],profile())
                self.assertIn('left',offered)
                if label:
                    self.assertIn(label,offered)
                self.assertFalse(first[1]['decision'])
                self.assertGreater(events[-1][1]['frame']-first[1]['frame'],1)
                self.assertEqual(events[-1][1]['decision'],'left')
                self.assertEqual(events[-1][1]['receiver'],'preview')

    def test_opposite_horizontal_tips_do_not_make_a_downward_bend(self):
        p=open_hand()
        q=p.copy()
        for base,tip,sign in [(4,6,1),(7,9,1),(10,11,-1),(12,13,-1)]:
            q[tip]=q[base]+[sign*34/640,14/360,0]
        self.assertFalse(four_fingers_down(p,q))

    def test_four_finger_review_requires_model_and_template(self):
        class Templates(EmptyBank):
            def distances(self,f):
                return scores
        p=open_hand()
        q=p.copy()
        for base,tip in ((4,6),(7,9),(10,11),(12,13)):
            q[tip,1]=2*q[base,1]-q[tip,1]
        for axis,scores,want in [('lowered',{'lowered':.3},'candidate'),
                                 ('left',{'lowered':.3},'preview'),
                                 ('lowered',{},'preview'),
                                 ('lowered',{'lowered':.3,'left':.1},'preview')]:
            c=profile()
            a,b=MotionCamera(c),MotionReceiver(c,Templates())
            b.axis.decide=lambda x:(axis,.9)
            for i,u in enumerate([p]*3+[q]*8):
                data=a.push(i,33*i,1,landmarks(u))
                if data:
                    result=b.push(data,33*i+15)
            self.assertEqual(result.status,want)
            self.assertEqual(result.decision,'lowered')
            self.assertEqual(bool(result.prediction),want=='candidate')

    def test_conflict_reuses_deadline_and_only_one_extra(self):
        class Templates(EmptyBank):
            def distances(self,f):
                return {'left':.1,'lowered':.4}
        p=open_hand()
        q=p+[-21/640,42/360,0]
        for delay,want in [(15,'conflict'),(30,'expired')]:
            c=profile()
            a,b=MotionCamera(c),MotionReceiver(c,Templates())
            b.axis.decide=lambda x:('lowered',.95)
            packets=[]
            for i,u in enumerate([p]*3+[q]*12):
                data=a.push(i,33*i,1,landmarks(u))
                if not data:continue
                r=b.push(data,33*i+(delay if data[1]==EXTRA else 15))
                packets.append(data[1])
                self.assertFalse(r.decision)
                if data[1]==VERIFY:
                    self.assertEqual(r.status,'fallback')
                    self.assertEqual(set(r.labels),{'left','lowered'})
                    deadline=b.deadline
                    a.request(True)
            self.assertEqual(packets,[START,FIRST,VERIFY,EXTRA])
            self.assertEqual(b.deadline,deadline)
            self.assertEqual(r.status,want)

    def test_right_pose_cannot_erase_left_prefix(self):
        b=MotionReceiver(profile(),EmptyBank())
        b.deadline=260
        b.prefix=b.first_labels=('left',)
        b.nearest='right'
        b.candidates=['right']
        # The recorded #22 summary had returned almost to its starting x.
        b.evidence=Evidence(dx=.04,dy=-.06,path=1.49,post_x=.35,flip_sign=-1)
        result=b.resolve_directions(VERIFY,'right',{'right':.1},'',(),False,215,200)
        self.assertEqual(result.status,'fallback')
        self.assertFalse(result.decision)
        b.candidates=['right']
        result=b.resolve_directions(EXTRA,'right',{'right':.1},'',(),False,248,233)
        self.assertEqual(result.status,'conflict')
        self.assertFalse(result.decision)

    def test_left_down_review_can_choose_either_direction(self):
        for winner in ('left','lowered'):
            b=MotionReceiver(profile(),EmptyBank())
            b.evidence=Evidence(dx=-.35,dy=.6,path=.7)
            b.prefix=b.first_labels=('left','lowered')
            b.nearest=winner
            b.candidates=[winner]
            r=b.resolve_directions(VERIFY,winner,{winner:.2},'lowered',b.evidence.components(),False,115,100)
            self.assertEqual(b.reviewed,('left','lowered'))
            self.assertEqual(r.prediction,winner)

    def test_start_reference_is_local_and_not_a_command(self):
        p=open_hand()
        bias=starting_bias(p)
        self.assertAlmostEqual(bias,starting_bias(p*1.2+[.15,-.2,0]))
        self.assertAlmostEqual(-bias,starting_bias(turn(p)))
        self.assertFalse(Evidence().motion(bias))
        self.assertEqual(Evidence(dx=-.51,dy=.32,path=.61).motion(bias),'left')
        self.assertEqual(Evidence(dx=.61,dy=.01,path=.62).motion(-bias),'right')
        self.assertFalse(Evidence(dx=.61,dy=.01,path=.62).motion(bias))

    def test_left_follow_through_beats_flip(self):
        e=Evidence(dx=-.78,dy=-.018,path=1.83,post_x=-.48,post_y=.005,
                   wrist=-.88,flip_sign=1)
        self.assertEqual(e.motion(starting_bias(open_hand())),'left')
        self.assertFalse(Evidence(flip_sign=1).motion(starting_bias(open_hand())))

    def test_diagonal_template_support_is_advisory(self):
        class Nearby(EmptyBank):
            def distances(self,f):
                return {'left':.2,'right':.9}
        p=open_hand()
        c=profile()
        a,b=MotionCamera(c),MotionReceiver(c,Nearby())
        rows=[]
        poses=[p]*3+[p+[-k/640,.8*k/360,0] for k in range(5,61,5)]
        for i,q in enumerate(poses):
            packet=a.push(i,i*33,1,landmarks(q))
            if packet:
                result=b.push(packet,i*33+15)
                if result.decision:
                    rows.append((result.decision,result.reason,result.prediction,result.binding))
        self.assertEqual(rows,[('left','near_template','','')])

    def test_blocked(self):
        self.assertEqual(self.simulate([0,0],'whole'),[])
        self.assertEqual(self.simulate([-1,0],'whole',activate=False),[])
        self.assertEqual(self.simulate([-1,0],'whole',cancel=True),[])
        self.assertEqual(self.simulate([-1,0],'whole',disable='left'),[])

    def test_signed_turns_and_jitter(self):
        p=open_hand()
        back=turn(p)
        self.assertEqual(self.stream([back]*20),[])
        for sequence,want in [
                ([p]*3+[back]*21,'palm_to_back'),
                ([p]*3+[back]*6+[p]*20,'back_to_palm'),
                ([p]*3+[back+np.array([0,.012*np.sin(i),0]) for i in range(24)],'palm_to_back')]:
            output=[r['decision'] for _,r in self.stream(sequence) if r['decision']]
            self.assertEqual(output,[want])

    def test_four_fingers_down_overrides_surface(self):
        p=open_hand()
        for orientation in ('palm','back','pitch'):
            with self.subTest(orientation=orientation):
                q=turn(p) if orientation=='back' else p.copy()
                if orientation=='pitch':
                    q[:,1]=2*p[14,1]-q[:,1]
                else:
                    for base,tip in ((4,6),(7,9),(10,11),(12,13)):
                        q[tip,1]=2*q[base,1]-q[tip,1]
                rows=self.stream([p]*3+[q]*20)
                self.assertEqual([r['decision'] for _,r in rows if r['decision']],['lowered'])
                self.assertEqual(rows[1][1]['local_prediction'],'lowered')
                self.assertTrue(all(not r['flip'] for _,r in rows))
                self.assertEqual(rows[-1][1]['reason'],'four_fingers_down')

    def test_pitch_without_lateral_knuckle_swap_is_not_a_face_turn(self):
        p=open_hand()
        q=p.copy()
        q[:,1]=2*p[14,1]-q[:,1]
        seq=[p]*3+[q]*6+[p]*6
        e=measure([Sample.observe(i*33,r,features(r)) for i,r in enumerate(seq)])
        self.assertFalse(e.flip)

    def test_circle_and_reflections(self):
        p=open_hand()
        for pose,tips in [('two',[6,9]),('three',[3,6,9])]:
            for sx,sy in [(1,1),(-1,1),(1,-1),(-1,-1)]:
                with self.subTest(pose=pose,sx=sx,sy=sy):
                    poses=[p]*3
                    for t in np.linspace(0,2*np.pi,37):
                        q=p.copy()
                        q[[11,13]]=q[[10,12]]
                        if pose=='two':q[3]=q[4]
                        else:q[3,2]=-.08
                        q[tips,:2]+=np.array([sx*np.sin(t),-sy*np.cos(t)])*22/[640,360]
                        poses.append(q)
                    rows=self.stream(poses)
                    self.assertEqual([d[1] for d,_ in rows],[START,FIRST,VERIFY])
                    expected='cw' if sx==sy else 'ccw'
                    self.assertEqual(rows[-1][1]['gesture_id'],pose+'_'+expected)
                    self.assertGreater(abs(rows[-1][1]['sweep']),2)
                    self.assertLess(rows[-1][1]['jitter'],.01)

    def test_no_whole_hand_or_lone_tip_circle(self):
        p=open_hand()
        for variant in ('whole','four','one_moving','thumb_still'):
            poses=[p]*3
            for t in np.linspace(0,2*np.pi,37):
                q=p.copy()
                if variant=='four':q[3]=q[4]
                tips=slice(None)
                if variant in ('one_moving','thumb_still'):
                    q[[11,13]]=q[[10,12]]
                    if variant=='one_moving':q[3]=q[4]
                    tips=[6] if variant=='one_moving' else [6,9]
                q[tips,:2]+=np.array([np.sin(t),-np.cos(t)])*22/[640,360]
                poses.append(q)
            self.assertFalse(any(r['decision'] in ('cw','ccw') for _,r in self.stream(poses)),variant)

    def test_three_and_four_direction_ids(self):
        for pose in ('whole','four','three','two'):
            p=open_hand()
            if pose in ('two','three'):p[[11,13]]=p[[10,12]]
            if pose in ('two','four'):p[3]=p[4]
            self.assertEqual(finger_pose(p,features(p)),pose)
            for label,(dx,dy) in zip(LABELS[:4],[(1,0),(-1,0),(0,-1),(0,1)]):
                expected=('four' if pose=='whole' else pose)+'_'+label
                self.assertEqual(gesture_id(pose,label),expected)
                offsets=[np.array([dx,dy,0])*min(65,i*6)/[640,360,640] for i in range(17)]
                events=self.stream([open_hand()]*3+[p+delta for delta in offsets])
                self.assertEqual([r['gesture_id'] for _,r in events if r['decision']],[expected])

    def test_wrist_rotation_is_not_a_circle(self):
        p=open_hand()
        poses=[]
        for t in np.linspace(0,1.6,16):
            q=p.copy()
            axis=np.array([[np.cos(t),np.sin(t)],[-np.sin(t),np.cos(t)]])
            q[:,:2]=(q[:,:2]-q[14,:2])*[640,360]@axis/[640,360]+q[14,:2]
            poses.append(q)
        e=measure([Sample.observe(i*33,q,features(q)) for i,q in enumerate(poses)])
        self.assertAlmostEqual(e.wrist,1.6)
        self.assertEqual(e.motion(),'')
        self.assertFalse(any(r['decision'] for _,r in self.stream([p]*3+poses)))

    def test_replay_bytes_without_unsent_frames(self):
        p=open_hand()
        events=self.stream([p]*3+[turn(p)]*22)
        self.assertEqual([len(d) for d,_ in events],[114,114+Evidence.wire.size,114+Evidence.wire.size])
        b=MotionReceiver(profile(),EmptyBank())
        for data,row in events:
            self.assertEqual(data[0],9)
            r=b.push(data,row['ms']+15)
            self.assertEqual(r.decision,row['decision'])
            self.assertEqual(r.binding,'')
            self.assertEqual(b.push(data,row['ms']+15).status,'stale')
        self.assertEqual(b.push(data[:-1],1000).status,'invalid')
        self.assertEqual(b.push(data[:114]+Evidence(dx=float('nan')).pack(),1000).status,'invalid')

    def test_clipping_reentry_and_history(self):
        p=open_hand()
        clipped=turn(p)
        clipped[6,0]=-0.1
        events=self.stream([p]*3+[turn(p)]*20+[clipped]+[p]*3+[closed()])
        self.assertEqual([d[1] for d,_ in events],[START,FIRST,VERIFY,CANCEL])
        view=Display()
        for data,row in events:
            view.update(row,len(data))
        self.assertIn('palm_to_back',view.last)
        self.assertIn('#1',view.last)
        self.assertIn('cancel',view.status)
        self.assertIn('#1',view.session)
        # The hand turns over while the tip leaves the image. The turn
        # still supplies a FIRST frame without interrupting the session.
        turning=self.stream([p]*3+[clipped]*8)
        self.assertEqual([d[1] for d,_ in turning],[START,FIRST])
        self.assertEqual(turning[-1][1]['flip'],'palm_to_back')
        self.assertEqual(turning[-1][1]['inside_count'],13)
        self.assertEqual(self.stream([p]*3+[None])[-1][1]['stop_reason'],'missing_landmarks')

    def test_coverage_counts_14_and_resets_start(self):
        p=landmarks(open_hand())
        # The seven hidden points may all leave the box.
        p[[1,7,11,14,15,18,19],0]=.9
        self.assertEqual(self.stream([p]*3)[0][1]['inside_count'],14)
        p[[2,3,6,10],0]=.9
        outside=p.copy()
        outside[4,0]=.9
        self.assertFalse(self.stream([outside]*4))
        events=self.stream([p,p,outside,p,p,p,outside,p,p,p])
        self.assertEqual([(d[1],r['frame'],r['inside_count']) for d,r in events],
                         [(START,5,10),(CANCEL,6,9),(START,9,10)])
        self.assertEqual(events[1][1]['stop_reason'],'coverage_cancel')
        self.assertTrue(all(r['receiver']=='armed' for d,r in events if d[1]==START))

    def test_only_draw_measured_points_and_ignore_hidden_joints(self):
        from unittest.mock import Mock
        from pc.preview_events import draw_v9_points
        p=landmarks(open_hand())
        p[[1,7,11,14,15,18,19]]=np.nan
        p[[2,3,6,10],0]=.9
        cam=MotionCamera(profile())
        for i in range(3):
            data=cam.push(i,33*i,1,p)
        self.assertEqual(data[1],START)
        cv=Mock()
        draw_v9_points(cv,np.zeros((360,640,3),np.uint8),cam)
        self.assertEqual(cv.circle.call_count,14)
        self.assertEqual(sum(call.args[3]==(120,235,110) for call in cv.circle.call_args_list),10)
        np.testing.assert_allclose(cam.points[14],p[[0,5,9,13,17]].mean(0))

    def test_sparse_paths_keep_archive_admission(self):
        from pc.v9_paths import directional_paths
        from pc.whitelist import match_descriptor
        bank=directional_paths('整掌')
        if bank is None:
            self.skipTest('archived motion references unavailable')
        down=next(t for t in bank['templates'] if t['label']=='整掌向下')
        hit=match_descriptor(dict(path=down['paths'][0],role='L',thumb='未定'),bank)
        self.assertEqual(hit['label'],'整掌向下')
        self.assertFalse(hit['accepted'])
        self.assertEqual(hit['reason'],'类别仅观察')
        self.assertTrue(all(t['role']=='L' for t in bank['templates']))

    def test_coverage_does_not_require_center(self):
        p=landmarks(open_hand())
        c=profile()
        # Four bases outside, all other joints inside. Give the synthetic
        # fingers depth so the hand still measures as spread.
        c['zone']=[.05,.15,.51,1.]
        p[[0,5,9,13],0]=.85
        p[8,2]=.4
        p[20,2]=-.6
        events=self.stream([p]*3,c)
        self.assertEqual(len(events),1)
        row=events[0][1]
        self.assertGreater(row['x'],c['zone'][2])
        self.assertEqual((row['inside_count'],row['receiver']),(10,'armed'))

    def test_start_side_and_keep_prediction_on_loss(self):
        p=open_hand()
        # Rotate in depth about the vertical axis, preserving 3D finger spread.
        x=p[:,0]-p[14,0]
        p[:,2]=x*np.sin(1.4)
        p[:,0]=p[14,0]+x*np.cos(1.4)
        self.assertLess(abs(features(p)['face']),.35)
        self.assertFalse(self.stream([p]*2))
        events=self.stream([p]*3+[p+[0,-.09,0],None]+[p]*2)
        self.assertEqual([d[1] for d,_ in events],[START,FIRST,STOP])
        display=Display()
        for packet,row in events:
            display.update(row,len(packet))
        self.assertIn('raised',display.session)
        self.assertIn('unverified',display.session)
        self.assertFalse(events[-1][1]['decision'])

    def test_visible_motion_with_clipped_tips(self):
        p=open_hand()
        poses=[p]*3
        for dy in range(8,81,8):
            q=p-np.array([0,dy/360,0])
            q[9,1]=-.1
            poses.append(q)
        events=self.stream(poses)
        self.assertEqual([d[1] for d,_ in events],[START,FIRST,VERIFY])
        self.assertEqual(events[-1][1]['decision'],'raised')
        self.assertGreaterEqual(events[-1][1]['inside_count'],10)
        self.assertEqual(len(events[-1][0]),114+Evidence.wire.size)

    def test_fifth_point_exiting_cancels_pending_prediction(self):
        p=landmarks(open_hand())
        moved=p+[0,.09,0]
        outside=moved.copy()
        outside[[2,3,4,6,10],1]=1.1
        rows=self.stream([p]*3+[moved,outside]+[p]*2)
        self.assertEqual([d[1] for d,_ in rows],[START,FIRST,CANCEL])
        self.assertEqual(rows[1][1]['motion'],'lowered')
        self.assertEqual(rows[2][1]['stop_reason'],'coverage_cancel')
        self.assertEqual(rows[2][1]['local_prediction'],'')
        self.assertFalse(any(r['decision'] for _,r in rows))

    def test_local_prediction_updates_between_packets(self):
        p=landmarks(open_hand())
        for dy,want in ((-.08,'raised'),(.08,'lowered')):
            with self.subTest(direction=want):
                # The initial change of hand shape emits FIRST before the
                # palm moves. The following two frames have no wire packet.
                q=p.copy()
                q[[16,20]]=q[[13,17]]
                a=MotionCamera(profile())
                b=MotionReceiver(a.c,EmptyBank())
                display=Display()
                packets=[]
                for i,raw in enumerate([p]*3+[q,q,q+[0,dy,0],q+[0,-dy,0],None]):
                    before=a.state
                    data=a.push(i,33*i,1,raw)
                    if data:
                        r=b.push(data,33*i+15)
                        row=event_record(i,33*i,1,a.points,before,a,b,data,r)
                        display.update(row,len(data))
                        packets.append(row)
                    if i==5:
                        self.assertIsNone(data)
                        self.assertEqual(a.preview_direction,want)
                        self.assertIn(want,display.lines('',a.preview_direction)[2])
                        self.assertEqual(b.predicted,'')
                opposite='lowered' if want=='raised' else 'raised'
                self.assertEqual([r['packet'] for r in packets],['START','FIRST','STOP'])
                self.assertEqual(packets[1]['motion'],'')
                self.assertEqual(packets[-1]['local_prediction'],opposite)
                self.assertIn(opposite,display.session)
                self.assertFalse(any(r['decision'] for r in packets))

    def test_four_points_beyond_image_still_start_and_verify(self):
        p=landmarks(open_hand())
        p[[2,3,6,10],0]=-0.1
        rows=self.stream([p]*3+[p+[0,dy/360,0] for dy in range(8,73,8)])
        self.assertEqual([d[1] for d,_ in rows],[START,FIRST,VERIFY])
        self.assertTrue(all(r['inside_count']==10 for _,r in rows))
        self.assertEqual(rows[-1][1]['decision'],'lowered')

    def test_no_points_visible_preserves_prediction_and_requires_three_frames(self):
        p=landmarks(open_hand())
        rows=self.stream([p]*3+[p+[0,-.09,0],p+[0,-2,0]]+[p]*3)
        self.assertEqual([d[1] for d,_ in rows],[START,FIRST,STOP,START])
        self.assertEqual(rows[2][1]['motion'],'raised')
        self.assertFalse(rows[2][1]['decision'])
        self.assertEqual(rows[3][1]['frame'],7)

    def test_expired_and_timeout(self):
        p=open_hand()
        events=self.stream([p]*3+[turn(p)]*20)
        b=MotionReceiver(profile(),EmptyBank())
        for d,row in events:
            r=b.push(d,row['ms']+(61 if d[1]==VERIFY else 15))
        self.assertEqual(r.status,'expired')
        self.assertFalse(r.decision)
        q=p.copy()
        q[:,0]+=.05
        rows=self.stream([p]*3+[q]*23)
        self.assertEqual(rows[-1][1]['stop_reason'],'verify_timeout')

    def test_handoff_probe_when_available(self):
        from pc.v9_handoff_audit import controlled_probe,DEST
        if not (DEST/'D18.npz').exists():
            self.skipTest('D18 local reference unavailable')
        for key,events in controlled_probe(profile()).items():
            if key=='right':
                self.assertEqual(events[-1]['inside_count'],8)
                self.assertEqual(events[-1]['packet'],CANCEL)
                self.assertFalse(any(e['v9'] for e in events))
                continue
            self.assertEqual([e['packet'] for e in events],[START,FIRST,VERIFY])
            self.assertEqual(events[-1]['v9'],'palm_to_back' if key=='still' else key)
        for key,events in controlled_probe(profile(),center_strokes=True).items():
            self.assertTrue(all(e['inside_count']>=10 for e in events))
            self.assertEqual([e['packet'] for e in events],[START,FIRST,VERIFY])
            self.assertEqual(events[-1]['v9'],'palm_to_back' if key=='still' else key)

    def test_relative_fingertips(self):
        # Keep every palm landmark stationary. Include depth during downward
        # flexion so an extended finger remains distinguishable from a fist.
        for label,(dx,dy) in zip(LABELS,[(1,0),(-1,0),(0,-1),(0,1)]):
            for pair in [False,True]:
                for back in [False,True]:
                    with self.subTest(label=label,pair=pair,back=back):
                        p=open_hand()
                        poses=[p]*3
                        for i in range(23):
                            q=turn(p) if back else p.copy()
                            for base,tip in [(7,9),(10,11),(12,13)]:
                                if base==7 and pair:continue
                                q[tip,:2]=q[base,:2]+[0,.04]
                            tips=[6,9] if pair else [6]
                            step=min(54,max(0,i-3)*8)
                            q[tips,:2]+=np.array([dx,dy])*step/[640,360]
                            if dy==1:q[tips,2]=-step/640
                            poses.append(q)
                        decisions=[r['decision'] for d,r in self.stream(poses) if r['decision']]
                        self.assertEqual(decisions,[label])

    def test_stop_codes_and_no_static_back_candidate(self):
        p=open_hand()
        for delay,missing,want in [(33,'base_clipped','base_clipped'),(120,'missing_landmarks','frame_gap')]:
            a=MotionCamera(profile())
            b=MotionReceiver(profile(),EmptyBank())
            for i in range(3):
                data=a.push(i,33*i,1,landmarks(p))
            b.push(data,80)
            stop=a.push(3,66+delay,0,None,missing)
            self.assertEqual(len(stop),24)
            self.assertEqual(b.push(stop,90+delay).status,want)
        for data,row in self.stream([p]*3+[turn(p)]*21):
            self.assertNotIn('back',row['offered'].split('|'))
            self.assertNotEqual(row['decision'],'back')
