"""Shared event records for live previews and cached replay. Never persist camera images."""
from pc.v8_flow import features, hints, candidates, STOP, CANCEL, START, FIRST, VERIFY, EXTRA
from pc.v9_trajectory import Evidence, surface, shape, finger_pose, gesture_id, palm_area

PACKETS = ('none','START','FIRST','VERIFY','EXTRA','STOP','CANCEL')


def draw_v9_points(cv,image,camera):
    """Show exactly the fourteen measured points used for the coverage count."""
    height,width=image.shape[:2]
    for (x,y,_),inside in zip(camera.landmarks,camera.in_box):
        if 0<=x<=1 and 0<=y<=1:
            color=(120,235,110) if inside else (65,120,255)
            cv.circle(image,(round(x*(width-1)),round(y*(height-1))),3,color,-1,cv.LINE_AA)


def activation(camera, p, side, missing):
    if camera.state!='idle':
        return ''
    if p is None:
        return missing
    if camera.protocol==9 and camera.visibility_reason:
        return camera.visibility_reason
    f=features(p)
    if not camera.in_range(f,camera.c):
        return 'scale_small' if camera.protocol==8 and f['scale']<16 else 'zone_exit'
    if camera.partial is not None:
        return 'clipped'
    if side<.75:
        return 'left_unconfirmed'
    if camera.protocol==9 and surface(f)=='back':
        return 'back_cannot_start'
    if camera.protocol==8 and f['face']<=.4:
        return 'face_palm_to_start'
    return 'confirming' if camera.is_open(f) else 'open_palm_to_start'


def event_record(frame, ms, side, p, before, camera, receiver, data, result):
    kind = data[1]
    shots=getattr(receiver,'shots',())
    unused=kind==EXTRA and hasattr(receiver,'shots') and not shots
    f = features(p) if p is not None and not unused else None
    measured=finger_pose(p,f) if camera.protocol==9 and not unused else ''
    fingers=(getattr(receiver,'reviewed_pose','') if kind in (VERIFY,EXTRA) and not unused else '') or measured
    reference=getattr(receiver,'path_match',{}) if kind in (VERIFY,EXTRA) and not unused else {}
    human=getattr(receiver,'manual_match',{})
    evidence = None if unused else getattr(receiver,'evidence',None)
    sampler=getattr(camera,'sampler',None)
    coverage_cancel=kind==CANCEL and getattr(camera,'visibility_reason','')=='coverage_cancel'
    reason='coverage_cancel' if coverage_cancel else result.reason or result.status
    return dict(frame=frame, ms=round(float(ms),2), session=camera.session,
                before=before, phase=camera.state, packet=PACKETS[kind],
                receiver=result.status, stop_reason=reason if kind in (STOP,CANCEL) else '',
                inside_count=getattr(camera,'inside_count',''),
                inside_total=len(camera.landmarks) if getattr(camera,'landmarks',None) is not None else '',
                finger_pose=fingers,frame_pose=measured,gesture_id=gesture_id(fingers,result.decision) if fingers else '',
                path_label=reference.get('label',''),path_ref=reference.get('reference',''),
                path_distance=reference.get('distance',''),path_support=reference.get('accepted',False),
                path_reason=reference.get('reason',''),
                manual_ref=human.get('reference',''),manual_label=human.get('label',''),
                manual_distance=human.get('distance',''),manual_method=human.get('method',''),
                manual_margin=human.get('margin',''),manual_radius=human.get('radius',''),
                manual_support=human.get('accepted',False),
                path_votes='|'.join(getattr(receiver,'path_votes',())),
                path_review=getattr(receiver,'path_review',''),
                arc_reference=getattr(receiver,'arc_reference',''),
                stage={FIRST:1,VERIFY:2,EXTRA:3}.get(kind,0) if not unused else 0,
                local_prediction=getattr(camera,'preview_direction',''),
                side=round(float(side),3), surface=surface(f), shape=shape(f),
                face=round(float(f['face']),3) if f else '',
                x=round(float(f['cx']),3) if f else '', y=round(float(f['cy']),3) if f else '',
                bounds='|'.join(candidates(f,camera.c)) if f else '',
                offered='|'.join(hints(data,camera.c)), labels='|'.join(result.labels),
                first_labels='|'.join(getattr(receiver,'first_labels',())),
                reviewed='' if unused else '|'.join(getattr(receiver,'reviewed',())),
                nearest='' if unused else getattr(receiver,'nearest',''),
                template_distance=None if unused else getattr(receiver,'template_distance',None),
                sample_frames=[s.frame for s in shots] or [frame],
                sample_reason=getattr(camera,'sample_reason','') if kind in (FIRST,VERIFY) else '',
                sampling_seed=camera.c.get('sampling_seed'),
                timing_family=sampler.family if sampler else '',
                timing_phases=sampler.plan.tolist() if sampler and sampler.plan is not None else [],
                bridged_turn=getattr(receiver,'bridged_turn',False),
                model_frames=getattr(receiver,'model_frames',[]),
                turn_frames=getattr(receiver,'turn_frames',[]),
                sample_areas=[round(float(palm_area(s.pose)),1) for s in shots],
                sample_poses=[finger_pose(s.pose,features(s.pose)) for s in shots],
                sample_ms=[s.ms for s in shots] or [round(float(ms),2)],
                reserve_used=kind==EXTRA and bool(shots),
                packet_bytes=len(data),
                motion=result.motion, flip=result.flip, decision=result.decision,
                reason=reason, axis=result.axis,
                axis_score=round(result.confidence,4) if result.axis else '',
                **({k:round(float(v),4) for k,v in vars(evidence).items()} if evidence
                   else {k:'' for k in Evidence.__annotations__}))


class Display:
    def __init__(self):
        self.pending = False
        self.predicted = ''
        self.tx = 'TX   waiting for left palm'
        self.status = 'B    idle'
        self.session = 'Session   --'
        self.last = 'Last   --'
        self.detail = 'Preview only   No commands sent'
        self.review_session=None

    def update(self, row, size):
        # A late release of the same hand must not hide the review on screen.
        if row['packet'] in ('STOP','CANCEL') and self.review_session==row['session']:
            return
        tag = f"#{row['session']}  {row['ms']/1000:.2f}s"
        self.tx = f"TX   {tag}  {row['packet']}  {size} B  {row['offered']}"
        self.status = f"B    {row['receiver']}   {row['labels']}   {row['reason'] if row['reason']!=row['receiver'] else ''}"
        if row['packet']==PACKETS[START]:
            self.pending = row['receiver']=='armed'
            self.predicted = ''
            self.session = 'Session   '+tag+'   '+row['receiver']
            self.detail = 'Preview only   No commands sent'
        if row['packet']=='FIRST' and row['motion']:
            self.predicted = row['motion']
            self.session = f"Session   {tag}   predicted {row['motion']}   waiting for verification"
        if row['decision']:
            self.pending = False
            label=row.get('gesture_id') or row['decision']
            self.session = f"Session   {tag}   {label}   {row['flip']}"
            self.last = f"Last   {tag}   {label}   {row['receiver']}"
            if row.get('shortcut_state'):
                self.last += "   Key preview  "+(row['shortcut'] or row['shortcut_state'])
        elif row['packet'] in ('VERIFY','EXTRA','STOP','CANCEL') and self.pending:
            self.pending = row['receiver']=='fallback'
            self.session = f"Session   {tag}   {row['reason']}"
            if row['packet']=='CANCEL':
                self.predicted=''
            elif row['packet']=='STOP' and row.get('local_prediction'):
                self.predicted=row['local_prediction']
            elif row['motion']:
                self.predicted=row['motion']
            if not self.pending and self.predicted:
                self.session = f"Session   {tag}   {self.predicted} (unverified)   {row['reason']}"
        if row['axis']:
            self.detail = f"Motion   {row['motion'] or '--'}    axis {row['axis']}"
        if row.get('guard'):
            if row['packet'] in ('VERIFY','EXTRA') and row['receiver']!='fallback':
                self.review_session=row['session']
            self.status=f"B   {row['receiver']}   {row['reviewed'] or row['first_labels']}   bank {row['nearest'] or '--'}"
            if row['packet'] in ('VERIFY','EXTRA'):
                model=row['axis'].split()[0] if row['axis'] else '--'
                self.status=(f"B  {row['receiver']}   model {model}   pose {row['nearest'] or '--'}"
                             f"   path {row.get('path_votes') or '--'}")
                if row.get('path_review') and not row['decision']:
                    self.session=f"Session   {tag}   {row['receiver']}   {row['path_review'].replace('_',' ')}"
            payload=row.get('uplink')
            action=f"#{payload['session']} {payload['gesture']}" if payload else '--'
            self.detail=f"Guard {row['guard']}   PC preview {action}   {row['axis']}"

    def lines(self,waiting='',local_prediction=''):
        detail = 'Start   '+waiting if waiting else self.detail
        session = self.session
        if self.pending and local_prediction:
            session = f"A    predicted {local_prediction}   waiting for verification"
        return [self.tx,self.status,session,self.last,detail]
