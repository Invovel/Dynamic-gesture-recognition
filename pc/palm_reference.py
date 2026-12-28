"""PC diagnostic reference independent of V7's grayscale regressor."""
from pathlib import Path
import sys
import numpy as np
from pc.teacher import IDS
from pc.model_paths import model_path


def orientation(xyz,side):
    # Coordinates in the mirrored preview, with z in the same units as x.
    a,b = xyz[5]-xyz[0],xyz[17]-xyz[0]
    normal = np.cross(a,b)
    length = np.linalg.norm(normal)
    if length<1e-6 or side not in ('Left','Right'):
        return 'unknown'
    facing = normal[2]/length * (-1 if side=='Left' else 1)
    return 'edge' if abs(facing)<.45 else 'palm' if facing>0 else 'back'


class Turn:
    """Only count transitions on the same hand, never classify a static back as a flip."""
    def __init__(self):
        self.clear()

    def clear(self):
        self.side = self.pending = self.anchor = ''
        self.count = 0
        self.last = self.last_face = -1

    def push(self,side,face,ms):
        if not side or self.side!=side or ms-self.last>=150 or ms<=self.last:
            self.clear()
        self.last = ms
        self.side = side
        if face not in ('palm','back'):
            self.pending = ''
            self.count = 0
            return ''
        self.count = self.count+1 if self.pending==face else 1
        self.pending = face
        if self.count<3:
            return ''
        old = self.anchor
        gap = ms-self.last_face
        self.anchor,self.last_face = face,ms
        return old+'-'+face if old and old!=face and gap<=800 else ''


def disagreement(predicted,reference):
    pred = np.array(predicted)*[640,360]
    ref = np.array(reference)*[640,360]
    scale = max(np.linalg.norm(ref[0]-ref[7]),np.linalg.norm(ref[4]-ref[12]),1)
    return np.round(np.linalg.norm((pred-ref)[[3,6,9]],axis=1)/scale,2).tolist()


class Reference:
    def __init__(self):
        # MediaPipe already lives in the project teacher environment.
        path = Path(__file__).resolve().parents[1]/'build/teacher/Lib/site-packages'
        if path.is_dir() and str(path) not in sys.path:
            sys.path.append(str(path))
        import mediapipe as mp
        self.mp = mp
        v = mp.tasks.vision
        options = v.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path('mediapipe'))),
            num_hands=2,running_mode=v.RunningMode.IMAGE,
            min_hand_detection_confidence=.6,min_hand_presence_confidence=.6)
        self.detector = v.HandLandmarker.create_from_options(options)
        self.turn = Turn()

    def close(self):
        self.detector.close()

    def check(self,rgb,ms,predicted=None):
        # Raw camera input, identical convention to the V6 teacher. Mirror coordinates once.
        mp = self.mp
        frame = mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(rgb))
        result = self.detector.detect(frame)
        n = len(result.hand_landmarks)
        if n!=1:
            self.turn.clear()
            return dict(state='multiple' if n else 'missing',n=n)
        h,w = rgb.shape[:2]
        cat = result.handedness[0][0]
        side = cat.category_name if cat.score>=.75 else ''
        pts = np.array([[1-p.x,p.y,p.z] for p in result.hand_landmarks[0]])
        ref = pts[list(IDS),:2]
        clipped = bool(((ref<0)|(ref>1)).any())
        face = 'unknown' if clipped else orientation(pts*[w,h,w],side)
        state = 'partial' if clipped else 'uncertain' if not side else 'hand'
        turn = self.turn.push(side if state=='hand' else '',face,ms)
        data = dict(state=state,n=n,side=side,face=face,turn=turn,
                    points=ref.round(5).tolist(),handScore=round(float(cat.score),2),
                    outside=bool(((ref[:,0]<8/112)|(ref[:,0]>=96/112)).any()))
        if predicted is not None and not clipped:
            data['errors'] = disagreement(predicted,ref)
        return data
