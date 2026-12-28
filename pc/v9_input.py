"""V9 input boundary. The only inputs here are camera observations and B results."""
import json
from pathlib import Path

from pc.v8_flow import START, FIRST, VERIFY, EXTRA, STOP, CANCEL

SHORTCUTS = Path(__file__).with_name('v9_shortcuts.json')


def mirrored(hand):
    """Return the operator view without changing the detector's raw observations."""
    points = hand.image.copy()
    points[:,0] = 1-points[:,0]
    return points


class LeftHand:
    """One left-hand input. Archived frames may also contain a mouse hand."""

    def __init__(self, config):
        self.config = config

    def push(self, camera, hands, frame, ms):
        reason = 'left_unconfirmed' if hands else 'missing_landmarks'
        points,side=None,0.
        for hand in hands:
            if hand.side_hint!='Left' or hand.side_score<.75:
                continue
            points,side,reason=mirrored(hand),hand.side_score,''
            break
        packet=camera.push(frame,ms,side,points,reason)
        return camera.points,side,camera.visibility_reason,packet


class UplinkPreview:
    """Final interlock on the PC. Return a local payload, never inject input."""

    def __init__(self):
        self.session=-1
        self.expected=None
        self.sent=-1

    def check(self,session,kind,result,now,deadline):
        if kind==EXTRA and result.status=='unused':
            return 'unused',None
        if session<=self.sent:
            return 'duplicate',None
        if kind==START and result.status=='armed' and session>self.session:
            self.session=session
            self.expected=FIRST
            return 'pending',None
        if session!=self.session:
            return 'orphan',None
        if kind in (STOP,CANCEL):
            self.expected=None
            return result.status,None
        if kind!=self.expected:
            self.expected=None
            return 'order',None
        self.expected=None
        if kind==FIRST and result.status=='first':
            self.expected=VERIFY
            return 'pending',None
        if kind not in (VERIFY,EXTRA) or deadline is None:
            return result.status,None
        if now>deadline:
            return 'expired',None
        if kind==VERIFY and result.status=='fallback':
            self.expected=EXTRA
            return 'fallback',None
        if result.status!='candidate':
            return ('unverified' if result.decision else result.status),None
        if not result.prediction or result.proposal or result.labels!=(result.prediction,):
            return 'conflict',None
        # Only the four direction classes have a matching review network.
        if result.prediction not in ('left','right','raised','lowered'):
            return 'unverified',None
        self.sent=session
        return 'pass',dict(session=session,gesture=result.prediction)


# Deliberately limited to keyboard chords. There is no pointer, mouse button,
# wheel, focus change or input hook in this interface.
MODIFIERS = {'Ctrl','Alt','Shift'}
KEYS = {'Left','Right','Up','Down','PageUp','PageDown','Home','End','Tab','Space',
        *'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789',*(f'F{i}' for i in range(1,13))}


class ShortcutPreview:
    """Translate a verified decision once. No OS events, timers or held modifiers."""

    def __init__(self, bindings):
        self.bindings = {}
        self.last_session = -1
        for label, chord in bindings.items():
            if label not in ('left','right','raised','lowered'):
                raise ValueError(f'Unsupported gesture: {label}')
            if chord is None:
                continue
            parts = chord.split('+') if isinstance(chord,str) else []
            if (not parts or parts[-1] not in KEYS or not set(parts[:-1]) <= MODIFIERS
                    or len(set(parts))!=len(parts)):
                raise ValueError(f'Invalid keyboard shortcut for {label}')
            self.bindings[label] = chord

    @classmethod
    def load(cls, path=SHORTCUTS):
        return cls(json.loads(Path(path).read_text(encoding='utf-8-sig')))

    def review(self, session, kind, result):
        if kind not in (VERIFY,EXTRA) or result.status=='fallback':
            return '',''
        if session <= self.last_session:
            return 'duplicate',''
        self.last_session = session
        if result.status != 'candidate' or not result.prediction or result.proposal:
            return 'unverified',''
        chord = self.bindings.get(result.prediction,'')
        return ('preview',chord) if chord else ('unassigned','')
