"""Left-hand intent preview. This module never emits keystrokes or mouse events."""
from dataclasses import dataclass
from math import isfinite
from statistics import median


@dataclass(frozen=True)
class VerticalOrigin:
    """Fixed start reference. Tip y is the mean of index and middle, in pixels."""
    tip_y: float
    palm: float

    @classmethod
    def measure(cls,samples):
        valid=[(y,s) for y,s in samples if isfinite(y) and isfinite(s) and s>0]
        if len(valid)<2:
            return None
        return cls(median(y for y,_ in valid),median(s for _,s in valid))

    def displacement(self,tip_y):
        return (tip_y-self.tip_y)/self.palm if isfinite(tip_y) else None

@dataclass(frozen=True)
class Observation:
    t: int                         # capture clock, milliseconds
    pose: str                      # pair, triple, fist, open, claw, middle, good, unknown
    direction: str = ''            # displacement, independent of the hand's screen position
    new_stroke: bool = False
    endpoint: bool = False
    stable: bool = False
    valid: bool = True
    single_left: bool = True
    ir_present: bool | None = None
    confirmation_context: bool = False
    centered: bool = False         # returned to the reference band, not another stroke
    phase: str = 'stroke'          # preparation, branch and return never dispatch
    travel: float | None = None    # signed vertical tip displacement in start palm units (+down)

# These names are changeable hints. Actual shortcuts and scroll speed are unassigned.
DEFAULT = {('pair','up'):'scroll_up',('pair','down'):'scroll_down',
           ('pair','left'):'page_left',('pair','right'):'page_right',
           ('triple','left'):'window_left',('triple','right'):'window_right'}

class Session:
    def __init__(self, mapping=None, hold_ms=500, timeout_ms=120, static_ms=300,
                 min_travel=1.0):
        self.mapping=dict(DEFAULT if mapping is None else mapping)
        self.hold_ms=hold_ms
        self.timeout_ms=timeout_ms
        self.static_ms=static_ms
        self.min_travel=min_travel
        self.last=None
        self.clear()

    def clear(self):
        self.state='idle'
        self.action=''
        self.pose=''
        self.direction=''
        self.start=None
        self.end=None

    def stop(self, reason='idle'):
        # Release is prospective only. A committed scroll is never undone.
        active=self.state in ('committed','tail','held')
        self.clear()
        return 'stop' if active else reason

    def sustained(self,t):
        """Read at the consumer's own repeat cadence. Never replay past ticks.

        scroll_* from push is one pulse. hold_* is a mode change, not a pulse.
        A stale observation cannot extend the output even if tick was delayed.
        """
        if (self.state=='held' and self.last is not None
                and 0<=t-self.last<self.timeout_ms):
            return self.action
        return None

    def tick(self,t):
        """Call independently of frame arrival to prevent a stuck scroll."""
        if self.last is not None and t-self.last>=self.timeout_ms:
            self.last=t
            return self.stop('lost')
        return 'wait'

    def push(self,a):
        if self.last is not None and a.t<=self.last:return 'stale'
        gap=self.last is not None and a.t-self.last>=self.timeout_ms
        self.last=a.t
        if not a.valid or not a.single_left or a.ir_present is False or gap:
            return self.stop('lost')
        if a.pose in ('fist','open','claw','unknown','absent'):
            return self.stop('locate' if a.pose=='open' else 'idle')
        if a.phase!='stroke':
            return self.stop('observe')
        if a.centered and self.state!='locked':
            return self.stop('ready')
        if self.state=='locked':
            return 'wait'
        if self.state=='committed':
            if a.pose!=self.pose or a.new_stroke or a.t-self.start>850:
                return self.stop()
            if a.endpoint and a.stable:
                self.state='tail'
                self.end=a.t
            return 'wait'
        if self.state in ('tail','held'):
            if a.pose!=self.pose:
                return self.stop()
            # Inside a certified end zone, small velocity reversals do not
            # constitute a return. A real departure requires a new excursion.
            if not a.endpoint:
                event=self.stop()
                self.state='returning'
                return event
            if self.state=='tail' and a.t-self.end>=self.hold_ms:
                self.state='held'
                return 'hold_'+self.direction
            return 'wait'
        if self.state=='returning':
            return 'wait'
        if self.state=='pending':
            if a.pose!=self.pose or (a.direction and a.direction!=self.direction) or a.new_stroke:
                event=self.stop('discard')
                self.state='locked'
                return event
            if a.t-self.start>850:return self.stop('expired')
            if a.t-self.start<60:return 'wait'
            if self.action in ('scroll_up','scroll_down'):
                # A pose or a long dwell alone cannot prove a completed stroke.
                # Use net progress from a fixed origin, never accumulated jitter.
                sign=1 if self.direction=='down' else -1
                if a.travel is None or not isfinite(a.travel) or sign*a.travel<self.min_travel:
                    return 'wait'
                self.state='committed'
                if a.endpoint and a.stable:
                    self.end=a.t
                    self.state='tail'
            else:
                if not a.endpoint or not a.stable:return 'wait'
                self.state='locked'
            return self.action
        if a.pose in ('good','middle'):
            if not a.confirmation_context or not a.stable:return self.stop()
            if self.state!='static' or self.pose!=a.pose:
                self.pose=a.pose;self.start=a.t;self.state='static'
            if a.t-self.start>=self.static_ms:
                self.state='locked'
                return 'confirm' if a.pose=='good' else 'reject'
            return 'wait'
        if self.state=='static':self.clear()
        if a.new_stroke and (a.pose,a.direction) in self.mapping:
            self.pose=a.pose;self.direction=a.direction;self.start=a.t
            self.action=self.mapping[(a.pose,a.direction)]
            self.state='pending'
            return 'preview'
        return 'wait'


class Sampler:
    """At each IR tick decide whether to ask for fresh landmarks. No fabricated IR."""
    def __init__(self):
        self.last=None;self.start=None;self.seen=False;self.verified=False;self.initial=False
    def ask(self,t,present=None,turn=False,ambiguous=False,early=False,tail=False):
        if self.last is not None and t<=self.last:return False
        if present is False:
            self.start=None;self.seen=False;self.last=t;return False
        if not self.seen or turn:
            self.start=t;self.last=t;self.seen=True;self.initial=self.verified=False;return True
        elapsed=t-self.start
        if tail or (elapsed>=200 and not self.verified):
            self.last=t;self.verified=True;return True
        if elapsed>=65 and not self.initial:
            self.last=t;self.initial=True;return True
        # No IR stream or uncertain evidence means full camera cadence.
        stride=33 if present is None or ambiguous or not early else 100
        if t-self.last>=stride:self.last=t;return True
        return False
