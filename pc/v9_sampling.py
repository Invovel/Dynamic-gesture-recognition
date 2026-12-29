"""Random sampling within timing peaks learned from labelled action intervals."""
from random import Random

import numpy as np

from pc.v9_phase import draw_phases
from pc.v9_trajectory import CIRCLE_TIPS


class PhaseSampler:
    def __init__(self,config,session):
        self.rng=Random(f"{config['sampling_seed']}:{session}")
        self.profiles=config['timing_profiles']
        self.first_pool=[]
        self.sent_at=None
        self.family=''
        self.plan=None
        self.refined=False

    def prepare(self,direction,pose,curved):
        if self.plan is not None:
            return
        if pose in CIRCLE_TIPS and (curved or direction in ('cw','ccw') or not direction):
            direction='circle'
        if direction in self.profiles:
            pool=[self.profiles[direction]]
            self.family=direction
        else:
            # A weak prefix cannot decide a label. Marginalize timing only.
            pool=list(self.profiles.values())
            self.family='pooled'
        self.plan=draw_phases(np.mean([p['density'] for p in pool],axis=0),self.rng)
        duration=np.median([p['duration'] for p in pool])
        # The motion detector has already consumed the preparatory prefix.
        self.first_span=(self.plan[2]-self.plan[0])*duration
        self.second_span=(self.plan[5]-self.plan[2])*duration

    def refine(self,curved,pose):
        """If an arc emerges late, condition only the unsent half on circle timing."""
        if (self.refined or not curved or pose not in CIRCLE_TIPS or self.family=='circle'
                or 'circle' not in self.profiles):
            return
        self.refined=True
        profile=self.profiles['circle']
        follow=draw_phases(profile['density'],self.rng)[3:]
        if follow[0]>self.plan[2]:
            self.plan[3:]=follow
            self.family='circle'
            self.second_span=(self.plan[5]-self.plan[2])*profile['duration']

    def ready(self,ms,onset,minimum):
        return ms-onset>=minimum and ms-self.sent_at>=self.second_span

    def choose(self,pool,review=False):
        """Project the draw to the closest ordered, real packet timestamps."""
        if len(pool)<3:
            raise ValueError('Need three distinct observations')
        t=np.array([row[0] for row in pool])
        if review:
            start=self.sent_at
            phases=self.plan[3:5]
            lo,hi=self.plan[2],self.plan[5]
        else:
            start=t[0]
            phases=self.plan[:2]
            lo,hi=0.,self.plan[2]
        targets=start+(t[-1]-start)*(phases-lo)/(hi-lo)
        i,j=np.triu_indices(len(pool)-1,1)
        loss=(t[i]-targets[0])**2+(t[j]-targets[1])**2
        k=loss.argmin()
        return [pool[i[k]][1],pool[j[k]][1],pool[-1][1]]
