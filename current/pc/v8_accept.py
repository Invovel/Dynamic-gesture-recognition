"""Evaluate a one-to-one, independently labeled device log with synchronized clocks."""
from math import isfinite
from pc.v8_flow import GOAL,MAX_WAIT


def assess(rows,*,device=False,independent=False,memory_checked=False):
    """One row per intended event, including misses, plus rows for unmatched outputs.
    Required keys: expected, prediction, stage (2 or 3), verify_ms, end_ms, ack_ms.
    Empty expected identifies a spurious output. Never substitute predicted completion.
    """
    total=two=final=extra=late=missing=early=over_goal=0
    for r in rows:
        truth=r['expected']
        pred=r['prediction']
        total+=bool(truth)
        if not pred:continue
        extra+=not truth
        clocks=[r.get(k) for k in ('verify_ms','end_ms','ack_ms')]
        if not all(isinstance(v,(float,int)) and isfinite(v) for v in clocks):
            missing+=1
            continue
        v,e,a=clocks
        if a<max(e,v):
            early+=1
            continue
        elapsed=max(a-v,a-e)
        if elapsed>MAX_WAIT:
            late+=1
            continue
        over_goal+=elapsed>GOAL
        if truth==pred and r['stage'] in (2,3):
            two+=r['stage']==2
            final+=1
    denominator=total+extra
    eligible=bool(device and independent and memory_checked and total and
                  not (missing or late or early) and two>=.90*denominator and final>=.95*denominator)
    return dict(intended=total,extra=extra,first_two=two,final=final,
                missing_clock=missing,early=early,late=late,over_goal=over_goal,
                meets_limit=eligible,meets_ideal=eligible and not over_goal)
