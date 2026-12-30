"""Supplement the V9 pose bank with the archived S01–03 trajectory references."""
from functools import lru_cache
import numpy as np

from pc.whitelist import OUT, describe, load_model, match_descriptor
from pc.v9_whitelist import INDEX, FAMILIES


@lru_cache(None)
def directional_paths(family):
    path=INDEX if INDEX.is_file() else OUT/'allowlist.json'
    if not path.is_file():
        return None
    source=load_model(path)
    # Preserve the archive's admission decisions, radii and representative
    # per recording. The two-finger family tracks index + middle displacement.
    return dict(templates=[t for t in source['templates']
                           if t['role']=='L' and t['label'].startswith(family+'向')],
                enabled=source['enabled'])


def match_path(poses,times,pose):
    family=FAMILIES.get(pose)
    if not family:
        return {}
    model=directional_paths(family)
    if not model:
        return {}
    # Use the timestamped wire observations, including EXTRA only on conflict.
    xy=np.full((len(times),2,15,2),np.nan)
    xy[:,0]=poses[:,:,:2]
    descriptor,_=describe(xy,times,size=(640,360),long=True)
    if descriptor is None:
        return {}
    return match_descriptor(descriptor,model)
