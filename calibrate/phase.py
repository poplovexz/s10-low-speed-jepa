"""Bounded phase lag correction for the positive yaw branch, using joint observations only."""
import json
from pathlib import Path
import numpy as np
from gait import read


def lag(g,obs,cfg,plan,clip,ramp):
    r=cfg['runner']
    opts=plan['phase']
    p=cfg['protocol']
    base=read(Path(plan['gait']))
    settings=json.loads(Path(opts['parameters']).read_text())
    n,d,m=len(r['legs']),len(p['axes']),len(r['limb'])
    width=n*(m+1)
    side=np.array(base['design']['side'])
    diag=side*np.array(base['design']['front'])
    first=g.g.input[0].type.tensor_type.shape.dim[1].dim_value-width
    def at(key):
        return np.arange(n)*m+r['limb'].index(key)
    def previous(key):
        j=r['limb'].index(key)
        return g.add(g.mul(g.channel(obs,first+at(key)),r['action_scale'][j]),np.array(r['nominal'])[:,j])
    def project(v,coeff):
        return g.op('MatMul',v,(coeff/n)[:,None])
    knee=previous('knee')
    foot=g.add(previous('hipy'),g.mul(knee,.5))
    cosine=project(knee,-side/settings['lift'])
    sine=project(foot,diag/base['gait']['arc'])
    joint=at('knee')
    bend=project(g.channel(obs,3*d+joint),-side)
    velo=project(g.channel(obs,3*d+width+joint),-side/r['speed_scale'])
    frequency=2*np.pi*settings['rate']
    # In quadrature the two products cancel the dominant twice-per-step term.
    phase=g.mul(.5,g.add(g.mul(bend,sine),g.mul(velo,cosine,1./frequency)))
    corr=clip(g.mul(g.add(phase,-opts['reference']),opts['gain']),opts['bound'])
    amplitude=g.add(g.mul(sine,sine),g.mul(cosine,cosine))
    low,high=opts['amplitude']
    ok=ramp(amplitude,[low*low,high*high])
    j=p['axes'].index(plan['calibration']['axis'])
    positive=g.op('Greater',g.channel(obs,2*d+j),0.)
    return g.op('Where',positive,g.mul(ok,corr),0.)
