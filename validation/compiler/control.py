"""Bounded velocity feedback during the established slow part of a speed reduction."""
import json
from pathlib import Path
import numpy as np
from sim import digest

def correct(g,obs,y,demand,arc,front,progress,options):
    cfg=options['feedback']
    path=Path(cfg['file'])
    if digest(path)!=cfg['sha']:raise ValueError('Observer digest mismatch')
    net=json.loads(path.read_text())
    x=g.channel(obs,net['channels'])
    if net['features']:
        x=g.op('Concat',x,g.mul(x,x),g.op('Abs',x),
               *[g.mul(x,g.channel(x,j))for j in net['features']],axis=1)
    guess=g.add(g.op('MatMul',x,np.asarray(net['weights'])[:,None]),net['offset'])
    if 'readout_offset' in cfg:guess=g.add(guess,cfg['readout_offset'])
    integral=g.op('MatMul',arc,(front/(len(front)*cfg['memory']))[:,None])
    e=cfg['error']
    error=g.op('Clip',g.op('Sub',y,guess),-e,e)
    next_value=g.add(g.mul(integral,cfg['decay']),g.mul(error,cfg['gain']))
    bound=g.op('Min',cfg['cap'],g.mul(y,cfg['relative']))
    corrected=g.op('Max',g.mul(-1.,bound),g.op('Min',bound,next_value))
    enabled=g.op('Greater',progress,cfg['ready']*options['slide']['offset'])
    trim=g.op('Where',enabled,corrected,0.)
    return g.add(demand,trim),g.mul(trim,cfg['memory'])

def memory(g,value,t,front,r):
    n,m=len(front),len(r['limb'])
    j=r['limb'].index('hipy')
    shape=np.zeros(n*(m+1))
    shape[np.arange(n)*m+j]=front/r['action_scale'][j]
    return g.add(value,g.mul(t,shape))
