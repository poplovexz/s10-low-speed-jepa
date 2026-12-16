"""Bound abduction effort in a straight low-speed drive using measured joint position."""
import numpy as np
from onnx import helper
from v7.build import Block


def attach(model,cfg,plan):
    r=cfg['runner']
    p=cfg['protocol']
    obs,dst=r['input'],r['output']
    g=Block(model,'unload_drive_')
    old=g.name()
    model.graph.node[-1].output[0]=old
    n,m,d=len(r['legs']),len(r['limb']),len(p['axes'])
    j=r['limb'].index(plan['joint'])
    hx=np.arange(n)*m+j
    hs=r['action_scale'][j]
    cur=g.channel(obs,3*d+hx)
    target=g.mul(g.channel(old,hx),hs)
    delta=g.op('Sub',cur,target)
    bound=plan['offset']
    if 'center' in plan:
        side=np.asarray(plan['side'])
        desired=-plan['width']*side-plan['center']
        comp=np.clip(desired,-bound,bound)
    else:
        comp=g.op('Clip',g.mul(plan['gain'],delta),-bound,bound)
    def ramp(z,v):
        return g.clip(g.mul(g.add(z,-v[0]),1./(v[1]-v[0])))
    def fade(z,v):
        return g.op('Sub',1.,ramp(z,v))
    a=p['axes'].index(plan['axis'])
    level=g.op('Abs',g.channel(obs,2*d+a))
    cross=g.op('ReduceMax',g.op('Abs',g.channel(obs,2*d+np.delete(np.arange(d),a))),keepdims=1)
    gate=g.mul(ramp(level,plan['inc']),fade(level,plan['dec']),fade(cross,plan['cross']),
               fade(g.channel(obs,2*d-1),-np.cos(np.radians(plan['tilt']))))
    proj=np.zeros((n,n*(m+1)))
    proj[np.arange(n),hx]=1./hs
    act=g.add(old,g.op('MatMul',g.mul(gate,comp),proj))
    model.graph.node.append(helper.make_node('Where',[g.op('Greater',gate,0.),act,old],[dst]))
