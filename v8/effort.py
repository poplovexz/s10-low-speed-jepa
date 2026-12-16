"""Adapt lateral support as the velocity controller requests a longer stride."""
import numpy as np
from onnx import helper as oh
from v7.build import Block


def adjust(net,cfg,design,p,s):
    g=Block(net,'stride_')
    r=cfg['runner']
    n=len(r['legs'])
    k=len(r['limb'])
    a=np.array(design['front'])
    b=np.array(design['side'])
    scale=r['action_scale']
    rest=np.asarray(r['nominal'])
    obs=r['input']
    dim=len(cfg['protocol']['axes'])
    raw=g.name()
    g.g.node[-1].output[0]=raw
    def joint(name):
        j=r['limb'].index(name)
        ids=np.arange(n)*k+j
        return g.add(g.mul(g.channel(raw,ids),scale[j]),rest[:,j])
    hip=joint('hipy')
    knee=joint('knee')
    def project(vector,direction):
        return g.op('MatMul',vector,(direction/n)[:,None])
    arc=g.add(hip,g.mul(knee,.5))
    memory=design['tracking']['memory_scale']
    trim=g.mul(project(arc,a),1./memory)
    lo,hi=s['range']
    if hi<=lo:
        raise ValueError('Empty support range')
    duty=g.clip(g.mul(g.add(trim,-lo),1./(hi-lo)))
    duty=g.mul(duty,duty,g.add(3.,g.mul(-2.,duty)))
    # Decode phase from the existing target, without changing its memory.
    delta=g.op('Relu',g.add(trim,-p['clearance_from']))
    extra=g.op('Min',p['clearance_cap'],g.mul(delta,p['clearance_gain']))
    cs=g.op('Div',project(knee,-b),g.add(extra,p['lift']))
    sn=g.mul(project(arc,a*b),1./p['arc'])
    omega=g.mul(g.channel(obs,dim-1),1./r['omega_scale'])
    shift=g.add(g.mul(a*s['support']+a*b*s['stride'],cs),
                g.mul(a*s['lead']+a*b*s['swing'],sn),
                g.mul(a*s['yaw'],omega),s['width']*b,
                g.mul(2.*s['sin2'],sn,cs))
    vx,vy,w=(g.channel(obs,2*dim+i) for i in range(dim))
    cross=g.add(g.op('Abs',vx),g.mul(design['half_length'],g.op('Abs',w)))
    taper=g.clip(g.add(1.,g.mul(cross,-1./s['cross'])))
    speed=g.clip(g.mul(g.op('Sub',p['travel_end'],vy),1./(p['travel_end']-p['travel_start'])))
    enable=g.op('And',g.op('Greater',vy,design['eps']),
                g.op('Less',project(knee,a),design['tracking']['entry']))
    gain=g.op('Where',enable,g.mul(duty,taper,speed),0.)
    cap=s['cap']
    correction=g.mul(gain,g.op('Clip',shift,-cap,cap))
    ids=np.arange(n)*k+r['limb'].index('hipx')
    weights=np.zeros((n,n*(k+1)))
    weights[np.arange(n),ids]=1./scale[r['limb'].index('hipx')]
    change=g.op('MatMul',correction,weights)
    g.g.node.append(oh.make_node('Add',[raw,change],[r['output']]))
    return net
