"""Bound the steering feedforward applied to the rolling controller during load transfer."""
import numpy as np
from v7.build import Block


def feedforward(net,base,cfg,design,settings):
    lateral=settings.get('lateral',{})
    profile=lateral.get('transfer',{})
    if 'heading' not in profile:
        return
    source=cfg['runner']['input']
    dim=net.graph.input[0].type.tensor_type.shape.dim[1].dim_value
    n=len(cfg['protocol']['axes'])
    previous=list(net.graph.node)
    del net.graph.node[:]
    g=Block(net,'heading_')
    vx,vy,yaw=(g.channel(source,2*n+i) for i in range(n))
    def ramp(bounds):
        lo,hi=bounds
        if hi<=lo:
            raise ValueError('Empty transition')
        return g.clip(g.mul(g.add(vy,-lo),1./(hi-lo)))
    strength=ramp(profile['range'])
    if 'release' in profile:
        strength=g.mul(strength,g.op('Sub',1.,ramp(profile['release'])))
    strength=g.mul(strength,strength,g.add(3.,g.mul(-2.,strength)))
    cross=g.add(g.op('Abs',vx),g.mul(g.op('Abs',yaw),design['half_length']))
    taper=g.clip(g.add(1.,g.mul(cross,-1./lateral['cross'])))
    delta=np.zeros(dim)
    delta[3*n-1]=profile['heading']
    corrected=g.add(source,g.mul(delta,strength,taper))
    for index,node in enumerate(previous):
        if index<len(base.graph.node):
            for i,name in enumerate(node.input):
                if name==source:
                    node.input[i]=corrected
        g.g.node.append(node)
