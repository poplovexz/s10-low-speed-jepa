"""Lateral factory command compensation during a moderate side slope."""
import numpy as np


def compensate(g,cfg,design,s):
    key=cfg['runner']['input']
    dim=g.g.input[0].type.tensor_type.shape.dim[1].dim_value
    nodes=list(g.g.node)
    del g.g.node[:]
    n=len(cfg['protocol']['axes'])
    vx,vy,w=(g.channel(key,2*n+i) for i in range(n))
    tilt=g.channel(key,n+1)
    def smooth(t):
        u=g.clip(t)
        return g.mul(u,u,g.add(3.,g.mul(-2.,u)))
    low,mid,high=s['slope']
    engage=smooth(g.mul(g.add(tilt,-low),1/(mid-low)))
    relax=smooth(g.mul(g.op('Sub',high,tilt),1/(high-mid)))
    cross=g.add(g.op('Abs',vx),g.mul(design['half_length'],g.op('Abs',w)))
    axial=smooth(g.op('Sub',1.,g.mul(cross,1/s['cross'])))
    forward=smooth(g.mul(vy,1/s['ramp']))
    reserve=g.op('Relu',g.op('Sub',s['limit'],vy))
    if 'relative_cap' in s:
        reserve=g.op('Min',reserve,g.mul(g.op('Relu',vy),s['relative_cap']))
    boost=g.mul(engage,relax,axial,forward,g.op('Min',reserve,s['boost']))
    cmd=g.add(vy,boost)
    x=g.op('Concat',g.channel(key,np.arange(2*n)),vx,cmd,w,g.channel(key,np.arange(3*n,dim)),axis=1)
    active=True
    for node in nodes:
        if active:
            for j,name in enumerate(node.input):
                if name==key:
                    node.input[j]=x
        if 'factory' in node.output:
            active=False
        g.g.node.append(node)
    if active:
        raise ValueError('Factory controller is missing')
