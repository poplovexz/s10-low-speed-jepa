"""Assemble small single-axis controllers to evaluate before integration."""
import json
from pathlib import Path
import numpy as np
import onnx
from onnx import helper
from gait import read
from v6.export import params
from v7.gait import build
from v7.build import Block
from v8.effort import adjust


def roll(net,cfg,design,settings):
    r=cfg['runner']
    g=Block(net,'rolling_')
    old=g.name()
    net.graph.node[-1].output[0]=old
    n,m,d=len(r['legs']),len(r['limb']),len(cfg['protocol']['axes'])
    start=3*d+n*(m+1)
    v=g.channel(r['input'],start+n*m+np.arange(n))
    speed=g.mul(v,1./(r['speed_scale']*r['action_scale'][-1]))
    wheel=g.channel(old,n*m+np.arange(n))
    side=np.asarray(design['side'])
    factor=settings['roll']+settings.get('side_roll',0.)*side
    limit=settings['wheel_limit']
    corrected=g.add(wheel,g.op('Clip',g.mul(g.op('Sub',speed,wheel),factor),-limit,limit))
    net.graph.node.append(helper.make_node('Concat',[g.channel(old,np.arange(n*m)),corrected],
                                            [r['output']],axis=1))
    return net


class Parts:
    def __init__(self,paths):
        self.cfg=read(Path(paths['config']))
        self.base=onnx.load(Path(paths['root'])/self.cfg['source']['policy'])
        self.spec=read(Path(paths['base']))
        self.updates=json.loads(Path(paths['params']).read_text())
        self.effort=json.loads(Path(paths['settings']).read_text())['effort']
        self.effort.update(read(Path(paths['load']))['load']['support'])
        self.effort.update(read(Path(paths['support']))['support'])
        self.turn=read(Path(paths['control']))['rotate']

    def standalone(self,axis,tune):
        if axis=='Y':
            adjust_gait={k:v for k,v in tune.items() if not k.startswith('e_')}
            adjust_load={k[2:]:v for k,v in tune.items() if k.startswith('e_')}
            design,gait=params(self.spec,self.updates|adjust_gait)
            net=build(self.base,self.cfg,design,gait,standalone=True)
            net=adjust(net,self.cfg,design,gait,self.effort|adjust_load)
        elif axis=='Yaw':
            s=self.turn|tune
            design=self.spec['design'].copy()
            design.pop('turn_tracking')
            design.update(turn=s,entry=s,phase_min=s['phase_min'])
            gait=self.spec['gait']
            gait=gait|{k:v for k,v in s.items() if k in gait and k!='retention'}
            net=build(self.base,self.cfg,design,gait,standalone=True)
        else:
            raise KeyError(axis)
        if 'roll' in tune:
            roll(net,self.cfg,design,tune)
        if 'track' in tune:
            adapt(net,self.cfg,design,tune)
        return net


def adapt(net,cfg,design,tune):
    """Compliant hip abduction and bounded feedforward to track leg motion."""
    r=cfg['runner']
    g=Block(net,'unload_')
    old=g.name()
    net.graph.node[-1].output[0]=old
    n,m,d=len(r['legs']),len(r['limb']),len(cfg['protocol']['axes'])
    front,side=(np.array(design[k]) for k in ('front','side'))
    pos=3*d
    size=n*(m+1)
    offset=net.graph.input[0].type.tensor_type.shape.dim[1].dim_value-size
    obs=r['input']
    def index(key):
        return np.arange(n)*m+r['limb'].index(key)
    def shift(key):
        ids=index(key)
        raw=g.op('Sub',g.channel(old,ids),g.channel(obs,offset+ids))
        return g.mul(raw,r['action_scale'][r['limb'].index(key)]/r['policy_dt'])
    def projection(key):
        return g.op('MatMul',g.channel(old,index(key)),(side/n)[:,None])
    hx=index('hipx')
    hs=r['action_scale'][r['limb'].index('hipx')]
    ref=g.channel(old,hx)
    delta=g.op('Sub',g.mul(g.channel(obs,pos+hx),1./hs),ref)
    hip=g.mul(delta,tune['track']+front*tune['lead_track'])
    bound=tune['hip_limit']/hs
    correction=g.op('Clip',g.add(hip,side*front*tune['spread']/hs),-bound,bound)
    matrix=np.zeros((n,n*m))
    matrix[np.arange(n),hx]=1.
    leg=g.add(g.channel(old,np.arange(n*m)),g.op('MatMul',correction,matrix))
    wheels=g.channel(old,n*m+np.arange(n))
    if 'pitch' in tune:
        omega=g.mul(g.channel(obs,d-1),1./r['omega_scale'])
        pitch=g.mul(g.channel(obs,d-2),1./r['omega_scale'])
        knee=shift('knee')
        arc=g.add(shift('hipy'),g.mul(knee,0.5))
        dv=g.add(g.mul(tune['pitch'],pitch),g.mul(tune['rotation']*side,omega),
                 g.mul(tune['knee_vel'],knee),g.mul(tune['arc_vel'],arc))
        cap=tune['velocity_limit']
        wheels=g.add(wheels,g.mul(g.op('Clip',dv,-cap,cap),1./r['action_scale'][-1]))
    net.graph.node.append(helper.make_node('Concat',[leg,wheels],[r['output']],axis=1))
    return net
