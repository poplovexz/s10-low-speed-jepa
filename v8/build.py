"""Build the lateral, combined-command and drive controllers as a single ONNX."""
import argparse
import json
from pathlib import Path
import numpy as np
import onnx
from onnx import helper as oh
from gait import read
from v6.export import params
from v6.export import append
from v7.build import Block,add_turn,unit_observation
from v7.recovery import compensate
from v8.traction import traction
from v7.gait import build
from v8.balance import adapt
from v8.heading import feedforward


def crossing(model,base,cfg,spec,updates,gate):
    """Use a second stride curve while steering and translating together."""
    design,par=params(spec,updates)
    branch=build(base,cfg,design,par)
    graph=model.graph
    r=cfg['runner']
    previous=graph.node[-1]
    if previous.output[0]!=r['output']:
        raise ValueError('Expected a single policy output')
    previous.output[0]='straight_actions'
    def name(key):
        if key==r['output']:
            return 'cross_actions'
        return 'cross_'+key if key.startswith('gait_') else key
    existing={t.name for t in base.graph.initializer}
    for t in branch.graph.initializer:
        if t.name not in existing:
            t.name=name(t.name)
            graph.initializer.append(t)
    for node in branch.graph.node[len(base.graph.node):]:
        for fields in (node.input,node.output):
            for i,key in enumerate(fields):
                fields[i]=name(key)
        graph.node.append(node)
    g=Block(model,'steering_')
    n=len(cfg['protocol']['axes'])
    vx,vy,turn=(g.channel(r['input'],2*n+i) for i in range(n))
    def smooth(x):
        t=g.clip(x)
        return g.mul(t,t,g.add(3.,g.mul(-2.,t)))
    def rising(x,bounds):
        lo,hi=bounds
        if not lo<hi:
            raise ValueError('Invalid steering fade')
        return smooth(g.mul(g.add(x,-lo),1./(hi-lo)))
    demand=g.add(g.op('Abs',turn),g.mul(g.op('Abs',vx),gate['axial_weight']))
    gain=rising(demand,gate['turn'])
    lower=rising(vy,gate['enter'])
    upper=g.op('Sub',1.,rising(vy,gate['exit']))
    t=g.mul(gain,lower,upper)
    output=g.add(g.mul('straight_actions',g.op('Sub',1.,t)),g.mul('cross_actions',t))
    graph.node.append(oh.make_node('Identity',[output],[r['output']]))
    return model


def export(a):
    cfg,spec=read(a.config),read(a.gait)
    settings=json.loads(a.settings.read_text())
    extra=read(a.options)
    design,gait=params(spec,json.loads(a.params.read_text()))
    base=onnx.load(a.root/cfg['source']['policy'])
    legacy=spec['design'].copy()
    legacy.pop('turn_tracking')
    legacy['turn']=extra['turn']
    controls={k:v for k,v in extra['turn'].items() if k in spec['gait'] and k!='retention'}
    old=build(base,cfg,legacy,spec['gait']|controls)
    improved=build(base,cfg,design,gait)
    if "effort" in settings:
        from v8.effort import adjust
        adjust(improved,cfg,design,gait,settings["effort"])
    model=append(old,base,improved,cfg,design,read(a.mix)['gate'])
    add_turn(model,base,cfg,spec,extra['rotate'])
    compensate(Block(model,'slope_'),cfg,design,extra['recovery'])
    traction(model,cfg,design,extra['drive'],settings.get('traction',[]))
    if 'steering' in settings:
        updates=json.loads(a.cross.read_text())
        crossing(model,base,cfg,spec,updates,settings['steering'])
    feedforward(model,base,cfg,design,settings)
    unit_observation(model,cfg,extra['normalize'])
    net=adapt(model,cfg,spec,settings)
    onnx.save(net,a.out)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('config','root','gait','mix','options','params','settings','cross','out'):
        p.add_argument('--'+k,required=True,type=Path)
    export(p.parse_args())
