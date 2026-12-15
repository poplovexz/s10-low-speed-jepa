"""Build one deployable ONNX, including normalization of projected gravity."""
import argparse
from pathlib import Path
import json
import numpy as np
import onnx
from onnx import helper as oh
from gait import Graph,read
from v6.export import append,params
from v7.gait import build


class Block(Graph):
    def __init__(self,model,prefix):
        super().__init__(model)
        self.prefix=prefix

    def name(self):
        self.index+=1
        return self.prefix+str(self.index)


def unit_observation(net,cfg,settings):
    # Keep the original observation when the sensor is already on the unit
    # sphere, or invalid. Never reinterpret a missing vector as "upright".
    r=cfg['runner']
    dim=net.graph.input[0].type.tensor_type.shape.dim[1].dim_value
    n=len(cfg['protocol']['axes'])
    key=r['input']
    nodes=list(net.graph.node)
    del net.graph.node[:]
    g=Block(net,'normalize_')
    gravity=g.channel(key,np.arange(n,2*n))
    square=g.op('MatMul',g.mul(gravity,gravity),np.ones((n,1)))
    norm=g.op('Sqrt',square)
    lo,hi=settings['valid_norm']
    valid=g.op('And',g.op('Greater',norm,lo),g.op('Less',norm,hi))
    correct=g.op('Greater',g.op('Abs',g.add(norm,-1.)),settings['tolerance'])
    direction=g.op('Div',gravity,g.op('Max',norm,lo))
    q=g.op('Where',g.op('And',valid,correct),direction,gravity)
    obs=g.op('Concat',g.channel(key,np.arange(n)),q,g.channel(key,np.arange(2*n,dim)),axis=1)
    for node in nodes:
        for i,name in enumerate(node.input):
            if name==key:
                node.input[i]=obs
        g.g.node.append(node)
    return net


def add_turn(model,base,cfg,spec,settings):
    """Keep the original rest pose while blending in the in-place turn controller."""
    design=spec['design'].copy()
    design.pop('turn_tracking')
    design['turn']=settings
    if 'cos_diag' in settings:
        design['entry']=settings
    if 'phase_min' in settings:
        design['phase_min']=settings['phase_min']
    gait=spec['gait']|{k:v for k,v in settings.items() if k in spec['gait'] and k!='retention'}
    turn=build(base,cfg,design,gait)
    output=cfg['runner']['output']
    prior=model.graph
    prior.node[-1].output[0]='combined'
    def rename(key):
        if key.startswith('gait_'):
            return 'turn_'+key
        return 'rotating' if key==output else key
    names={t.name for t in base.graph.initializer}
    for t in turn.graph.initializer:
        if t.name not in names:
            t.name=rename(t.name)
            prior.initializer.append(t)
    for op in turn.graph.node[len(base.graph.node):]:
        for fields in (op.input,op.output):
            for i,value in enumerate(fields):
                fields[i]=rename(value)
        prior.node.append(op)
    g=Block(model,'route_')
    n=len(cfg['protocol']['axes'])
    vx,vy,w=(g.channel(cfg['runner']['input'],2*n+i) for i in range(n))
    move=g.add(g.op('Abs',vx),g.op('Abs',vy))
    stand=g.clip(g.op('Sub',1.,g.mul(move,1./settings['moving'])))
    demand=g.clip(g.mul(g.op('Abs',w),1./settings['onset']))
    t=g.mul(demand,stand)
    ratio=g.mul(t,t,g.add(3.,g.mul(-2.,t)))
    result=g.add(g.mul('combined',g.op('Sub',1.,ratio)),g.mul('rotating',ratio))
    prior.node.append(oh.make_node('Identity',[result],[output]))


def assemble(a):
    cfg,spec=read(a.config),read(a.gait)
    extra=read(a.options)
    design,gait=params(spec,json.loads(a.params.read_text()))
    base=onnx.load(a.root/cfg['source']['policy'])
    if 'turn' in extra:
        legacy=spec['design'].copy()
        legacy.pop('turn_tracking')
        legacy['turn']=extra['turn']
        old=build(base,cfg,legacy,spec['gait']|{k:v for k,v in extra['turn'].items() if k in spec['gait'] and k!='retention'})
    else:
        old=onnx.load(a.old)
    improved=build(base,cfg,design,gait)
    model=append(old,base,improved,cfg,design,read(a.mix)['gate'])
    if 'rotate' in extra:
        add_turn(model,base,cfg,spec,extra['rotate'])
    if 'recovery' in extra:
        from v7.recovery import compensate
        compensate(Block(model,'slope_'),cfg,design,extra['recovery'])
    if 'drive' in extra:
        from v7.drive import assist
        assist(Block(model,'drive_'),cfg,design,extra['drive'])
    if 'normalize' in extra:
        unit_observation(model,cfg,extra['normalize'])
    onnx.checker.check_model(model,full_check=True)
    onnx.save(model,a.out)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('config','gait','params','mix','root','old','options','out'):
        p.add_argument('--'+name,required=True,type=Path)
    assemble(p.parse_args())
