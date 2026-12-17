"""Remove the temporary support trim from the braking controller's own action history."""
from pathlib import Path
import numpy as np
from onnx import numpy_helper
from v7.build import Block
from gait import read

def restore(model,cfg,settings,front,side):
    graph=model.graph
    r=cfg['runner']
    n,m,d=len(front),len(r['limb']),len(cfg['protocol']['axes'])
    w=graph.input[0].type.tensor_type.shape.dim[1].dim_value
    indices=w-n*(m+1)+np.arange(n*m)
    table={v.name:numpy_helper.to_array(v) for v in graph.initializer}
    rc=settings['response']
    rule=settings['settle']
    targets=[j for j,node in enumerate(graph.node)if node.op_type=='Gather'
             and node.output[0].startswith(rule['branch']) and np.array_equal(table.get(node.input[1]),indices)]
    if len(targets)!=1:raise ValueError('Ambiguous history channel in the braking graph')
    index,=targets
    old=graph.node[index].output[0]
    remaining=list(graph.node[index+1:])
    del graph.node[index+1:]
    g=Block(model,'restore_support_')
    def joint(key):
        j=r['limb'].index(key)
        obs=g.channel(old,m*np.arange(n)+j)
        return g.add(g.mul(obs,r['action_scale'][j]),np.array(r['nominal'])[:,j])
    def dot(x,vector):
        return g.op('MatMul',x,(vector/n)[:,None])
    def below(x,hi):return g.op('Less',x,hi)
    def above(x,lo):return g.op('Greater',x,lo)
    def absolute(x):return g.op('Abs',x)
    rotate=front*side
    bend=joint('knee')
    pitch=g.add(joint('hipy'),g.mul(.5,bend))
    mean=dot(pitch,np.ones(n))
    depth=dot(bend,front)
    width=dot(joint(rc['joint']),side)
    residual=dot(bend,rotate)
    threshold=settings['route']
    low,high=threshold['depth']
    tolerance=threshold['symmetry']
    limit=settings['feedback']['memory']*settings['feedback']['cap']
    span=settings['slide']['offset']*(2. if 'release'in rc else 1.)
    schema=read(Path(rule['motion']))
    design=read(Path(schema['paths']['base']))['design']
    commands=g.channel(r['input'],2*d+np.arange(d))
    active=below(g.op('ReduceMax',absolute(commands),keepdims=1),design['eps'])
    # Validate the previously encoded posture. Do not change IMU, position or rate observations.
    for predicate in (above(mean,0.),below(mean,span+tolerance),below(absolute(dot(pitch,front)),limit+tolerance),
                      above(width,threshold['width_min']),above(depth,low),below(depth,high),
                      below(absolute(dot(bend,np.ones(n))),tolerance),below(absolute(residual),rc['knee_cap']+tolerance)):
        active=g.op('And',active,predicate)
    coeff=np.zeros(n*m)
    for key,factor in [('knee',1.),('hipy',-.5)]:
        j=r['limb'].index(key)
        coeff[m*np.arange(n)+j]=rotate*factor/r['action_scale'][j]
    cleaned=g.op('Sub',old,g.mul(residual,coeff))
    history=g.op('Where',active,cleaned,old)
    for node in remaining:
        if node.output[0].startswith(rule['branch']):
            for i,x in enumerate(node.input):
                if x==old:node.input[i]=history
        graph.node.append(node)
