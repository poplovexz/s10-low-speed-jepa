"""Compile a phase-shaped positive sidestep into the immutable V9 graph."""
import argparse
import json
from tempfile import TemporaryDirectory
from v9.build import build as from_v8
from pathlib import Path
import numpy as np
import onnx
from onnx import helper
from gait import read
from sim import digest
from v6.export import params
from v7.gait import build
from v7.build import Block
from v9.build import interpolate


def append(model, branch, cfg, design, control):
    r=cfg['runner']
    src,dst=r['input'],r['output']
    graph=model.graph
    n=len(cfg['protocol']['axes'])
    if graph.node[-1].output[0]!=dst:
        raise ValueError('Unknown parent graph')
    graph.node[-1].output[0]='prior_actions'
    g=Block(model,'selector_')
    x,y,w=[g.channel(src,2*n+i) for i in range(n)]
    low,high=control['input'][0],control['input'][-1]
    if not np.all(np.diff(control['demand'])>0):
        raise ValueError('Stride demand must increase with command')
    requested=interpolate(g,y,control['input'],control['demand'])
    mask=np.zeros(graph.input[0].type.tensor_type.shape.dim[1].dim_value)
    mask[2*n+cfg['protocol']['axes'].index('Y')]=1.
    remapped=g.add(src,g.mul(g.op('Sub',requested,y),mask))
    def rename(key):
        if key==src:
            return remapped
        return 'swing_'+key if key else key
    for init in branch.graph.initializer:
        init.name=rename(init.name)
        graph.initializer.append(init)
    for node in branch.graph.node:
        for group in (node.input,node.output):
            for j,name in enumerate(group):
                group[j]=rename(name)
        graph.node.append(node)
    side=g.op('And',g.op('Greater',y,low),g.op('Less',y,high))
    cross=g.add(g.op('Abs',x),g.mul(g.op('Abs',w),design['half_length']))
    side=g.op('And',side,g.op('Less',cross,g.mul(y,control['cross_ratio'])))
    # During deceleration keep the crouched controller until its legs extend.
    limb=len(r['limb'])
    count=len(r['legs'])
    first=len(mask)-count*(limb+1)
    knee=r['limb'].index('knee')
    prior=g.channel(src,first+limb*np.arange(count)+knee)
    angles=g.add(g.mul(prior,r['action_scale'][knee]),np.asarray(r['nominal'])[:,knee])
    depth=g.op('MatMul',angles,(np.asarray(design['front'])/count)[:,None])
    side=g.op('And',side,g.op('Less',depth,control['crouch']))
    # Yield to the existing controller as inclination increases.
    gz=g.channel(src,2*n-1)
    start,end=-np.cos(np.radians(design['tilt_guard_deg']))
    blend=g.clip(g.mul(g.add(gz,-start),1./(end-start)))
    weight=g.mul(blend,blend,g.add(3.,g.mul(-2.,blend)))
    target=g.add(g.mul(weight,'prior_actions'),g.mul(g.op('Sub',1.,weight),rename(dst)))
    graph.node.append(helper.make_node('Where',[side,target,'prior_actions'],[dst]))


def compile_model(a):
    cfg=read(a.config)
    spec=read(a.study)
    if digest(a.parent)!=spec['parent_sha']:
        raise ValueError('Parent hash differs')
    if 'support' in spec:
        parent=read(a.parent.with_name('control.toml'))
        parent['load']['support'].update(spec['support'])
        with TemporaryDirectory() as tmp:
            rebuilt=Path(tmp)/a.parent.name
            from_v8(a.config,a.root,a.base.parent,parent,'AB',rebuilt)
            if digest(rebuilt)!=spec['support_sha']:
                raise ValueError('Inconsistent support variant')
            model=onnx.load(rebuilt)
    else:
        model=onnx.load(a.parent)
    factory=a.root/cfg['source']['policy']
    if digest(factory)!=cfg['source']['sha256']:
        raise ValueError('Unexpected SDK model')
    design,par=params(read(a.base),json.loads(a.params.read_text()))
    for name in ('tracking','turn_tracking'):
        design.pop(name)
    branch=build(onnx.load(factory),cfg,design,par,standalone=True)
    append(model,branch,cfg,design,spec['gate'])
    onnx.checker.check_model(model,full_check=True)
    with a.out.open('xb') as f:
        f.write(model.SerializeToString())


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for name in ('config','study','root','base','parent','params','out'):
        cli.add_argument('--'+name,type=Path,required=True)
    compile_model(cli.parse_args())
