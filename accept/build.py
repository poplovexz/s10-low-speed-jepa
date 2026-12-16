"""Blend compliant motion with the parent when observable tracking errors grow."""
import argparse
import json
from pathlib import Path
import numpy as np
import onnx
from onnx import helper
from gait import read
from sim import digest
from v7.build import Block
from accept.export import append as damp
from accept.branch import Parts


def attach(model,parts,axis,tune,gate,tag_name=None):
    cfg,design=parts.cfg,parts.spec['design']
    r=cfg['runner']
    n,m,d=len(r['legs']),len(r['limb']),len(cfg['protocol']['axes'])
    src,dst=r['input'],r['output']
    tag='adaptive_'+(tag_name or axis)+'_'
    old=tag+'old'
    graph=model.graph
    if graph.node[-1].output[0]!=dst:
        raise ValueError('Unsupported parent')
    graph.node[-1].output[0]=old
    branch=parts.standalone(axis,tune)
    def rename(key):
        return tag+key if key and key!=src else key
    for init in branch.graph.initializer:
        init.name=rename(init.name)
        graph.initializer.append(init)
    for node in branch.graph.node:
        for names in (node.input,node.output):
            for i,k in enumerate(names):
                names[i]=rename(k)
        graph.node.append(node)
    g=Block(model,tag+'fade_')
    def fade(x,bounds):
        lo,hi=bounds
        if lo>=hi:
            raise ValueError('Increasing breakpoints needed')
        t=g.clip(g.mul(g.add(x,-lo),1./(hi-lo)))
        return g.mul(t,t,g.add(3.,g.mul(-2.,t)))
    def below(x,bounds):
        return g.op('Sub',1.,fade(x,bounds))
    index=cfg['protocol']['axes'].index(axis)
    amount=g.channel(src,2*d+index)
    if gate.get('both_directions'):
        amount=g.op('Abs',amount)
    other=g.add(*(g.op('Abs',g.channel(src,2*d+j)) for j in range(d) if j!=index))
    weight=g.mul(fade(amount,gate['on']),below(amount,gate['off']),below(other,gate['cross']))
    inclination=g.channel(src,2*d-1)
    weight=g.mul(weight,below(inclination,-np.cos(np.radians(gate['inclination']))))
    first=graph.input[0].type.tensor_type.shape.dim[1].dim_value-n*(m+1)
    def leg(key):
        j=r['limb'].index(key)
        u=g.channel(src,first+m*np.arange(n)+j)
        return g.add(g.mul(u,r['action_scale'][j]),np.asarray(r['nominal'])[:,j])
    # Previous joint targets encode the heading error orthogonal to gait phase.
    arc=g.add(leg('hipy'),g.mul(leg('knee'),0.5))
    def magnitude(vector,scale):
        coeff=np.asarray(design[vector])/(n*scale)
        return g.op('Abs',g.op('MatMul',arc,coeff[:,None]))
    err=magnitude('side',parts.spec['gait']['heading_bias'])
    if 'stance' in gate:
        from accept.support import enabled
        test=enabled(g,src,cfg,parts,gate['stance'],leg,arc,err)
        graph.node.append(helper.make_node('Where',[test,rename(dst),old],[dst]))
        return
    weight=g.mul(weight,below(err,gate['heading']))
    if 'demand' in gate:
        trim=magnitude('front',design['tracking']['memory_scale'])
        weight=g.mul(weight,below(trim,gate['demand']))
    motion=rename(dst)
    if 'return_from' in gate:
        # Use a small common fore-aft trim as a state variable in last_action.
        # It is orthogonal to diagonal phase, heading and stride corrections.
        # A loaded start can then keep its own gait all the way to standstill.
        bias=gate['posture_trim']
        if bias<=0:
            raise ValueError('The recovery posture offset must be positive')
        delta=np.zeros((n,m))
        j=r['limb'].index('hipy')
        delta[:,j]=bias/r['action_scale'][j]
        shift=np.concatenate([delta.ravel(),np.zeros(n)])
        motion=g.add(motion,shift)
        avg=g.op('MatMul',arc,np.full((n,1),1./n))
        held=g.op('And',g.op('Greater',avg,bias/2),g.op('Less',avg,bias*1.5))
        depth=g.op('MatMul',leg('knee'),(np.array(design['front'])/n)[:,None])
        transition=g.op('Less',depth,gate['return_from'])
        weight=g.op('Where',g.op('Or',held,transition),weight,0.)
    target=g.add(g.mul(weight,motion),g.mul(g.op('Sub',1.,weight),old))
    enabled=g.op('Greater',weight,0.)
    graph.node.append(helper.make_node('Where',[enabled,target,old],[dst]))


def compile_model(study,branches,out):
    paths=study['paths']
    dampers=read(Path(paths['damping']))
    parent=Path(paths['parent'])
    parts=Parts(paths)
    if digest(parent)!=dampers['parent_sha'] or digest(Path(paths['root'])/parts.cfg['source']['policy'])!=parts.cfg['source']['sha256']:
        raise ValueError('Model integrity error')
    if 'travel' in study:
        from accept.travel import load
        model=load(parts,study['travel'])
    else:
        model=onnx.load(parent)
    damp(model,parts.cfg,parts.spec,dampers)
    if 'recovery' in study:
        control=study['recovery']
        gains=json.loads(Path(control['settings']).read_text())
        attach(model,parts,'Y',gains,control,'support')
    for axis,path in branches.items():
        attach(model,parts,axis,json.loads(Path(path).read_text()),study['fade'][axis])
    if "compliance" in study:
        from accept.compliance import attach as soften
        soften(model,parts.cfg,study["compliance"])
    onnx.checker.check_model(model,full_check=True)
    with out.open('xb') as f:
        f.write(model.SerializeToString())


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--study',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--branch',action='append',nargs=2,default=[])
    a=cli.parse_args()
    compile_model(read(a.study),dict(a.branch),a.out)
