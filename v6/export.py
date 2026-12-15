"""Append a smoothly gated positive lateral branch to a frozen S10 policy."""
import argparse
import json
from pathlib import Path
import onnx
from onnx import helper as oh
from gait import Graph, read
from v6.gait6 import build


def params(spec,updates):
    gait=spec['gait'].copy()
    design=spec['design'].copy()
    design['tracking']=design['tracking'].copy()
    initial=gait['lean']
    for key,val in updates.items():
        if key.startswith('t_'):
            design['tracking'][key[2:]]=val
        elif key.startswith('d_'):
            design[key[2:]]=val
        else:
            gait[key]=val
    if 'cal_bias' in gait:
        from copy import deepcopy
        tracker=design['tracking']
        tracker['weights']=deepcopy(tracker['weights'])
        tracker['weights']['positive']['bias']+=gait['cal_bias']
    gait['rest_narrow']+=gait['lean']-initial
    return design,gait


def append(model,base,new,cfg,design,gate):
    old=model.graph
    branch=new.graph
    size=len(base.graph.node)
    if list(old.node[:size]) != list(branch.node[:size]):
        raise ValueError('Factory trunks differ')
    output=cfg['runner']['output']
    if old.node[-1].output[0]!=output:
        raise ValueError('Unexpected legacy output')
    old.node[-1].output[0]='legacy'
    def rename(name):
        if name.startswith('gait_'):
            return 'lateral_'+name
        return 'updated' if name==output else name
    names={v.name for v in base.graph.initializer}
    for v in branch.initializer:
        if v.name not in names:
            v.name=rename(v.name)
            old.initializer.append(v)
    for node in branch.node[size:]:
        for fields in (node.input,node.output):
            for i,name in enumerate(fields):
                fields[i]=rename(name)
        old.node.append(node)
    g=Graph(model)
    g.index=max(int(v.split('_')[-1]) for v in
                [i.name for i in old.initializer]+[x for n in old.node for x in n.output]
                if v.startswith('gait_'))
    obs=cfg['runner']['input']
    n=len(cfg['protocol']['axes'])
    vx,vy,w=(g.channel(obs,2*n+i) for i in range(n))
    cross=g.add(g.op('Abs',vx),g.mul(g.op('Abs',w),design['half_length']))
    upper,lower=gate['off_at'],gate['full_until']
    if not 0<design['step_scale']<lower<upper<=design['blend_end']:
        raise ValueError('Invalid lateral gate')
    t=g.mul(g.clip(g.mul(g.add(vy,-gate['on_at']),1/(gate['full_from']-gate['on_at']))),
            g.clip(g.mul(g.op('Sub',upper,vy),1/(upper-lower))),
            g.clip(g.add(1.,g.mul(-1/gate['cross_width'],cross))))
    s=g.mul(t,t,g.add(3.,g.mul(-2.,t)))
    mixed=g.add(g.mul('legacy',g.op('Sub',1.,s)),g.mul('updated',s))
    old.node.append(oh.make_node('Identity',[mixed],[output]))
    onnx.checker.check_model(model)
    return model


def main(a):
    cfg=read(a.config)
    spec=read(a.gait)
    design,gait=params(spec,json.loads(a.params.read_text()))
    base=onnx.load(a.root/cfg['source']['policy'])
    old=onnx.load(a.old)
    improved=build(base,cfg,design,gait)
    model=append(old,base,improved,cfg,design,read(a.mix)['gate'])
    onnx.save(model,a.out)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('config','gait','params','mix','root','old','out'):
        p.add_argument('--'+name,required=True,type=Path)
    main(p.parse_args())
