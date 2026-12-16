"""Blend bounded longitudinal deflection gains across travel speeds."""
from onnx import helper as oh
from v7.build import Block
from v7.drive import assist


def traction(model,cfg,design,normal,profiles):
    graph=model.graph
    key=cfg['runner']['output']
    if graph.node[-1].output[0]!=key:
        raise ValueError('Missing pre-drive output')
    graph.node[-1].output[0]='unassisted'
    g=Block(model,'traction_')
    vx=g.channel(cfg['runner']['input'],2*len(cfg['protocol']['axes']))
    last=None
    bound=0.
    for idx,profile in enumerate([{}]+profiles):
        graph.node.append(oh.make_node('Identity',['unassisted'],[key]))
        variant=normal|profile.get('update',{})
        assist(Block(model,f'travel{idx}_'),cfg,design,variant)
        out=g.name()
        graph.node[-1].output[0]=out
        if last is None:
            last=out
            continue
        lo,hi=profile['range']
        if not bound<=lo<hi:
            raise ValueError('Overlapping drive transition ranges')
        bound=hi
        t=g.clip(g.mul(g.add(vx,-lo),1./(hi-lo)))
        u=g.mul(t,t,g.add(3.,g.mul(-2.,t)))
        last=g.add(g.mul(last,g.op('Sub',1.,u)),g.mul(out,u))
    graph.node.append(oh.make_node('Identity',[last],[key]))
