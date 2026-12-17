"""Continue the phase of the medium-speed gait on demand reductions in a single SDK model."""
import numpy as np
from .control import correct,memory
from pathlib import Path
import json,onnx
from onnx import helper
from v7.build import Block
from v9.build import interpolate
from gait import read
from sim import digest
from .bridge import make

def assemble(study,settings):
    s=read(Path(study['study']))
    cfg=read(Path(s['config']))
    rules=read(Path(read(Path(study['recipe']))['motion']))
    travel=rules['travel']
    base=read(Path(rules['paths']['base']))
    design=base['design']
    gait=base['gait']|json.loads(Path(travel['gait']).read_text())
    parent=Path(study['parent'])/'policy.onnx'
    model=onnx.load(parent)
    g=Block(model,'slow_down_')
    graph=model.graph
    r=cfg['runner']
    obs,out=r['input'],r['output']
    if graph.node[-1].output[0]!=out:raise ValueError('Unexpected output')
    old=g.name()
    graph.node[-1].output[0]=old
    limb=r['limb']
    axes=cfg['protocol']['axes']
    n,m,d=len(r['legs']),len(limb),len(axes)
    w=graph.input[0].type.tensor_type.shape.dim[1].dim_value
    slot=2*d+axes.index(s['side_axis'])
    y=g.channel(obs,slot)
    other=g.channel(obs,2*d+np.delete(np.arange(d),slot-2*d))
    cross=g.op('ReduceMax',g.op('Abs',other),keepdims=1)
    side,front=(np.asarray(design[key])for key in ('side','front'))
    def joint(label):
        j=limb.index(label)
        raw=g.channel(obs,w-n*(m+1)+np.arange(n)*m+j)
        return g.add(g.mul(raw,r['action_scale'][j]),np.asarray(r['nominal'])[:,j])
    def proj(v,direction):
        return g.op('MatMul',v,(direction/n)[:,None])
    def inside(v,limits):
        low,high=limits
        return g.op('And',g.op('Greater',v,low),g.op('Less',v,high))
    def allof(*tests):
        z=tests[0]
        for test in tests[1:]:z=g.op('And',z,test)
        return z
    knee=joint('knee')
    depth=proj(knee,front)
    width=proj(joint('hipx'),side)
    arc=g.add(joint('hipy'),g.mul(knee,.5))
    cs=proj(knee,-side/gait['lift'])
    sn=proj(arc,front*side/gait['arc'])
    radius2=g.add(g.mul(cs,cs),g.mul(sn,sn))
    symmetry=g.op('Max',g.op('Abs',proj(arc,front)),g.op('Abs',proj(arc,np.ones(n))))
    route=settings['route']
    if 'slide' in settings:
        slide=settings['slide']
        previous=proj(arc,np.ones(n))
        orthogonal=g.op('Abs',proj(arc,front))
        if 'feedback' in settings:
            servo=settings['feedback']
            orthogonal=g.op('Relu',g.add(orthogonal,-servo['cap']*servo['memory']))
        excess=2. if 'release' in settings.get('response',{}) else 1.
        symmetry=g.op('Max',orthogonal,
                      g.op('Relu',g.add(previous,-slide['offset']*excess)),g.mul(previous,-1.))

    gate=read(Path(travel['control']))['gate']
    z=g.channel(obs,2*d-1)
    onset,end=-np.cos(np.radians(travel['inclination']))
    low_start,low_end=-np.cos(np.radians(route.get('inclination',travel['inclination'])))
    def easing(start,finish):
        tilt=g.clip(g.mul(g.add(z,-start),1./(finish-start)))
        return g.mul(tilt,tilt,g.add(3.,g.mul(-2.,tilt)))
    # The original shared tilt limit used one common expression before routing.
    common=easing(onset,end) if 'inclination' not in route else None
    def actions(control,options):
        name=g.name()+'_'
        grid,values=control['input'],control['demand']
        if min(np.diff(values))<=0:raise ValueError('Nonmonotonic stride')
        demand=interpolate(g,y,grid,values)
        t=None
        if control is route and 'feedback' in settings:
            demand,t=correct(g,obs,y,demand,arc,front,previous,settings)
        mask=np.zeros(w)
        mask[slot]=1
        remap=g.add(obs,g.mul(g.op('Sub',demand,y),mask))
        branch=make(study,options)
        def rename(key):return remap if key==obs else name+key if key else key
        for init in branch.graph.initializer:
            init.name=rename(init.name)
            graph.initializer.append(init)
        for node in branch.graph.node:
            for field in (node.input,node.output):
                for j,v in enumerate(field):field[j]=rename(v)
            graph.node.append(node)
        return rename(out) if t is None else memory(g,rename(out),t,front,r)
    def attach(control,options,enable,start,finish,ramped=False):
        blend=common or easing(start,finish)
        value=actions(control,options)
        if ramped and 'slide' in settings:
            # Recover bounded progress from mean hip pitch using only the last action.
            # This mean is orthogonal to the diagonal phase and heading correction.
            step=r['policy_dt']/slide['time']
            response=settings.get('response',{})
            if 'pace' in response:
                roll=g.channel(obs,d+axes.index(s['side_axis']))
                pace=g.add(1.,g.mul(-response['pace'],roll))
                step=g.mul(step,g.op('Clip',pace,*response['bounds']))
            k=g.clip(g.add(g.mul(previous,1./slide['offset']),step))
            phase=k
            weight=None
            if 'release' in response:
                prior=g.mul(previous,1./slide['offset'])
                tail=g.clip(g.add(prior,-1.,r['policy_dt']/response['release']))
                ready=g.op('Greater',prior,settings['feedback']['ready'])
                after=g.op('Where',ready,tail,0.)
                phase=g.add(k,after)
                weight=g.op('Sub',1.,g.mul(after,after,g.add(3.,g.mul(-2.,after))))
            fast=actions(slide,settings['coast'])
            j=limb.index('hipy')
            offset=np.zeros(n*(m+1))
            offset[np.arange(n)*m+j]=slide['offset']/r['action_scale'][j]
            value=g.add(g.mul(k,value),g.mul(g.op('Sub',1.,k),fast),g.mul(phase,offset))
            if 'response' in settings:
                from . import residual
                value=residual.apply(g,value,obs,r,axes,s['side_axis'],front,side,settings['response'],k,weight)
        target=g.add(g.mul(blend,old),g.mul(g.op('Sub',1.,blend),value))
        return g.op('Where',enable,target,old)
    continuing=allof(inside(depth,route['depth']),g.op('Greater',width,route['width_min']),
              g.op('Less',symmetry,route['symmetry']),inside(radius2,np.square(route['radius'])),
              g.op('Less',cross,route['cross']),g.op('Greater',y,route['input'][0]),
              g.op('LessOrEqual',y,route['input'][-1]),g.op('Less',z,low_end))
    old=attach(route,settings['adjust'],continuing,low_start,low_end,True)
    if 'extended' in settings:
        control=settings['extended']
        old=attach(control,settings.get('high',{}),allof(
             g.op('Less',cross,route['cross']),g.op('Less',depth,gate['crouch']),
             g.op('GreaterOrEqual',y,control['input'][0]),g.op('Less',y,control['input'][-1]),
             g.op('Less',z,end)),onset,end)
    graph.node.append(helper.make_node('Identity',[old],[out]))
    if "settle" in settings:
        from . import settle
        settle.restore(model,cfg,settings,front,side)
    onnx.checker.check_model(model,full_check=True)
    return model,digest(parent)
