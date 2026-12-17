"""Screen low forward motion and stationary stance after five consecutive starts."""
from pathlib import Path
import numpy as np
import onnx
from onnx import helper
from v7.build import Block
from gait import read

def attach(model,cfg,plan,params,profile):
    design=read(Path(read(Path(profile['motion']))['paths']['base']))['design']
    recipe=read(Path(profile['recipe']))
    r,p=cfg['runner'],cfg['protocol']
    a=recipe['activation']
    n,m,d=len(r['legs']),len(r['limb']),len(p['axes'])
    j=r['limb'].index(recipe['joint'])
    axis=p['axes'].index(plan['axis'])
    obs,out=r['input'],r['output']
    scale=r['action_scale'][j]
    g=Block(model,'restart_'+plan['axis']+'_' if 'drive' in plan else 'restart_')
    last=model.graph.node[-1]
    if last.output[0]!=out:raise ValueError('Unexpected action name')
    raw=g.name()
    last.output[0]=raw
    side,front=[np.array(design[key])for key in ('side','front')]
    def ease(x,lo,hi):
        q=g.clip(g.mul(g.add(x,-lo),1./(hi-lo)))
        return g.mul(q,q,g.add(3.,g.mul(q,-2.)))
    def window(x,rule):
        lo,begin,end,hi=rule
        return g.mul(ease(x,lo,begin),g.op('Sub',1.,ease(x,end,hi)))
    x=g.channel(obs,2*d+axis)
    cross=g.channel(obs,2*d+np.delete(np.arange(d),axis))
    amount=g.op('ReduceMax',g.op('Abs',cross),keepdims=1)
    inclination=g.channel(obs,2*d-1)
    tilt=g.op('Sub',1.,ease(inclination,*-np.cos(np.radians(plan['tilt']))))
    moving=g.mul(window(x,plan['band']),g.op('Sub',1.,ease(amount,0.,a['cross'])))
    shift=g.mul(moving,-params['narrow']*side-params['front']*front)
    hx=m*np.arange(n)+j
    if params['stand']:
        w=model.graph.input[0].type.tensor_type.shape.dim[1].dim_value
        prior=g.channel(obs,w-n*(m+1)+hx)
        physical=g.add(g.mul(prior,scale),np.asarray(r['nominal'])[:,j])
        width=g.op('MatMul',physical,(side/n)[:,None])
        zero=g.op('Less',g.op('Max',g.op('Abs',x),amount),design['eps'])
        sustain=g.op('Where',zero,window(width,plan['rest_range']),0.)
        shift=g.add(shift,g.mul(sustain,side*params['stand']))
    projection=np.zeros((n,n*(m+1)))
    projection[np.arange(n),hx]=1./scale
    if 'drive' in plan:
        support=read(Path(plan['drive']))['support']
        if plan['axis']!=support['axis']:raise ValueError('Invalid lateral axis')
        joint=r['limb'].index(support['bend'])
        bend=g.channel(raw,np.arange(n)*m+joint)
        pose=g.add(g.mul(bend,r['action_scale'][joint]),np.asarray(r['nominal'])[:,joint])
        depth=g.op('MatMul',pose,(front/n)[:,None])
        low=g.op('Sub',1.,ease(depth,*support['range']))
        velocity=g.channel(obs,3*d+n*(m+1)+n*m+np.arange(n))
        measured=g.mul(velocity,1./(r['speed_scale']*r['action_scale'][-1]))
        command=g.channel(raw,n*m+np.arange(n))
        error=g.op('Sub',measured,command)
        bound=support['correction_cap']/r['action_scale'][-1]
        feedback=g.op('Clip',g.mul(error,params['wheel']),-bound,bound)
        trim=g.mul(moving,np.asarray(support['wheel_mask']),feedback)
        if 'relief' in params:
            q=g.channel(obs,3*d+hx)
            v=g.channel(obs,3*d+n*(m+1)+hx)
            goal=g.mul(g.channel(raw,hx),scale)
            balance=g.add(g.op('Sub',q,goal),g.mul(v,r['kd'][j]/(r['kp'][j]*r['speed_scale'])))
            factors=np.array([params['relief'] if leg in plan['legs'] else 0. for leg in r['legs']])
            bias=g.op('Clip',g.mul(balance,factors),-a['limit'],a['limit'])
            shift=g.add(shift,g.mul(moving,bias))
        delta=g.op('Concat',g.op('MatMul',shift,projection[:,:m*n]),trim,axis=1)
        corrected=g.add(raw,g.mul(delta,low,tilt))
    else:
        corrected=g.add(raw,g.op('MatMul',g.mul(shift,tilt),projection))
    model.graph.node.append(helper.make_node('Identity',[corrected],[out]))
    onnx.checker.check_model(model,full_check=True)
    return model
