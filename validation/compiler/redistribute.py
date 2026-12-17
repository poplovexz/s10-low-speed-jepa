"""Limit stance corrections to steady low positive lateral motion with a near-level trunk."""
from pathlib import Path
import numpy as np
from onnx import helper
from gait import read
from v7.build import Block

def apply(model,spec,opt,cfg,base):
    rule=spec['relief']
    policy=read(Path(rule['rule']))
    controls=policy['activation']
    r,p=cfg['runner'],cfg['protocol']
    n,m,d=len(r['legs']),len(r['limb']),len(p['axes'])
    size=n*(m+1)
    side,front=[np.array(base['design'][k]) for k in ('side','front')]
    axis=p['axes'].index(policy['support']['axis'])
    obs,out=r['input'],r['output']
    g=Block(model,rule.get('prefix','share_lateral_'))
    end=model.graph.node[-1]
    if end.output[0]!=out:raise ValueError('Unexpected output action')
    raw=g.name()
    end.output[0]=raw
    def minus(x,y):return g.op('Sub',x,y)
    def curve(x,lo,hi):
        t=g.clip(g.mul(minus(x,lo),1./(hi-lo)))
        return g.mul(t,t,minus(3.,g.mul(t,2.)))
    def band(x,ramp):
        return g.mul(curve(x,*ramp[:2]),minus(1.,curve(x,*ramp[2:])))
    def bound(x,cap):return g.op('Clip',x,-cap,cap)
    def dot(x,v):return g.op('MatMul',x,(v/n)[:,None])
    def angles(j):
        ix=r['limb'].index(j)
        return g.add(g.mul(g.channel(raw,np.arange(n)*m+ix),r['action_scale'][ix]),np.array(r['nominal'])[:,ix])
    cmd=g.channel(obs,2*d+axis)
    other=g.channel(obs,2*d+np.delete(np.arange(d),axis))
    cross=g.op('ReduceMax',g.op('Abs',other),keepdims=1)
    tilt=g.channel(obs,2*d-1)
    q=angles(policy['support']['bend'])
    depth=dot(q,front)
    weight=g.mul(band(cmd,rule['motion']),band(depth,rule['depth']),
        minus(1.,curve(cross,0.,controls['cross'])),minus(1.,curve(tilt,*-np.cos(np.radians(controls['tilt'])))))
    if 'feedback' in spec:
        response=spec['feedback']
        arc=g.add(angles(rule['pitch']),g.mul(.5,q))
        if 'recovery_profile' in response:
            # Use the existing policy's marker, which is orthogonal to
            # the speed, steering and diagonal phase projections.
            origin=read(Path(response['recovery_profile']))['recovery']['posture_trim']
            phase=dot(arc,np.ones(n))
            lower,upper=response['phase_range']
            detected=g.op('And',g.op('Greater',phase,lower*origin),g.op('Less',phase,upper*origin))
            weight=g.op('Where',detected,weight,0.)
        effort=g.op('Abs',dot(arc,front/base['design']['tracking']['memory_scale']))
        yaw=g.op('Abs',dot(arc,side/base['gait']['heading_bias']))
        # Return authority to the original recovery gait when speed or
        # heading corrections approach saturation.
        effort_limit=minus(1.,curve(effort,opt['begin'],opt['begin']+response['taper']))
        yaw_limit=minus(1.,curve(yaw,*response['heading']))
        weight=g.mul(weight,effort_limit,yaw_limit)
    j=r['limb'].index(policy['joint'])
    ix=m*np.arange(n)+j
    nominal=angles(policy['joint'])
    error=minus(g.channel(obs,3*d+ix),g.mul(g.channel(raw,ix),r['action_scale'][j]))
    velocity=g.mul(g.channel(obs,3*d+size+ix),1./r['speed_scale'])
    def joint_map(joint):
        pos=r['limb'].index(joint)
        project=np.zeros((n,n*m))
        project[np.arange(n),np.arange(n)*m+pos]=1./r['action_scale'][pos]
        return project
    # Maintain the independent heading and velocity channels in hipy + knee / 2.
    shift=-opt['width']*side+opt['bias']+opt['front']*front+opt['diagonal']*side*front
    unload=g.add(error,g.mul(velocity,r['kd'][j]/r['kp'][j]))
    mask=np.array([int(k in rule['legs'])for k in r['legs']])
    x=g.add(shift,g.mul(opt['relax']*mask,unload))
    knee=opt['balance']*side*front+opt['pitch']*np.ones(n)
    kmap=joint_map(policy['support']['bend'])-.5*joint_map(rule['pitch'])
    legs=g.add(g.op('MatMul',bound(x,controls['limit']),joint_map(policy['joint'])),knee@kmap)
    wheel=g.channel(raw,m*n+np.arange(n))
    speed=g.mul(g.channel(obs,3*d+size+m*n+np.arange(n)),1./(r['speed_scale']*r['action_scale'][-1]))
    cap=rule['wheel_cap']/r['action_scale'][-1]
    correction=bound(g.mul(minus(speed,wheel),np.array(policy['support']['wheel_mask'])*opt['track']),cap)
    delta=g.op('Concat',legs,correction,axis=1)
    adjusted=g.add(raw,g.mul(weight,delta))
    model.graph.node.append(helper.make_node('Where',[g.op('Greater',weight,0.),adjusted,raw],[out]))
