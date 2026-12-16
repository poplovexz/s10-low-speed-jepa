"""Bounded load transfer for the S10 policy. State uses SDK last_action only."""
import math
import numpy as np
import onnx
from onnx import helper as oh
from v7.build import Block


def adapt(model,cfg,spec,settings):
    r=cfg['runner']
    design=spec['design']
    n=len(r['legs'])
    k=len(r['limb'])
    axes=len(cfg['protocol']['axes'])
    scale=np.array(r['action_scale'])
    nominal=np.array(r['nominal'])
    obs=r['input']
    g=Block(model,'balance_')
    out=r['output']
    if g.g.node[-1].output[0]!=out:
        raise ValueError('Expected the policy output last')
    source=g.name()
    g.g.node[-1].output[0]=source
    vx,vy,w=(g.channel(obs,2*axes+i) for i in range(axes))
    ids=np.arange(k*n)
    wheel_ids=k*n+np.arange(n)
    legs=g.channel(source,ids)
    wheels=g.channel(source,wheel_ids)
    j=np.arange(n)*k
    side=np.array(design['side'])
    front=np.array(design['front'])
    length=(k+1)*n
    vel=3*axes+length
    q=g.channel(obs,3*axes+ids)
    measured=g.mul(q,np.tile(1/scale[:k],n))
    rolling=g.mul(g.channel(obs,vel+wheel_ids),1/(r['speed_scale']*scale[-1]))
    def ramp(x,window):
        low,high=window
        if high<=low:
            raise ValueError('Empty activation range')
        return g.clip(g.mul(g.add(x,-low),1/(high-low)))
    if 'settle' in settings:
        s=settings['settle']
        x=r['limb'].index('hipx')
        target=spec['gait']['lean']-spec['gait']['rest_narrow']
        prior=g.channel(obs,vel+length+np.arange(length))
        width=g.add(g.mul(g.channel(prior,j+x),scale[x]),nominal[:,x])
        old=g.op('MatMul',width,(side/n)[:,None])
        # Release the initial abduction gradually. Limit this to stationary
        # starts so the additional angle cannot accumulate in moving gaits.
        fresh=g.op('Less',g.op('ReduceMax',g.op('Abs',prior),keepdims=1),design['eps'])
        gap=g.add(old,-target-s['release']*r['policy_dt'])
        preload=g.op('Where',fresh,s['max'],g.op('Clip',gap,0.,s['max']))
        demand=g.add(g.op('Abs',vx),g.op('Abs',vy),g.mul(g.op('Abs',w),design['half_length']))
        active=g.op('Less',demand,design['eps'])
        aligned=g.add(g.mul(g.channel(legs,j+x),scale[x]),nominal[:,x],
                      -side*target-spec['gait']['shift'])
        still=g.op('Less',g.op('ReduceMax',g.op('Abs',aligned),keepdims=1),design['eps'])
        delta=np.zeros(n*k)
        delta[j+x]=side/scale[x]
        legs=g.add(legs,g.mul(delta,g.op('Where',g.op('And',active,still),preload,0.)))
    routes=[('lateral',vy,vx),('forward',vx,vy)]
    routes.extend((key,vx,vy) for key in settings.get('forward_ranges',[]))
    for key,cmd,cross in routes:
        if key not in settings:
            continue
        s=settings[key]
        t=ramp(cmd,s['range'])
        other=g.add(g.op('Abs',cross),g.mul(g.op('Abs',w),design['half_length']))
        taper=g.clip(g.add(1.,g.mul(other,-1./s['cross'])))
        upright=g.op('Less',g.channel(obs,2*axes-1),-math.cos(math.radians(s['tilt_deg'])))
        duty=g.op('Where',upright,g.mul(t,taper),0.)
        if 'release' in s:
            duty=g.mul(duty,g.op('Sub',1.,ramp(cmd,s['release'])))
        dq=g.mul(g.channel(obs,vel+ids),np.tile(1/(r['speed_scale']*scale[:k]),n))
        slip=g.op('Sub',rolling,wheels)
        def corrections(profile):
            bias=np.array(profile['bias'])[None,:]*np.stack([side,front,front],axis=1)
            if 'diagonal' in profile:
                bias[:,r['limb'].index('hipx')]+=side*front*profile['diagonal']
            raw=g.add(g.mul(g.op('Sub',measured,legs),np.tile(profile['compliance'],n)),
                      g.mul(dq,np.tile(profile['velocity'],n)),(bias/scale[:k]).ravel())
            trim=profile['trim']
            if 'steer' in profile:
                trim=trim+side*profile['steer']
            change=g.add(g.mul(slip,profile['wheel']),trim)
            cap=profile['cap']
            return [g.op('Clip',x,-cap,cap) for x in (raw,change)]
        delta=corrections(s)
        if 'transfer' in s:
            profile=s['transfer']
            ratio=ramp(cmd,profile['range'])
            if 'release' in profile:
                ratio=g.mul(ratio,g.op('Sub',1.,ramp(cmd,profile['release'])))
            u=g.mul(ratio,ratio,g.add(3.,g.mul(-2.,ratio)))
            delta=[g.add(g.mul(old,g.op('Sub',1.,u)),g.mul(new,u))
                   for old,new in zip(delta,corrections(profile),strict=True)]
        legs=g.add(legs,g.mul(duty,delta[0]))
        wheels=g.add(wheels,g.mul(duty,delta[1]))
    g.g.node.append(oh.make_node('Concat',[legs,wheels],[out],axis=1))
    onnx.checker.check_model(model,full_check=True)
    return model
