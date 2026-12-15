"""Bounded longitudinal wheel assistance for resistance at small obstacles."""
import math
import numpy as np
from onnx import helper as oh


def assist(g,cfg,d,s):
    r=cfg['runner']
    a=len(cfg['protocol']['axes'])
    n=len(r['legs'])
    k=len(r['limb'])
    obs=r['input']
    previous=g.g.node[-1]
    if previous.output[0]!=r['output']:
        raise ValueError("Expected output node")
    source=g.name()
    previous.output[0]=source
    vx,vy,w=(g.channel(obs,2*a+i) for i in range(a))
    def mean(x):
        return g.op('MatMul',x,np.full((n,1),1./n))
    foot=k*n+np.arange(n)
    speed=g.mul(mean(g.channel(obs,3*a+(k+1)*n+foot)),-d['radius']/r['speed_scale'])
    gain=-d['radius']*r['action_scale'][-1]
    historic=g.mul(mean(g.channel(obs,3*a+2*(k+1)*n+foot)),gain)
    low=g.clip(g.mul(g.op('Sub',d['blend_end'],vx),1/(d['blend_end']-d['blend_begin'])))
    limit=g.op('Max',s['deadband'],g.mul(s['relative'],vx))
    if 'slow_deadband' in s:
        static=g.op('Max',s['slow_deadband'],g.mul(s['slow_relative'],vx))
        limit=g.add(limit,g.mul(low,g.op('Sub',static,limit)))
    deficit=g.op('Relu',g.op('Sub',g.op('Sub',vx,speed),limit))
    # At low speed, increase wheel torque gradually and decay it as motion resumes.
    prev=g.op('Clip',g.op('Sub',historic,vx),0.,s['cap'])
    slow=g.op('Min',s['cap'],g.add(g.mul(s['memory'],prev),g.mul(s['gain'],deficit)))
    slow=g.add(slow,g.mul(s['rolling'],vx))
    # At travel speed, require leg deflection in addition to low wheel speed.
    j=np.arange(n)*k
    hip=g.channel(obs,3*a+j+r['limb'].index('hipy'))
    knee=g.channel(obs,3*a+j+r['limb'].index('knee'))
    rest=np.asarray(r['nominal'])
    angle=g.add(hip,rest[:,1],g.mul(g.add(knee,rest[:,2]),0.5))
    flex=g.op('MatMul',angle,(-np.asarray(d['front'])/n)[:,None])
    pressed=g.clip(g.mul(g.add(flex,-s['relaxed']),1/(s['pressed']-s['relaxed'])))
    fast=g.mul(pressed,g.op('Min',s['drive_cap'],g.mul(deficit,s['drive_gain'])))
    fast=g.mul(fast,1.+np.asarray(d['front'])*s['bias'])
    bonus=g.add(g.mul(low,slow),g.mul(g.op('Sub',1.,low),fast))
    cross=g.add(g.op('Abs',vy),g.mul(d['half_length'],g.op('Abs',w)))
    axial=g.clip(g.add(1.,g.mul(-1/s['cross_width'],cross)))
    if 'rolling_trim' in s:
        # Compensate speed-dependent drivetrain losses for fast axial travel.
        lo,hi=s['rolling_range']
        travel=g.clip(g.mul(g.add(vx,-lo),1/(hi-lo)))
        trim=g.mul(g.op('Min',vx,s['rolling_cap']),travel,s['rolling_trim'])
        bonus=g.add(bonus,trim)
    ready=g.op('Greater',historic,g.mul(s['engage'],vx))
    upright=g.op('Less',g.channel(obs,2*a-1),-math.cos(math.radians(s['tilt_deg'])))
    ok=g.op('And',g.op('And',ready,upright),g.op('Greater',vx,0.))
    extra=g.op('Where',ok,g.mul(axial,bonus),0.)
    wheel=g.add(g.channel(source,foot),g.mul(extra,1/gain))
    legs=g.channel(source,np.arange(n*k))
    if 'compliance' in s:
        # Yield a fraction of the measured deflection at travel speed.
        lo,hi=s['compliance_range']
        high=g.clip(g.mul(g.add(vx,-lo),1/(hi-lo)))
        duty=g.mul(high,axial,g.op('Where',upright,1.,0.))
        q=g.channel(obs,3*a+np.arange(n*k))
        measured=g.mul(q,np.tile(1./np.asarray(r['action_scale'][:k]),n))
        gain=np.tile(s['compliance'],n)
        bound=s['compliance_cap']
        change=g.op('Clip',g.mul(gain,g.op('Sub',measured,legs)),-bound,bound)
        legs=g.add(legs,g.mul(duty,change))
        angular=g.channel(obs,3*a+(k+1)*n+foot)
        wheel_state=g.mul(angular,1./(r['speed_scale']*r['action_scale'][-1]))
        lost=g.op('Sub',wheel_state,wheel)
        wheel=g.add(wheel,g.mul(duty,s['wheel_compliance'],g.op('Clip',lost,-bound,bound)))
    if 'stopping' in s:
        # Start braking from forward travel. Symmetric flexion encodes the
        # remaining support transfer in the prior knee angles, without a timer.
        st=s['stopping']
        knee_id=r['limb'].index('knee')
        idx=j+knee_id
        earlier=g.channel(obs,3*a+2*(k+1)*n+np.arange(k*n))
        qprev=g.add(g.mul(g.channel(earlier,idx),r['action_scale'][knee_id]),rest[:,knee_id])
        front=np.array(d['front'])
        bend=mean(g.mul(front,qprev))
        cap=st['cap']
        remaining=g.op('Clip',g.add(bend,-st['rest']-st['release']),0.,cap)
        duty=g.clip(g.mul(remaining,1/st['slope']))
        zero=g.op('Less',g.add(g.op('Abs',vx),cross),d['eps'])
        norm=g.op('ReduceMax',g.op('Abs',earlier),keepdims=1)
        dev=g.op('ReduceMax',g.op('Abs',g.op('Sub',g.mul(front,qprev),bend)),keepdims=1)
        recent=g.op('And',g.op('Less',dev,d['eps']),g.op('Greater',norm,d['eps']))
        entering=g.op('Greater',historic,st['start'])
        eligible=g.op('Or',recent,entering)
        enabled=g.op('And',g.op('And',zero,upright),
                     g.op('And',eligible,g.op('Greater',remaining,d['eps'])))
        dq=g.channel(obs,3*a+(k+1)*n+j+r['limb'].index('hipy'))
        dk=g.channel(obs,3*a+(k+1)*n+idx)
        rate=mean(g.add(dq,g.mul(dk,.5)))
        change=g.add(g.mul(mean(angle),st['hip']),g.mul(rate,st['damp']/r['speed_scale']),
                     g.mul(duty,st['shift']))
        correction=g.mul(duty,g.op('Clip',change,-st['limit'],st['limit']))
        ratio=g.mul(remaining,1./cap)
        target_knee=g.mul(front,g.add(st['rest'],remaining))
        target_y=g.add(g.mul(target_knee,-.5),correction)
        width=g.op('Sub',st['stance'],g.mul(duty,g.add(st['narrow'],g.mul(st['center'],ratio))))
        target_x=g.add(g.mul(d['side'],width),g.mul(st['offset'],g.op('Sub',1.,duty)))
        raw=[g.mul(g.add(q,-rest[:,i]),1./r['action_scale'][i])
             for i,q in enumerate((target_x,target_y,target_knee))]
        stopped=g.channel(g.op('Concat',*raw,axis=1),np.arange(n*k).reshape(k,n).T.ravel())
        legs=g.op('Where',enabled,stopped,legs)
        braking=g.mul(duty,g.add(st['hold'],g.mul(ratio,st['brake']-st['hold'])))
        wheel=g.op('Where',enabled,braking,wheel)
    result=g.op('Concat',legs,wheel,axis=1)
    g.g.node.append(oh.make_node('Identity',[result],[r['output']]))
