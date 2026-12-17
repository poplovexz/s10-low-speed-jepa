"""Bounded inertial feedback for active medium-to-low lateral transitions only."""
import numpy as np

def apply(g,value,obs,r,axes,side_axis,front,side,config,k,weight):
    n=len(front)
    m,d=len(r['limb']),len(axes)
    ix=r['limb'].index(config['joint'])
    hip=r['limb'].index('hipy')
    knee=r['limb'].index('knee')
    scale=r['action_scale']
    hx=m*np.arange(n)+ix
    roll=g.channel(obs,d+axes.index(side_axis))
    rate=g.mul(g.channel(obs,axes.index(config['front_axis'])),1./r['omega_scale'])
    yaw=g.mul(g.channel(obs,d-1),1./r['omega_scale'])
    def bound(x,key):
        limit=config[key]
        return g.op('Clip',x,-limit,limit)
    shift=bound(g.add(g.mul(roll,config['roll']),g.mul(rate,config['rate'])),'roll_cap')
    steer=bound(g.mul(yaw,config.get('yaw',0.)),'steer_cap')
    if 'end_yaw' in config:
        gain=g.add(config['yaw'],g.mul(k,config['end_yaw']-config['yaw']))
        steer=bound(g.mul(yaw,gain),'steer_cap')
    if 'integral' in config:
        def pose(j):
            raw=g.channel(value,m*np.arange(n)+j)
            return g.add(g.mul(raw,scale[j]),np.asarray(r['nominal'])[:,j])
        pitch=g.add(pose(hip),g.mul(pose(knee),.5))
        signal=g.op('MatMul',pitch,(side/n)[:,None])
        dead=config['dead']
        residual=g.op('Sub',signal,g.op('Clip',signal,-dead,dead))
        steer=bound(g.add(steer,g.mul(config['integral'],residual)),'steer_cap')
    x=g.add(shift,g.mul(steer,front))
    if config['damp']:
        vel=g.channel(obs,3*d+n*(m+1)+hx)
        x=g.add(x,bound(g.mul(vel,-config['damp']/r['speed_scale']),'damper_cap'))
    projection=np.zeros((n,n*(m+1)))
    projection[np.arange(n),hx]=1./scale[ix]
    delta=g.op('MatMul',x,projection)
    if config['support']:
        flex=bound(g.mul(roll,config['support']),'knee_cap')
        posture=np.zeros(n*(m+1))
        posture[m*np.arange(n)+knee]=front*side/scale[knee]
        posture[m*np.arange(n)+hip]=-.5*front*side/scale[hip]
        delta=g.add(delta,g.mul(flex,posture))
    if 'wheel' in config:
        wheel=np.zeros(n*(m+1))
        wheel[n*m:]=-side/scale[-1]
        delta=g.add(delta,g.mul(wheel,bound(g.mul(yaw,config['wheel']),'wheel_cap')))
    if weight is not None:delta=g.mul(weight,delta)
    return g.add(value,delta)
