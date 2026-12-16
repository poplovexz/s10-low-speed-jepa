"""Test bounded gyro bias learning from quiet standstill on the stock SDK interface."""
import argparse
from pathlib import Path
import numpy as np
import onnx
from onnx import helper
from gait import read
from v7.build import Block


def compile_model(plan):
    model=onnx.load(Path(plan['source']))
    if 'stance' in plan:
        from calibrate.lateral import append
        recipe=read(Path(plan['stance']['file']))
        append(model,recipe,recipe['options']|plan['stance']['settings'])
    cfg=read(Path(plan['config']))
    dsg=read(Path(plan['gait']))['design']
    r,p=cfg['runner'],cfg['protocol']
    before=list(model.graph.node)
    del model.graph.node[:]
    g=Block(model,'quiet_gyro_')
    obs=r['input']
    action=r['output']
    rules=plan['calibration']
    n=len(r['legs'])
    m=len(r['limb'])
    d=len(p['axes'])
    j=p['axes'].index(rules['axis'])
    cols=n*(m+1)
    width=g.g.input[0].type.tensor_type.shape.dim[1].dim_value
    if width!=3*(d+cols) or before[-1].output[0]!=action:
        raise ValueError('Unexpected observation layout')
    marker=np.array(dsg['front'])*np.array(dsg['side'])
    scale=rules['signal_scale']
    if not (scale>0 and abs(marker.sum())==0 and abs(marker@dsg['side'])==0):
        raise ValueError('The wheel projection must be orthogonal to forward motion and turning')
    def times(a,b):
        return g.mul(a,b)
    def absolute(u):
        return g.op('Abs',u)
    def all_of(first,*other):
        for v in other:
            first=g.op('And',first,v)
        return first
    def below(z,x):
        return g.op('Less',z,x)
    def max_abs(start,end):
        return g.op('ReduceMax',absolute(g.channel(obs,np.arange(start,end))),keepdims=1)
    def projection(v):
        return g.op('MatMul',v,(marker/n)[:,None])
    def clip(v,limit):
        return g.op('Clip',v,-limit,limit)
    def ramp(v,ab):
        low,high=ab
        return g.clip(g.mul(g.add(v,-low),1./(high-low)))
    def squash(v):
        return g.mul(v,v,g.add(3.,g.mul(-2.,v)))
    wheels=g.channel(obs,width-n+np.arange(n))
    last=projection(wheels)
    bound=rules['angle_limit']
    compatible=below(absolute(last),bound*scale*rules['tolerance'])
    bias=g.op('Where',compatible,clip(times(last,1./scale),bound),0.)
    angular=times(g.channel(obs,j),1./r['omega_scale'])
    cmd=g.channel(obs,2*d+np.arange(d))
    turn=absolute(g.channel(cmd,j))
    cross=g.op('ReduceMax',absolute(g.channel(cmd,np.delete(np.arange(d),j))),keepdims=1)
    still=below(g.op('Max',turn,cross),dsg['eps'])
    level=below(g.channel(obs,2*d-1),-np.cos(np.radians(rules['tilt_deg'])))
    quiet=all_of(still,level,below(max_abs(0,d),rules['angular_speed']*r['omega_scale']),
                 below(max_abs(width-2*cols,width-cols-n),rules['leg_speed']*r['speed_scale']),
                 below(max_abs(width-cols-n,width-cols),rules['wheel_speed']*r['speed_scale']))
    alpha=1.-np.exp(-r['policy_dt']/rules['integration_s'])
    sample=angular
    if "sensor_floor" in rules:
        sample=g.op("Where",below(absolute(angular),rules["sensor_floor"]),0.,angular)
    update=clip(g.add(bias,times(g.op("Sub",sample,bias),alpha)),bound)
    stored=g.op('Where',quiet,update,bias)
    speed=rules['speed']
    weight=g.mul(squash(ramp(turn,speed[:2])),g.op('Sub',1.,squash(ramp(turn,speed[2:]))),
                 g.op('Sub',1.,squash(ramp(cross,(0.,rules['cross'])))))
    use=all_of(level,below(dsg['eps'],weight))
    # Only the angular-rate channel sees a correction. A zero command
    # preserves the unmodified observations for the balance controller.
    dz=rules['deadband']
    effective=g.op('Sub',stored,clip(stored,dz))
    correction=g.op('Where',use,g.mul(effective,weight,rules['gain']*r['omega_scale']),0.)
    if 'phase' in plan:
        from calibrate.phase import lag
        dynamic=lag(g,obs,cfg,plan,clip,ramp)
        extra=g.op('Where',use,g.mul(dynamic,weight,r['omega_scale']),0.)
        correction=g.op('Sub',correction,extra)
    if 'lateral_gyro' in plan:
        lateral=plan['lateral_gyro']
        idx=p['axes'].index(lateral['axis'])
        vy=g.channel(cmd,idx)
        others=g.op('ReduceMax',absolute(g.channel(cmd,np.delete(np.arange(d),idx))),keepdims=1)
        band=lateral['speed']
        active=g.mul(squash(ramp(vy,band[:2])),g.op('Sub',1.,squash(ramp(vy,band[2:]))))
        # Use a standstill estimate only for a pure positive sidestep. Do not
        # subtract yaw phase feedback during sideways travel.
        valid=all_of(level,below(others,dsg['eps']),below(dsg['eps'],active),
                     below(lateral['min_estimate'],absolute(stored)))
        gain=lateral['gain']*r['omega_scale']
        correction=g.op('Where',valid,g.mul(effective,active,gain),correction)
        use=g.op('Or',use,valid)
    offset=g.mul(correction,np.eye(width)[j])
    # Remove the previous signed differential from the internal policy input.
    readback=compatible
    if rules.get("isolate",False):
        readback=all_of(compatible,g.op("Or",still,use))
    strip=g.op("Where",readback,last,0.)
    carried=g.mul(strip,np.r_[np.zeros(width-n),marker])
    adj=g.op('Sub',g.op('Sub',obs,offset),carried)
    for node in before:
        for i,name in enumerate(node.input):
            if name==obs:
                node.input[i]=adj
        g.g.node.append(node)
    prior=g.name()
    g.g.node[-1].output[0]=prior
    # Remember the estimate only while the original differential is neutral.
    # It cannot change the mean wheel target or left/right steering target.
    previous=projection(g.channel(prior,cols-n+np.arange(n)))
    neutral=below(absolute(previous),dsg['eps'])
    hold=all_of(neutral,g.op('Or',still,use))
    delta=g.op('Where',hold,g.op('Sub',g.mul(stored,scale),previous),0.)
    shift=g.mul(delta,np.r_[np.zeros(cols-n),marker])
    g.g.node.append(helper.make_node('Add',[prior,shift],[action]))
    onnx.checker.check_model(model,full_check=True)
    return model


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    obj=compile_model(read(args.plan))
    with args.out.open('xb') as f:
        f.write(obj.SerializeToString())
