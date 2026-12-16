"""Evaluate bounded stance and wheel feedback with the same mass, surface, delay and gyro errors."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
import onnx
from onnx import helper
import numpy as np
from sim import digest
from gait import read
from v7.build import Block
from v7.match import load,save
from accept.robust import jobs,run


def append(model,plan,options):
    r=read(Path(plan['config']))['runner']
    cfg=read(Path(plan['config']))['protocol']
    rules=plan['activation']
    gate=read(Path(plan['profile']))['fade'][rules['axis']]['stance']
    design=read(Path(plan['gait']))['design']
    obs,act=r['input'],r['output']
    d,n,m=len(cfg['axes']),len(r['legs']),len(r['limb'])
    cols=n*(m+1)
    a,b=(np.array(design[k]) for k in ['front','side'])
    g=Block(model,'support_trial_')
    raw=g.name()
    if g.g.node[-1].output[0]!=act:
        raise ValueError('Expected final action node')
    g.g.node[-1].output[0]=raw
    def ramp(v,ab):
        x,y=ab
        raw=g.clip(g.mul(g.add(v,-x),1./(y-x)))
        return g.mul(raw,raw,g.add(3.,g.mul(-2.,raw)))
    def fade(v,ab):
        return g.op('Sub',1.,ramp(v,ab))
    def limit(v,bound):
        return g.op('Clip',v,-bound,bound)
    z=cfg['axes'].index(rules['axis'])
    cmd=g.channel(obs,2*d+z)
    other=g.channel(obs,2*d+np.delete(np.arange(d),z))
    cross=g.op('ReduceMax',g.op('Abs',other),keepdims=1)
    orientation=g.channel(obs,2*d-1)
    k=r['limb'].index('knee')
    idx=np.arange(n)*m
    knee=g.add(np.array(r['nominal'])[:,k],g.mul(g.channel(raw,idx+k),r['action_scale'][k]))
    mean=g.op('MatMul',knee,(a/n)[:,None])
    level=-np.cos(np.radians(rules['tilt']))
    speed=rules['speed']
    weight=g.mul(ramp(cmd,speed[:2]),fade(cmd,speed[2:]),
                 ramp(mean,[gate['depth'],rules['depth_end']]),
                 fade(cross,[0.,rules['cross']]),fade(orientation,level))
    if 'heading' in options:
        h=r['limb'].index('hipy')
        hip=g.add(np.array(r['nominal'])[:,h],g.mul(g.channel(raw,idx+h),r['action_scale'][h]))
        arc=g.add(hip,g.mul(knee,.5))
        gait=read(Path(plan['gait']))['gait']
        def project(v):
            return g.op('MatMul',arc,(v/n)[:,None])
        error=g.op('Abs',project(b/gait['heading_bias']))
        demand=g.op('Abs',project(a/design['tracking']['memory_scale']))
        marker=g.op('Abs',project(np.ones(n)))
        recovery=read(Path(plan['profile']))['recovery']['posture_trim']
        factor=g.op('Where',g.op('Less',marker,recovery*.5),1.,options['recovery'])
        if 'stride_gain' in options:
            active=g.mul(weight,fade(error,options['heading']),factor)
            weight=g.mul(active,fade(demand,options['demand']))
        else:
            weight=g.mul(weight,fade(error,options['heading']),fade(demand,options['demand']),factor)
    j=r['limb'].index('hipx')
    scale=r['action_scale'][j]
    delta=g.op('Sub',g.channel(obs,3*d+idx+j),g.mul(g.channel(raw,idx+j),scale))
    correction=g.add(g.mul(delta,options['follow']),-b*options['width']+options['shift'])
    project=np.zeros((n,n*m))
    project[np.arange(n),idx+j]=1./scale
    if 'stride_gain' in options:
        correction=g.mul(weight,limit(correction,rules['joint_cap']))
        # Lift is the alternating component of the commanded knees. Add a
        # small in-phase abduction only when the observer requests more stride.
        quadrature=g.op('MatMul',knee,(-b/n)[:,None])
        extra=g.mul(quadrature,a*b*options['stride_gain'])
        drive=g.mul(active,ramp(demand,options['stride_range']))
        if 'lift_gain' in options:
            # Taper at ordinary stride demands. Hip and knee adjust together
            # so the fore-aft arc used by the yaw and speed loops is invariant.
            raise_by=g.mul(-b*options['lift_gain'],quadrature,drive)
            raise_by=limit(raise_by,options['lift_cap'])
            delta_matrix=np.zeros_like(project)
            delta_matrix[np.arange(n),idx+k]=1./r['action_scale'][k]
            delta_matrix[np.arange(n),idx+h]=-.5/r['action_scale'][h]
        correction=limit(g.add(correction,g.mul(drive,extra)),rules['joint_cap'])
    else:
        correction=limit(correction,rules['joint_cap'])
    hips=g.op('MatMul',correction,project)
    wheel_velocity=g.channel(obs,3*d+cols+n*m+np.arange(n))
    wheel_target=g.mul(g.channel(raw,n*m+np.arange(n)),r['action_scale'][-1])
    error=g.op('Sub',g.mul(wheel_velocity,1./r['speed_scale']),wheel_target)
    adjust=limit(g.mul(error,options['roll']),rules['wheel_cap'])
    wheels=g.mul(adjust,1./r['action_scale'][-1])
    if 'stride_gain' in options:
        update=g.op('Concat',hips,g.mul(weight,wheels),axis=1)
    else:
        update=g.mul(weight,g.op('Concat',hips,wheels,axis=1))
    if 'lift_gain' in options:
        lift=g.op('MatMul',raise_by,np.pad(delta_matrix,((0,0),(0,n))))
        update=g.add(update,lift)
    g.g.node.append(helper.make_node('Add',[raw,update],[act]))
    onnx.checker.check_model(model,full_check=True)
    return model


def grid(plan):
    if 'variants' in plan:
        for variant in plan['variants']:
            yield plan['options']|variant
    else:
        for key,values in plan['tests'].items():
            for value in values:
                yield plan['options']|{key:value}


def models(plan,folder):
    variants=list(grid(plan))
    for i,params in enumerate(variants):
        model=append(onnx.load(Path(plan['source'])),plan,params)
        path=folder/(str(i)+'.onnx')
        with path.open('xb') as stream:
            stream.write(model.SerializeToString())
        yield dict(candidate=i,sha=digest(path),**params)


def trials(plan,folder,items):
    risk=read(Path(plan['risk']))
    seed=digest(Path(plan['source']))
    for item in items:
        path=folder/(str(item['candidate'])+'.onnx')
        for p,c,r,tag,m in jobs(risk,path,seed):
            if tag!='candidate' or r['axis']!=plan['activation']['axis']:
                continue
            if r['id'] in plan['selection']['cases']:
                yield p,c,r|dict(candidate=item['candidate']),tag,m


def stats(plan,source):
    axis=plan['activation']['axis']
    data=load(Path(plan['reference']))
    reference={x['id']:x for x in data if x['axis']==axis and x['policy']=='factory'}
    keys=[k for k in source[0] if k.startswith('rms_')]
    def values(k):
        return np.array([float(x[k]) for x in source])
    base=np.array([[float(reference[x['id']][k]) for k in keys] for x in source])
    delta=np.array([values(k) for k in keys]).T-base
    return dict(n=len(source),passes=int(values('passed').sum()),error=abs(values('err')).max(),
       yaw=values('yaw_peak_deg').max(),force=values('impact').mean(),peak=values('impact').max(),
       mean_total=values('torque_integral').mean(),over=int((delta>0).sum()),
       excess=np.maximum(delta,0.).sum()/len(source),worst=delta.max(),brake=values('brake').max(),
       mean_turn=values('stop_turn_deg').mean())


def compare(plan,folder,items):
    raw=load(folder/'rows.csv')
    original=load(Path(plan['reference']))
    subset=[x for x in original if x['axis']==plan['activation']['axis'] and x['policy']=='candidate'
            and int(x['id']) in plan['selection']['cases']]
    results=[dict(candidate='prior',sha=digest(Path(plan['source'])),**plan['options'],**stats(plan,subset))]
    for item in items:
        rows=[r for r in raw if r['sha']==item['sha']]
        if len(rows)!=len(subset):
            raise ValueError('Unpaired candidate cases')
        results.append(dict(**item,**stats(plan,rows)))
    columns=dict.fromkeys(dict.fromkeys(k for row in results for k in row),'')
    save(folder/'summary.csv',[columns|r for r in results])


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--plan',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--workers',type=int,required=True)
    args=cli.parse_args()
    plan=read(args.plan)
    args.out.mkdir()
    candidates=list(models(plan,args.out))
    save(args.out/'variants.csv',candidates)
    with ProcessPoolExecutor(args.workers) as pool:
        save(args.out/'rows.csv',pool.map(run,trials(plan,args.out,candidates)))
    compare(plan,args.out,candidates)
